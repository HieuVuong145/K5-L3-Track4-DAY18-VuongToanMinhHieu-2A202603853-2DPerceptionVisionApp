"""Fine-tune classifier 10 loài trên dataset/train, chọn epoch tốt nhất trên dataset/val.

Không đọc test ở bất kỳ bước nào.

Ví dụ:
    python src/train.py --arch mobilenet_v3_large --name mnv3_zooaug
    python src/train.py --arch mobilenet_v3_large --no-zoo-aug --name mnv3_noaug
    python src/train.py --arch resnet18 --name r18_zooaug

Đầu ra: runs/<name>/best.pt, runs/<name>/log.csv, runs/<name>/config.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time

import numpy as np
import torch
from torch import nn

from common import (ROOT, SplitDataset, build_model, device, eval_transform, head_parameters,
                    predict_loader, train_transform)
from zoo_info import CLASSES


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "resnet18"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-zoo-aug", action="store_true", help="Tắt augmentation hàng rào / kính / mờ")
    ap.add_argument("--seed", type=int, default=18)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"{args.arch}{'_noaug' if args.no_zoo_aug else '_zooaug'}"
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = device()

    train_ds = SplitDataset("train", CLASSES, train_transform(zoo_aug=not args.no_zoo_aug))
    val_ds = SplitDataset("val", CLASSES, eval_transform())
    g = torch.Generator().manual_seed(args.seed)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, shuffle=True, generator=g,
                                           num_workers=args.workers, persistent_workers=args.workers > 0)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=64, num_workers=args.workers)
    print(f"train={len(train_ds)} val={len(val_ds)} device={dev} arch={args.arch} zoo_aug={not args.no_zoo_aug}")

    model = build_model(args.arch, len(CLASSES)).to(dev)
    head_ids = {id(p) for p in head_parameters(model, args.arch)}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": backbone, "lr": args.lr_backbone},
        {"params": list(head_parameters(model, args.arch)), "lr": args.lr_head},
    ], weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    nll = nn.NLLLoss()

    (out / "config.json").write_text(json.dumps({**vars(args), "name": name, "classes": CLASSES,
                                                 "device": str(dev)}, indent=2, ensure_ascii=False))
    log_rows, best = [], (-1.0, float("inf"))
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            loss = crit(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
            tn += len(y)
        sched.step()
        probs, targets = predict_loader(model, val_dl, dev)
        val_loss = nll(torch.log(probs.clamp_min(1e-8)), targets).item()
        val_acc = (probs.argmax(1) == targets).float().mean().item()
        row = {"epoch": epoch, "train_loss": round(tl / tn, 4), "train_acc": round(tc / tn, 4),
               "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
               "lr_backbone": f"{opt.param_groups[0]['lr']:.2e}", "elapsed_s": round(time.time() - t0, 1)}
        improved = (val_acc, -val_loss) > (best[0], -best[1])
        if improved:
            best = (val_acc, val_loss)
            torch.save({"arch": args.arch, "classes": CLASSES, "state_dict": model.state_dict(),
                        "epoch": epoch, "val_acc": val_acc, "val_loss": val_loss, "run": name},
                       out / "best.pt")
        row["best"] = "*" if improved else ""
        log_rows.append(row)
        print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        model.to(dev)

    with (out / "log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        w.writerows(log_rows)
    print(f"Best epoch val_acc={best[0]:.4f} val_loss={best[1]:.4f} → {out / 'best.pt'}")


if __name__ == "__main__":
    main()
