"""Chọn model và ngưỡng từ chối CHỈ trên val + ood_val. Không đọc test.

1. So sánh các run trong runs/*/best.pt trên cùng val:
     - val_acc          : top-1 trên 61 ảnh val (10 loài)
     - val_fence_acc    : top-1 khi phủ lưới hàng rào cố định (seed) lên ảnh val → độ bền khi chụp qua chuồng
     - ood_auroc        : khả năng tách ảnh trong danh mục với ood_val bằng max_prob
   Luật chọn: val_acc cao nhất → hoà thì val_fence_acc → hoà thì ood_auroc.
2. Quét ngưỡng t trên max_prob của run đã chọn. Một "thẻ" được trả khi max_prob ≥ t.
     precision_the = thẻ đúng loài / tổng số thẻ trả ra (ảnh OOD được trả thẻ = thẻ sai)
     coverage      = tỉ lệ ảnh trong danh mục được trả thẻ ĐÚNG
     ood_reject    = tỉ lệ ảnh OOD bị từ chối
   Luật chọn: t nhỏ nhất (giữ coverage cao nhất) sao cho precision_the ≥ --target (mặc định 0.90).
   Nếu không t nào đạt, lấy t có precision_the cao nhất.

Chạy:  python src/select_on_val.py
Đầu ra: models/final.pt, models/conf.txt, docs/model-selection.txt, docs/val-threshold.csv, docs/val-threshold.png
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import (ROOT, FenceOverlay, SplitDataset, device, eval_transform, load_checkpoint,
                    predict_loader, transforms)
from zoo_info import CLASSES


class SeededFence:
    """Phủ lưới cố định theo chỉ số ảnh để mọi run được đo trên cùng một bộ ảnh đã phủ."""

    def __init__(self):
        self.fence = FenceOverlay(p=1.0)

    def __call__(self, img_and_idx):
        img, idx = img_and_idx
        state = random.getstate()
        random.seed(1000 + idx)
        out = self.fence(img)
        random.setstate(state)
        return out


class FencedVal(SplitDataset):
    def __getitem__(self, i):
        from PIL import Image
        r = self.rows[i]
        img = Image.open(ROOT / "dataset" / r["path"]).convert("RGB")
        img = transforms.CenterCrop(224)(transforms.Resize(256)(img))
        img = SeededFence()((img, i))
        return self.transform(img), self.idx[r["label"]]


def loader(ds):
    return torch.utils.data.DataLoader(ds, batch_size=64, num_workers=0)


def sweep(p_in: torch.Tensor, y_in: torch.Tensor, p_ood: torch.Tensor) -> list[dict]:
    conf_in, pred_in = p_in.max(1)
    conf_ood = p_ood.max(1).values
    correct = pred_in == y_in
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        acc_in = conf_in >= t
        acc_ood = conf_ood >= t
        n_cards = int(acc_in.sum() + acc_ood.sum())
        good = int((acc_in & correct).sum())
        rows.append({
            "threshold": float(t),
            "cards": n_cards,
            "precision_the": round(good / n_cards, 4) if n_cards else 1.0,
            "coverage": round(good / len(y_in), 4),
            "in_wrong_card": int((acc_in & ~correct).sum()),
            "in_rejected": int((~acc_in).sum()),
            "ood_accepted": int(acc_ood.sum()),
            "ood_reject": round(float((~acc_ood).float().mean()), 4),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.90, help="precision_the tối thiểu trên val")
    args = ap.parse_args()
    dev = device()
    tf = eval_transform()
    val_dl = loader(SplitDataset("val", CLASSES, tf))
    fence_dl = loader(FencedVal("val", CLASSES, transforms.Compose(tf.transforms[2:])))
    ood_dl = loader(SplitDataset("ood_val", CLASSES, tf, ood=True))

    results = []
    for ckpt_path in sorted((ROOT / "runs").glob("*/best.pt")):
        model, ckpt = load_checkpoint(ckpt_path)
        p_in, y_in = predict_loader(model, val_dl, dev)
        p_f, y_f = predict_loader(model, fence_dl, dev)
        p_ood, _ = predict_loader(model, ood_dl, dev)
        conf = torch.cat([p_in.max(1).values, p_ood.max(1).values]).numpy()
        is_in = np.r_[np.ones(len(p_in)), np.zeros(len(p_ood))]
        results.append({
            "run": ckpt["run"], "arch": ckpt["arch"], "epoch": ckpt["epoch"],
            "val_acc": round((p_in.argmax(1) == y_in).float().mean().item(), 4),
            "val_fence_acc": round((p_f.argmax(1) == y_f).float().mean().item(), 4),
            "ood_auroc": round(roc_auc_score(is_in, conf), 4),
            "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "_p": (p_in, y_in, p_ood), "_path": ckpt_path,
        })
    results.sort(key=lambda r: (r["val_acc"], r["val_fence_acc"], r["ood_auroc"]), reverse=True)
    best = results[0]

    rows = sweep(*best["_p"])
    ok = [r for r in rows if r["precision_the"] >= args.target]
    chosen = ok[0] if ok else max(rows, key=lambda r: (r["precision_the"], r["coverage"]))
    t = chosen["threshold"]

    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best["_path"], ROOT / "models" / "final.pt")
    (ROOT / "models" / "conf.txt").write_text(f"{t:.2f}\n")
    with (ROOT / "docs" / "val-threshold.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Chọn model và ngưỡng trên val (không dùng test)", "",
             f"val: {len(best['_p'][1])} ảnh 10 loài · ood_val: {len(best['_p'][2])} ảnh loài ngoài danh mục", "",
             "run | arch | best_epoch | val_acc | val_fence_acc | ood_auroc | params_M"]
    for r in results:
        lines.append(" | ".join(str(r[k]) for k in ["run", "arch", "epoch", "val_acc", "val_fence_acc",
                                                     "ood_auroc", "params_M"]))
    lines += ["", f"Luật chọn model: val_acc → val_fence_acc → ood_auroc. Chọn: {best['run']}", "",
              f"Luật chọn ngưỡng: t nhỏ nhất có precision_the ≥ {args.target} trên val ∪ ood_val.",
              f"Ngưỡng chọn: t = {t:.2f}  ({'đạt' if ok else 'KHÔNG đạt, lấy precision cao nhất'})",
              "Tại ngưỡng này trên val: " + ", ".join(f"{k}={v}" for k, v in chosen.items() if k != "threshold")]
    text = "\n".join(lines)
    (ROOT / "docs" / "model-selection.txt").write_text(text + "\n")
    print(text)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ts, [r["precision_the"] for r in rows], label="precision thẻ (val ∪ ood_val)", color="#1f6feb")
    ax.plot(ts, [r["coverage"] for r in rows], label="coverage đúng (val)", color="#2da44e")
    ax.plot(ts, [r["ood_reject"] for r in rows], label="tỉ lệ từ chối OOD (ood_val)", color="#cf222e")
    ax.axvline(t, ls="--", color="gray")
    ax.text(t + 0.01, 0.05, f"t = {t:.2f}", color="gray")
    ax.set_xlabel("ngưỡng max_prob")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"Chọn ngưỡng trên val · {best['run']}")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "val-threshold.png", dpi=130)


if __name__ == "__main__":
    main()
