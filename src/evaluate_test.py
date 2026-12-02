"""Đo MỘT LẦN trên test + ood_test với model và ngưỡng đã chốt trên val.

Đọc models/final.pt và models/conf.txt, không thay đổi gì. Script từ chối chạy lại nếu
docs/test-metrics.txt đã tồn tại (dùng --force chỉ để tái tạo cùng số liệu, ví dụ khi Coach chạy lại).

Chạy:  python src/evaluate_test.py
Đầu ra: docs/test-metrics.txt, docs/test-predictions.csv, docs/confusion-test.png, docs/errors/*.jpg
"""

from __future__ import annotations

import argparse
import csv
import shutil
import textwrap

import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from common import ROOT, SplitDataset, device, eval_transform, load_checkpoint, predict_loader, read_split
from zoo_info import CLASSES, INFO

DOCS = ROOT / "docs"


def font(size: int):
    for p in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(path, lines: list[str], color: str, out_path) -> None:
    im = Image.open(path).convert("RGB")
    im.thumbnail((480, 480))
    pad = 26 * len(lines) + 12
    canvas = Image.new("RGB", (max(im.width, 800), im.height + pad), "white")
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, im.height, canvas.width, canvas.height], fill=color)
    for i, line in enumerate(lines):
        d.text((8, im.height + 6 + 26 * i), line, fill="white", font=font(17))
    canvas.save(out_path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_txt = DOCS / "test-metrics.txt"
    if out_txt.exists() and not args.force:
        raise SystemExit("docs/test-metrics.txt đã có: test đã được đo. Dùng --force chỉ để tái tạo cùng kết quả.")

    model, ckpt = load_checkpoint(ROOT / "models" / "final.pt")
    t = float((ROOT / "models" / "conf.txt").read_text().strip())
    dev = device()
    tf = eval_transform()
    dl = lambda ds: torch.utils.data.DataLoader(ds, batch_size=64, num_workers=0)  # noqa: E731
    p_in, y_in = predict_loader(model, dl(SplitDataset("test", CLASSES, tf)), dev)
    p_ood, _ = predict_loader(model, dl(SplitDataset("ood_test", CLASSES, tf, ood=True)), dev)
    rows_in, rows_ood = read_split("test"), read_split("ood_test")

    conf_in, pred_in = p_in.max(1)
    conf_ood, pred_ood = p_ood.max(1)
    correct = pred_in == y_in
    acc_in, acc_ood = conf_in >= t, conf_ood >= t
    n_cards = int(acc_in.sum() + acc_ood.sum())
    good = int((acc_in & correct).sum())
    top1 = correct.float().mean().item()
    macro_f1 = f1_score(y_in, pred_in, average="macro")
    precision_the = good / n_cards if n_cards else 1.0
    coverage = good / len(y_in)
    ood_reject = (~acc_ood).float().mean().item()
    sel_acc = good / int(acc_in.sum()) if int(acc_in.sum()) else 1.0

    # Ghi dự đoán từng ảnh + ảnh lỗi
    err_dir = DOCS / "errors"
    shutil.rmtree(err_dir, ignore_errors=True)
    err_dir.mkdir(parents=True)
    pred_rows, errors = [], []
    for i, r in enumerate(rows_in):
        top3 = p_in[i].topk(3)
        p, c = CLASSES[pred_in[i]], conf_in[i].item()
        decision = "the" if acc_in[i] else "tu_choi"
        kind = ""
        if decision == "the" and not correct[i]:
            kind = "the_sai_loai"
        elif decision == "tu_choi" and correct[i]:
            kind = "tu_choi_oan"
        elif decision == "tu_choi" and not correct[i]:
            kind = "tu_choi_dung_luc"  # top-1 sai nhưng app đã từ chối → không gây hại
        pred_rows.append({"path": r["path"], "set": "test", "label": r["label"], "pred": p, "conf": round(c, 4),
                          "decision": decision, "top1_correct": int(correct[i]), "error_type": kind,
                          "top3": ";".join(f"{CLASSES[j]}:{v:.2f}" for v, j in zip(top3.values, top3.indices))})
        if kind:
            errors.append((r, kind, p, c, top3))
    for i, r in enumerate(rows_ood):
        top3 = p_ood[i].topk(3)
        p, c = CLASSES[pred_ood[i]], conf_ood[i].item()
        decision = "the" if acc_ood[i] else "tu_choi"
        kind = "ood_bi_nhan" if decision == "the" else ""
        pred_rows.append({"path": r["path"], "set": "ood_test", "label": r["label"], "pred": p,
                          "conf": round(c, 4), "decision": decision, "top1_correct": "", "error_type": kind,
                          "top3": ";".join(f"{CLASSES[j]}:{v:.2f}" for v, j in zip(top3.values, top3.indices))})
        if kind:
            errors.append((r, kind, p, c, top3))
    with (DOCS / "test-predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0]))
        w.writeheader()
        w.writerows(pred_rows)

    colors = {"the_sai_loai": "#b42318", "ood_bi_nhan": "#b42318", "tu_choi_oan": "#b54708",
              "tu_choi_dung_luc": "#475467"}
    for k, (r, kind, p, c, top3) in enumerate(errors, 1):
        name = f"{k:02d}_{kind}_{r['label']}_as_{p}.jpg"
        lines = [f"{kind} | nhãn: {r['label_vi']} | dự đoán: {INFO[p]['name_vi']} ({c:.2f})",
                 "top-3: " + ", ".join(f"{INFO[CLASSES[j]]['name_vi']} {v:.2f}"
                                       for v, j in zip(top3.values, top3.indices)),
                 f"ngưỡng {t:.2f} | {r['path']}"]
        annotate(ROOT / "dataset" / r["path"], lines, colors[kind], err_dir / name)

    cm = confusion_matrix(y_in, pred_in, labels=range(len(CLASSES)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
    for a in range(len(CLASSES)):
        for b in range(len(CLASSES)):
            if cm[a, b]:
                ax.text(b, a, cm[a, b], ha="center", va="center",
                        color="white" if cm[a, b] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("dự đoán top-1")
    ax.set_ylabel("nhãn")
    ax.set_title(f"Test: confusion matrix top-1 (n={len(y_in)})")
    fig.tight_layout()
    fig.savefig(DOCS / "confusion-test.png", dpi=130)

    ood_by_species = {}
    for i, r in enumerate(rows_ood):
        s = ood_by_species.setdefault(r["label"], [0, 0])
        s[0] += 1
        s[1] += int(acc_ood[i])
    report = classification_report(y_in, pred_in, labels=range(len(CLASSES)), target_names=CLASSES,
                                   digits=3, zero_division=0)
    text = textwrap.dedent(f"""\
        # Đo test một lần · model {ckpt['run']} ({ckpt['arch']}, epoch {ckpt['epoch']}) · ngưỡng t = {t:.2f}
        # Model và ngưỡng chốt trên val trước khi chạy file này (docs/model-selection.txt).

        test (10 loài): {len(y_in)} ảnh từ {len({r['split_group'] for r in rows_in})} nhóm nguồn
        ood_test (loài ngoài danh mục): {len(rows_ood)} ảnh từ {len({r['split_group'] for r in rows_ood})} nhóm nguồn

        ## Chất lượng phân loại (không ngưỡng)
        top1_accuracy = {top1:.4f}  ({int(correct.sum())}/{len(y_in)})
        macro_f1      = {macro_f1:.4f}

        ## Quyết định của app ở ngưỡng t = {t:.2f}
        the_tra_ra          = {n_cards}  (trên {len(y_in)} ảnh test + {len(rows_ood)} ảnh ood_test)
        precision_the       = {precision_the:.4f}  ({good}/{n_cards} thẻ đúng loài; ảnh OOD nhận thẻ tính là sai)
        coverage_dung       = {coverage:.4f}  ({good}/{len(y_in)} ảnh trong danh mục nhận thẻ đúng)
        selective_accuracy  = {sel_acc:.4f}  (độ đúng trên ảnh trong danh mục được nhận)
        the_sai_loai        = {int((acc_in & ~correct).sum())}
        tu_choi_oan         = {int((~acc_in & correct).sum())}  (top-1 đúng nhưng conf < t)
        tu_choi_dung_luc    = {int((~acc_in & ~correct).sum())}  (top-1 sai và đã bị từ chối)
        ood_reject_rate     = {ood_reject:.4f}  ({int((~acc_ood).sum())}/{len(rows_ood)} ảnh OOD bị từ chối)

        ## OOD bị nhận thẻ theo loài (bị nhận / tổng)
        """) + "\n".join(f"{k}: {v[1]}/{v[0]}" for k, v in sorted(ood_by_species.items())) + f"""

## Báo cáo từng lớp (top-1, không ngưỡng)
{report}
## Confusion matrix (hàng = nhãn, cột = dự đoán), thứ tự: {', '.join(CLASSES)}
{cm}

Ảnh lỗi: docs/errors/ ({len(errors)} ảnh) · Dự đoán từng ảnh: docs/test-predictions.csv
"""
    out_txt.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
