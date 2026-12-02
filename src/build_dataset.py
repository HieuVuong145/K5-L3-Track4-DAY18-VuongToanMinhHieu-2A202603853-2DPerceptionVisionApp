"""Dựng `dataset/` từ ảnh thô đã rà: lọc → gộp ảnh gần trùng → chia theo nguồn → resize.

Đầu vào:
    data_raw/metadata.csv, data_raw_ood/metadata.csv   (do src/download_raw_data.py tạo)
    data/removed.csv                                    (danh sách ảnh bị loại khi rà tay + lý do)
Đầu ra:
    dataset/{train,val,test}/<class>/*.jpg     10 loài trong danh mục
    dataset/{ood_val,ood_test}/<loài>/*.jpg    loài ngoài danh mục (chỉ để chọn/kiểm ngưỡng)
    dataset/split.csv                          split, nhãn, nguồn, tác giả, license, URL gốc

Quy tắc chia:
  * Đơn vị chia là `source_group` (người tải lên Commons). Mọi ảnh của một nhóm nằm trong
    đúng một split, kể cả khi nhóm đó chụp nhiều loài.
  * Ảnh gần trùng (dHash, Hamming ≤ 6) giữa hai nhóm khác nhau → gộp hai nhóm làm một,
    để cùng một bức ảnh đăng lại bởi người khác không lọt sang split khác.
  * Mục tiêu 70/15/15 cho từng loài, gán tham lam theo nhóm (nhóm lớn trước). Thử nhiều
    thứ tự ngẫu nhiên có seed và chọn cách chia lệch mục tiêu ít nhất. Bước này chỉ dùng
    nhãn + nguồn, không dùng model.
  * OOD: chia 50/50 theo source_group thành ood_val / ood_test. Ảnh OOD của tác giả đã có
    ảnh trong train chỉ được vào ood_val (để chọn ngưỡng). Test và ood_test không chung tác
    giả với bất kỳ split nào khác.

Chạy:  python src/build_dataset.py
"""

from __future__ import annotations

import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset"
REMOVED = ROOT / "data" / "removed.csv"
MAX_SIDE = 384
FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 18


def read_meta(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_removed() -> dict[str, str]:
    if not REMOVED.exists():
        return {}
    with REMOVED.open(encoding="utf-8", newline="") as f:
        return {r["filepath"]: r["reason"] for r in csv.DictReader(f)}


def dhash(path: Path, size: int = 8) -> int:
    im = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(im.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            bits = (bits << 1) | (px[row * (size + 1) + col] > px[row * (size + 1) + col + 1])
    return bits


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def merge_near_duplicates(rows: list[dict]) -> tuple[dict[str, str], list[tuple[str, str, int]]]:
    """Trả về map source_group -> nhóm sau khi gộp, và danh sách cặp gần trùng."""
    uf = UnionFind()
    hashes = []
    for r in rows:
        uf.find(r["source_group"])
        hashes.append((r, dhash(ROOT / r["filepath"])))
    pairs = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = bin(hashes[i][1] ^ hashes[j][1]).count("1")
            if d <= 6:
                a, b = hashes[i][0], hashes[j][0]
                pairs.append((a["filepath"], b["filepath"], d))
                uf.union(a["source_group"], b["source_group"])
    return {g: uf.find(g) for g in uf.parent}, pairs


def assign_groups(rows: list[dict], key: str, fracs: dict[str, float], seed: int,
                  tries: int = 300) -> dict[str, str]:
    """Gán mỗi nhóm vào một split sao cho tỉ lệ từng lớp gần `fracs` nhất."""
    groups: dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()
    for r in rows:
        groups[r[key]][r["class_slug"]] += 1
        totals[r["class_slug"]] += 1
    target = {s: {c: f * n for c, n in totals.items()} for s, f in fracs.items()}
    rng = random.Random(seed)
    best, best_cost = None, float("inf")
    for _ in range(tries):
        order = list(groups)
        rng.shuffle(order)
        order.sort(key=lambda g: -sum(groups[g].values()))  # nhóm lớn trước, hoà thì ngẫu nhiên
        cur = {s: Counter() for s in fracs}
        assign = {}
        for g in order:
            def gain(s):
                return sum(min(n, max(0.0, target[s][c] - cur[s][c])) for c, n in groups[g].items()) \
                    - 0.5 * sum(max(0.0, cur[s][c] + n - target[s][c]) for c, n in groups[g].items())
            s = max(fracs, key=lambda s: (gain(s), fracs[s]))
            assign[g] = s
            cur[s].update(groups[g])
        cost = sum(abs(cur[s][c] - target[s][c]) for s in fracs for c in totals)
        # val/test của mỗi lớp phải có ít nhất 4 ảnh
        if any(cur[s][c] < 4 for s in fracs if s != "train" for c in totals):
            cost += 1000
        if cost < best_cost:
            best, best_cost = assign, cost
    return best


def save_resized(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    im.save(dst, "JPEG", quality=90)


def main() -> None:
    removed = read_removed()
    in_rows = [r for r in read_meta(ROOT / "data_raw" / "metadata.csv") if r["filepath"] not in removed]
    ood_path = ROOT / "data_raw_ood" / "metadata.csv"
    ood_rows = [r for r in read_meta(ood_path) if r["filepath"] not in removed] if ood_path.exists() else []
    print(f"Giữ {len(in_rows)} ảnh trong danh mục, {len(ood_rows)} ảnh OOD; loại {len(removed)} ảnh.")

    # Gộp nguồn theo ảnh gần trùng (tính trên cả ảnh trong danh mục và OOD).
    gmap, pairs = merge_near_duplicates(in_rows + ood_rows)
    for r in in_rows + ood_rows:
        r["split_group"] = gmap[r["source_group"]]
    print(f"Cặp ảnh gần trùng: {len(pairs)}")
    for a, b, d in pairs:
        print(f"  {a}  ~  {b}  (hamming {d})")

    # OOD dùng chung nhóm với ảnh trong danh mục thì đi theo split của nhóm đó.
    assign = assign_groups(in_rows, "split_group", FRACS, SEED)
    ood_free = [r for r in ood_rows if r["split_group"] not in assign]
    ood_assign = assign_groups(ood_free, "split_group", {"ood_val": 0.5, "ood_test": 0.5}, SEED) \
        if ood_free else {}
    for r in ood_rows:
        g = r["split_group"]
        if g not in assign:
            r["split"] = ood_assign[g]
        elif assign[g] == "train":
            # Tác giả đã có ảnh trong train → chỉ cho vào ood_val (chọn ngưỡng), không vào test.
            r["split"] = "ood_val"
        else:
            r["split"] = "ood_" + assign[g]  # đi theo split của tác giả đó
    for r in in_rows:
        r["split"] = assign[r["split_group"]]

    if OUT.exists():
        for sub in ["train", "val", "test", "ood_val", "ood_test"]:
            shutil.rmtree(OUT / sub, ignore_errors=True)
    out_rows = []
    for r in in_rows + ood_rows:
        if r["split"] == "unused":
            continue
        src = ROOT / r["filepath"]
        rel = Path(r["split"]) / r["class_slug"] / (src.stem + ".jpg")
        save_resized(src, OUT / rel)
        out_rows.append({
            "path": rel.as_posix(), "split": r["split"], "label": r["class_slug"],
            "label_vi": r["class_vi"], "source_group": r["source_group"], "split_group": r["split_group"],
            "author": r["artist"] or r["uploader"], "license": r["license"],
            "source_url": r["description_url"], "raw_file": r["filepath"],
        })
    with (OUT / "split.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(sorted(out_rows, key=lambda x: x["path"]))

    # Tóm tắt + kiểm rò rỉ
    table = defaultdict(Counter)
    for r in out_rows:
        table[r["label"]][r["split"]] += 1
    splits = ["train", "val", "test", "ood_val", "ood_test"]
    print("\nlabel".ljust(18) + "".join(s.rjust(10) for s in splits))
    for c in sorted(table):
        print(c.ljust(17) + "".join(str(table[c][s]).rjust(10) for s in splits))
    print("TOTAL".ljust(17) + "".join(str(sum(table[c][s] for c in table)).rjust(10) for s in splits))
    owners = defaultdict(set)
    for r in out_rows:
        owners[r["split_group"]].add(r["split"])
    side = {"train": "train", "val": "val", "test": "test", "ood_test": "test"}
    leaks = {}
    for g, ss in owners.items():
        sides = {side[s] for s in ss if s != "ood_val"}
        if len(sides) > 1 or ("ood_val" in ss and "test" in sides):
            leaks[g] = ss
    assert not leaks, f"Rò rỉ nguồn giữa các split: {leaks}"
    n_groups = {s: len({r['split_group'] for r in out_rows if r['split'] == s}) for s in splits}
    print("Số nhóm nguồn mỗi split:", n_groups)
    print("Kiểm rò rỉ: không nhóm nguồn nào xuất hiện ở hơn một split.")


if __name__ == "__main__":
    main()
