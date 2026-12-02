"""Tải ảnh thô (chưa gắn nhãn ML) của 10 loài động vật sở thú từ Wikimedia Commons.

Lưu ảnh về thư mục `data_raw/<class_slug>/` kèm tệp `data_raw/metadata.csv` ghi rõ
tác giả/người tải lên (`source_group`), đường dẫn gốc và giấy phép (`license`) để phục vụ
tuyển chọn thủ công, viết Data card và chia tập train/val/test theo nguồn.

Cách chạy:
    python3 src/download_raw_data.py --per-class 50          # 10 loài trong danh mục
    python3 src/download_raw_data.py --ood --per-class 14    # loài ngoài danh mục (chỉ val/test)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "LabDay18ZooVisionApp/1.0 (https://commons.wikimedia.org/; lab-day18@example.org)"

# 10 loài động vật sở thú: (slug thư mục, tên tiếng Việt, danh sách từ khóa tìm kiếm)
SPECIES_CONFIG: list[tuple[str, str, list[str]]] = [
    ("su_tu", "Sư tử", ["Panthera leo zoo", "Panthera leo lion"]),
    ("ho", "Hổ", ["Panthera tigris zoo", "Panthera tigris tiger"]),
    ("bao", "Báo hoa mai", ["Panthera pardus zoo", "Panthera pardus leopard"]),
    ("voi", "Voi", ["Elephas maximus zoo", "Loxodonta africana elephant"]),
    ("te_giac", "Tê giác", ["Ceratotherium simum zoo", "Rhinoceros unicornis zoo"]),
    ("ha_ma", "Hà mã", ["Hippopotamus amphibius zoo", "Hippopotamus amphibius water"]),
    ("huou_cao_co", "Hươu cao cổ", ["Giraffa camelopardalis zoo", "Giraffa giraffe"]),
    ("ngua_van", "Ngựa vằn", ["Equus quagga zoo", "Equus zebra plains"]),
    ("gau_truc", "Gấu trúc", ["Ailuropoda melanoleuca zoo", "Ailuropoda melanoleuca panda"]),
    ("khi", "Khỉ", ["Macaca mulatta zoo", "Macaca fuscata macaque"]),
]

# Loài KHÔNG có trong danh mục (out-of-distribution): chỉ dùng cho val/test để chọn và kiểm
# ngưỡng từ chối. Không bao giờ dùng để train. Có cả loài "dễ nhầm" (báo săn ~ báo hoa mai,
# khỉ đột ~ khỉ, gấu trúc đỏ ~ gấu trúc) để đo trung thực.
OOD_CONFIG: list[tuple[str, str, list[str]]] = [
    ("ood_gau_nau", "Gấu nâu", ["Ursus arctos zoo"]),
    ("ood_soi", "Sói xám", ["Canis lupus zoo"]),
    ("ood_chuot_tui", "Chuột túi", ["Macropus kangaroo zoo"]),
    ("ood_hong_hac", "Hồng hạc", ["Phoenicopterus flamingo zoo"]),
    ("ood_lac_da", "Lạc đà", ["Camelus dromedarius zoo"]),
    ("ood_ca_sau", "Cá sấu", ["Crocodylus zoo"]),
    ("ood_bao_san", "Báo săn", ["Acinonyx jubatus zoo"]),
    ("ood_khi_dot", "Khỉ đột", ["Gorilla gorilla zoo"]),
    ("ood_gau_truc_do", "Gấu trúc đỏ", ["Ailurus fulgens zoo"]),
    ("ood_da_dieu", "Đà điểu", ["Struthio camelus zoo"]),
]

# Lọc sơ bộ các tệp không phải ảnh chụp thực tế dựa theo tên tệp
SKIP_TITLE_KEYWORDS = (
    "map", "range", "distribution", "diagram", "illustration", "drawing",
    "sketch", "logo", "icon", "flag", "coat_of_arms", "stamp", "coin",
    "skeleton", "skull", "fossil", "statue", "sculpture", "plaque", "sign",
    "museum", "taxidermy", "stuffed", "mounted",
)

ALLOWED_MIMES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
HTML_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    return " ".join(HTML_TAG_RE.sub(" ", text or "").split())


def safe_slug(text: str, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_").lower()
    return (cleaned or "unknown")[:max_len]


def fetch_with_retry(url: str, retries: int = 3) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                wait_s = float(exc.headers.get("Retry-After") or (2 ** attempt))
                time.sleep(min(wait_s, 10.0))
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def api_get(params: dict[str, str | int]) -> dict:
    query = urllib.parse.urlencode({**params, "format": "json"})
    return json.loads(fetch_with_retry(f"{API_URL}?{query}").decode("utf-8"))


def download_bytes(url: str) -> bytes:
    return fetch_with_retry(url)


def search_commons(query: str, limit: int = 50, thumb_width: int = 640) -> list[dict]:
    """Truy vấn Wikimedia Commons File namespace và trả về metadata ảnh."""
    results: list[dict] = []
    gsroffset = 0

    while len(results) < limit:
        batch = min(50, limit - len(results))
        data = api_get({
            "action": "query",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": batch,
            "gsroffset": gsroffset,
            "prop": "imageinfo",
            "iiprop": "url|user|mime|size|extmetadata",
            "iiurlwidth": thumb_width,
        })
        if "error" in data:
            print(f"  ! API error cho '{query}': {data['error']}")
            break
        pages = data.get("query", {}).get("pages", {})
        if not pages:
            break

        for page in pages.values():
            title = page.get("title", "")
            lower_title = title.lower()
            if any(kw in lower_title for kw in SKIP_TITLE_KEYWORDS):
                continue

            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = info.get("mime", "")
            if mime not in ALLOWED_MIMES:
                continue

            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            if min(width, height) < 224:
                continue

            extmeta = info.get("extmetadata") or {}
            license_name = strip_html(extmeta.get("LicenseShortName", {}).get("value", ""))
            artist = strip_html(extmeta.get("Artist", {}).get("value", ""))
            uploader = (info.get("user") or "").strip()
            download_url = info.get("thumburl") or info.get("url") or ""
            if not download_url:
                continue

            source_raw = uploader or artist or title
            results.append({
                "pageid": page.get("pageid"),
                "title": title,
                "ext": ALLOWED_MIMES[mime],
                "download_url": download_url,
                "description_url": info.get("descriptionurl") or info.get("url") or "",
                "uploader": uploader,
                "artist": artist[:120],
                "source_group": f"commons_{safe_slug(source_raw)}",
                "license": license_name or "Unknown",
                "width": info.get("thumbwidth") or width,
                "height": info.get("thumbheight") or height,
                "query": query,
            })

        cont = data.get("continue", {}).get("gsroffset")
        if cont is None:
            break
        gsroffset = int(cont)
        time.sleep(0.25)

    return results


def load_existing(meta_path: Path) -> tuple[list[dict], dict[str, int], set[str], set[str]]:
    records: list[dict] = []
    counts: dict[str, int] = {}
    seen_hashes: set[str] = set()
    seen_urls: set[str] = set()
    if not meta_path.exists():
        return records, counts, seen_hashes, seen_urls
    with meta_path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fp = Path(row["filepath"])
            if fp.exists():
                records.append(row)
                slug = row["class_slug"]
                counts[slug] = counts.get(slug, 0) + 1
                if row.get("sha256"):
                    seen_hashes.add(row["sha256"])
                if row.get("description_url"):
                    seen_urls.add(row["description_url"])
    return records, counts, seen_hashes, seen_urls


def download_species(
    out_dir: Path,
    per_class: int,
    thumb_width: int,
    delay: float,
    only: set[str] | None = None,
    config: list[tuple[str, str, list[str]]] = SPECIES_CONFIG,
) -> list[dict]:
    meta_path = out_dir / "metadata.csv"
    records, existing_counts, seen_hashes, seen_urls = load_existing(meta_path)
    seen_pageids: set[int] = set()

    for slug, vi_name, queries in config:
        if only and slug not in only:
            continue
        class_dir = out_dir / slug
        class_dir.mkdir(parents=True, exist_ok=True)
        count = existing_counts.get(slug, 0)
        if count >= per_class:
            print(f"\n[{slug}] Đã có sẵn {count}/{per_class} ảnh, bỏ qua.")
            continue
        print(f"\n[{slug}] Đang tìm ảnh cho '{vi_name}' (hiện có {count}, mục tiêu: {per_class} ảnh)...")

        for query in queries:
            if count >= per_class:
                break
            try:
                candidates = search_commons(query, limit=per_class * 2, thumb_width=thumb_width)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(f"  ! Lỗi tìm kiếm '{query}': {exc}")
                continue

            for item in candidates:
                if count >= per_class:
                    break
                pid = item["pageid"]
                if pid in seen_pageids or item["description_url"] in seen_urls:
                    continue
                seen_pageids.add(pid)
                seen_urls.add(item["description_url"])

                try:
                    raw = download_bytes(item["download_url"])
                except (urllib.error.URLError, TimeoutError) as exc:
                    print(f"  ! Bỏ qua {item['title']}: {exc}")
                    continue

                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)

                count += 1
                filename = f"{slug}_{count:03d}_{digest[:8]}{item['ext']}"
                dest = class_dir / filename
                dest.write_bytes(raw)

                records.append({
                    "filepath": dest.as_posix(),
                    "class_slug": slug,
                    "class_vi": vi_name,
                    "source_group": item["source_group"],
                    "uploader": item["uploader"],
                    "artist": item["artist"],
                    "license": item["license"],
                    "description_url": item["description_url"],
                    "image_url": item["download_url"],
                    "width": item["width"],
                    "height": item["height"],
                    "query": item["query"],
                    "sha256": digest,
                })
                if count % 10 == 0 or count == per_class:
                    print(f"  -> Đã tải {count}/{per_class} ảnh")
                time.sleep(delay)

        print(f"[{slug}] Hoàn tất: {count} ảnh.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải ảnh thô 10 loài động vật sở thú từ Wikimedia Commons."
    )
    parser.add_argument("--out", type=Path, default=None, help="Thư mục đầu ra")
    parser.add_argument("--ood", action="store_true",
                        help="Tải loài ngoài danh mục (mặc định lưu vào data_raw_ood/)")
    parser.add_argument("--per-class", type=int, default=60, help="Số ảnh tối đa mỗi loài")
    parser.add_argument("--thumb-width", type=int, default=640, help="Chiều rộng thumbnail tải về (px)")
    parser.add_argument("--delay", type=float, default=0.15, help="Độ trễ giữa các lượt tải (giây)")
    parser.add_argument("--only", nargs="+", help="Chỉ tải các class slug được chỉ định")
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("data_raw_ood" if args.ood else "data_raw")

    args.out.mkdir(parents=True, exist_ok=True)
    only_set = set(args.only) if args.only else None
    config = OOD_CONFIG if args.ood else SPECIES_CONFIG
    records = download_species(args.out, args.per_class, args.thumb_width, args.delay,
                               only=only_set, config=config)

    meta_path = args.out / "metadata.csv"
    fieldnames = [
        "filepath", "class_slug", "class_vi", "source_group", "uploader",
        "artist", "license", "description_url", "image_url",
        "width", "height", "query", "sha256",
    ]
    with meta_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nXong! Tổng cộng {len(records)} ảnh thô đã lưu tại '{args.out}/'.")
    print(f"Metadata nguồn & license đã lưu tại '{meta_path}'.")


if __name__ == "__main__":
    main()
