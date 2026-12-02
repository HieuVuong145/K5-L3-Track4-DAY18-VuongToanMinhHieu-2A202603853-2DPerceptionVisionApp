"""Chụp màn hình demo của app đang chạy (cần app ở http://127.0.0.1:7860).

    python src/app.py &          # chạy app
    pip install playwright       # dùng Google Chrome có sẵn trên máy (channel="chrome")
    python src/record_demo.py

Mỗi ảnh trong docs/demo/inputs/ được tải lên app lần lượt (cùng một phiên, nên Sổ tham quan
cộng dồn), rồi lưu screenshot vào docs/demo/NN_<tên ảnh>.png. Ghép thêm docs/demo.gif.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"
INPUTS = sorted((ROOT / "docs" / "demo" / "inputs").glob("*.jpg"))
OUT = ROOT / "docs" / "demo"


def main() -> None:
    shots = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1)
        page.goto(URL)
        page.wait_for_selector("text=Nhận diện")
        for k, img in enumerate(INPUTS, 1):
            page.locator("input[type=file]").first.set_input_files(str(img))
            page.wait_for_timeout(600)
            page.get_by_role("button", name="🔍 Nhận diện").click()
            page.wait_for_timeout(2500)
            out = OUT / f"{k:02d}_{img.stem}.png"
            page.screenshot(path=str(out), full_page=True)
            shots.append(out)
            print("saved", out.relative_to(ROOT))
            clear = page.get_by_role("button", name="Clear")
            if clear.count():
                clear.first.click()
                page.wait_for_timeout(400)
        browser.close()
    frames = []
    for s in shots:
        im = Image.open(s).convert("RGB")
        im.thumbnail((960, 960))
        frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    if frames:
        frames[0].save(ROOT / "docs" / "demo.gif", save_all=True, append_images=frames[1:], duration=2200, loop=0)
        print("saved docs/demo.gif")


if __name__ == "__main__":
    main()
