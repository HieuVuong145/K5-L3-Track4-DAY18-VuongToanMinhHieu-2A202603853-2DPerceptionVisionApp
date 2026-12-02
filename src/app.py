"""Web app "Trợ lý tham quan sở thú" (Gradio).

    python src/app.py            # mở http://127.0.0.1:7860

Chụp / tải ảnh con vật qua hàng rào hoặc kính chuồng:
  * max_prob ≥ ngưỡng (models/conf.txt, chọn trên val) → thẻ thông tin loài + khuyến nghị an toàn.
  * max_prob < ngưỡng → từ chối đoán, nhắc chụp gần hơn / loài không có trong danh mục.
  * "Sổ tham quan" đếm số loài bé đã gặp trong lượt đi (chỉ tính ảnh được nhận).
"""

from __future__ import annotations

import html
import os

import gradio as gr

from predictor import REJECT_MSG, ZooPredictor
from zoo_info import CLASSES, DANGER_VI, INFO, IUCN_VI

ZP = ZooPredictor()

IUCN_COLOR = {"LC": "#2da44e", "NT": "#9a6700", "VU": "#d4a72c", "EN": "#e16f24", "CR": "#cf222e"}
DANGER_COLOR = {1: "#2da44e", 2: "#d4a72c", 3: "#e16f24", 4: "#cf222e"}


def badge(text: str, color: str) -> str:
    return (f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;background:{color};'
            f'color:#fff;font-weight:600;font-size:13px;margin-right:6px">{html.escape(text)}</span>')


def bar(name: str, p: float, highlight: bool) -> str:
    color = "#1f6feb" if highlight else "#8c959f"
    return (f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;font-size:13px">'
            f'<div style="width:120px">{html.escape(name)}</div>'
            f'<div style="flex:1;background:#eaeef2;border-radius:4px;height:10px">'
            f'<div style="width:{p * 100:.0f}%;background:{color};height:10px;border-radius:4px"></div></div>'
            f'<div style="width:42px;text-align:right">{p:.0%}</div></div>')


def card_html(d) -> str:
    top = "".join(bar(INFO[s]["name_vi"], p, k == 0 and d.accepted) for k, (s, p) in enumerate(d.top3))
    meter = (f'<div style="font-size:12px;color:#57606a;margin-top:10px">Độ tin cậy {d.confidence:.0%} · '
             f'ngưỡng {d.threshold:.0%} (chọn trên tập val)</div>{top}')
    if not d.accepted:
        return (f'<div style="border:2px solid #d4a72c;background:#fff8c5;border-radius:14px;padding:18px;'
                f'color:#24292f;font-family:system-ui">'
                f'<div style="font-size:22px;font-weight:700">⚠️ Chưa nhận ra được</div>'
                f'<div style="font-size:16px;margin:8px 0">{html.escape(REJECT_MSG)}</div>'
                f'<ul style="margin:6px 0 0 18px;font-size:14px"><li>Đến gần hơn hoặc zoom để con vật chiếm phần lớn ảnh.</li>'
                f'<li>Tránh vệt loá trên kính; áp ống kính sát mắt lưới hàng rào.</li>'
                f'<li>Danh mục hiện có 10 loài: {", ".join(INFO[c]["name_vi"] for c in CLASSES)}.</li></ul>'
                f'{meter}</div>')
    i = d.info
    note = f' <span style="font-size:12px;color:#57606a">({html.escape(i["iucn_note"])})</span>' \
        if i.get("iucn_note") else ""
    return (f'<div style="border:2px solid #2da44e;background:#f6fff8;border-radius:14px;padding:18px;'
            f'color:#24292f;font-family:system-ui">'
            f'<div style="font-size:28px;font-weight:800">{i["emoji"]} {html.escape(i["name_vi"])}</div>'
            f'<div style="font-style:italic;color:#57606a;margin-bottom:10px">{html.escape(i["scientific"])}</div>'
            f'<div style="margin:6px 0">{badge("IUCN: " + IUCN_VI[i["iucn"]], IUCN_COLOR[i["iucn"]])}{note}</div>'
            f'<div style="margin:6px 0">{badge("Nguy hiểm: " + DANGER_VI[i["danger"]], DANGER_COLOR[i["danger"]])}</div>'
            f'<div style="margin-top:10px;font-size:15px"><b>🍽️ Chế độ ăn:</b> {html.escape(i["diet"])}</div>'
            f'<div style="margin-top:6px;font-size:15px"><b>🛡️ An toàn:</b> {html.escape(i["distance"])}</div>'
            f'<div style="margin-top:6px;font-size:15px"><b>💡 Bạn có biết?</b> {html.escape(i["fun_fact"])}</div>'
            f'{meter}</div>')


def passport_html(seen: list[str]) -> str:
    cells = "".join(
        f'<span style="display:inline-block;margin:3px;padding:4px 8px;border-radius:8px;font-size:13px;'
        f'background:{"#dafbe1" if c in seen else "#f6f8fa"};color:{"#1a7f37" if c in seen else "#8c959f"}">'
        f'{INFO[c]["emoji"] if c in seen else "❔"} {html.escape(INFO[c]["name_vi"])}</span>' for c in CLASSES)
    return (f'<div style="font-family:system-ui;color:#24292f"><b>📒 Sổ tham quan: đã gặp {len(seen)}/{len(CLASSES)} loài</b>'
            f'<div style="margin-top:6px">{cells}</div></div>')


def analyze(img, seen):
    seen = list(seen or [])
    if img is None:
        return '<div style="font-family:system-ui">Hãy chụp hoặc tải ảnh lên.</div>', passport_html(seen), seen
    d = ZP.predict(img)
    if d.accepted and d.species not in seen:
        seen.append(d.species)
    return card_html(d), passport_html(seen), seen


def build() -> gr.Blocks:
    examples_dir = os.path.join(os.path.dirname(__file__), "..", "docs", "demo", "inputs")
    examples = sorted(os.path.join(examples_dir, f) for f in os.listdir(examples_dir)) \
        if os.path.isdir(examples_dir) else []
    with gr.Blocks(title="Trợ lý tham quan sở thú") as demo:
        gr.Markdown("## 🦁 Trợ lý tham quan sở thú\nChụp hoặc tải ảnh con vật (qua hàng rào/kính cũng được). "
                    "App chỉ trả lời khi đủ tự tin; không chắc thì sẽ nói không chắc.")
        seen = gr.State([])
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="pil", sources=["upload", "webcam", "clipboard"], label="Ảnh con vật", height=360)
                btn = gr.Button("🔍 Nhận diện", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=img, label="Ảnh mẫu")
            with gr.Column(scale=1):
                card = gr.HTML()
                passport = gr.HTML(passport_html([]))
        btn.click(analyze, [img, seen], [card, passport, seen])
        img.upload(analyze, [img, seen], [card, passport, seen])
        gr.Markdown(f"<small>Model: {ZP.run} · ngưỡng {ZP.threshold:.2f} · Thông tin loài mang tính tham khảo; "
                    "luôn làm theo biển báo và nhân viên sở thú.</small>")
    return demo


if __name__ == "__main__":
    build().launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
