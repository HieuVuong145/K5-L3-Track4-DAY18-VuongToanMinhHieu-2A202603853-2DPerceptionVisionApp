"""Lõi quyết định của app: ảnh → (loài, độ tin cậy) → trả thẻ thông tin hoặc từ chối."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps

from common import ROOT, eval_transform, load_checkpoint
from zoo_info import DANGER_VI, INFO, IUCN_VI

REJECT_MSG = ("Chưa đủ độ tin cậy — vui lòng chụp gần hơn, rõ hơn, "
              "hoặc loài này không có trong danh mục sở thú.")


@dataclass
class Decision:
    accepted: bool
    species: str            # slug top-1 (kể cả khi bị từ chối)
    confidence: float       # max_prob
    threshold: float
    top3: list[tuple[str, float]]

    @property
    def info(self) -> dict:
        return INFO[self.species]


class ZooPredictor:
    def __init__(self, weights: Path = ROOT / "models" / "final.pt",
                 conf_file: Path = ROOT / "models" / "conf.txt"):
        self.model, ckpt = load_checkpoint(weights)
        self.classes: list[str] = ckpt["classes"]
        self.threshold = float(Path(conf_file).read_text().strip())
        self.tf = eval_transform()
        self.run = ckpt.get("run", "?")

    @torch.no_grad()
    def predict(self, img: Image.Image) -> Decision:
        img = ImageOps.exif_transpose(img).convert("RGB")
        probs = torch.softmax(self.model(self.tf(img).unsqueeze(0)), dim=1)[0]
        top = probs.topk(3)
        top3 = [(self.classes[i], float(v)) for v, i in zip(top.values, top.indices)]
        species, conf = top3[0]
        return Decision(conf >= self.threshold, species, conf, self.threshold, top3)


def describe(d: Decision) -> str:
    """Bản text của quyết định (dùng cho CLI)."""
    if not d.accepted:
        guess = ", ".join(f"{INFO[s]['name_vi']} {p:.0%}" for s, p in d.top3)
        return f"⚠️  {REJECT_MSG}\n   (độ tin cậy {d.confidence:.0%} < ngưỡng {d.threshold:.0%}; gợi ý: {guess})"
    i = d.info
    lines = [f"{i['emoji']} {i['name_vi']} — {i['scientific']}  (độ tin cậy {d.confidence:.0%})",
             f"   Chế độ ăn: {i['diet']}",
             f"   Bảo tồn IUCN: {IUCN_VI[i['iucn']]}" + (f" · {i['iucn_note']}" if i.get("iucn_note") else ""),
             f"   Mức nguy hiểm: {DANGER_VI[i['danger']]} · An toàn: {i['distance']}",
             f"   Bạn có biết? {i['fun_fact']}"]
    return "\n".join(lines)
