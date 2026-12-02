"""Phần dùng chung cho train / chọn ngưỡng / đo / app: model, transform, augmentation."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFilter
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"arch không hỗ trợ: {arch}")
    return m


def head_parameters(model: nn.Module, arch: str):
    return (model.classifier if arch == "mobilenet_v3_large" else model.fc).parameters()


class FenceOverlay:
    """Vẽ lưới hàng rào / song chắn lên ảnh để mô phỏng chụp qua chuồng.

    Lưới thép dạng ô vuông hoặc mắt cáo (xoay 45°), hoặc song sắt dọc; màu xám/đen/xanh,
    độ dày và khoảng cách ngẫu nhiên, có làm mờ nhẹ vì hàng rào thường nằm ngoài vùng nét.
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        big = int((w * w + h * h) ** 0.5) + 2
        layer = Image.new("RGBA", (big, big), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        shade = random.choice([(40, 40, 40), (90, 90, 90), (150, 150, 150), (30, 70, 40)])
        alpha = random.randint(140, 230)
        color = (*shade, alpha)
        gap = random.randint(max(12, w // 14), max(20, w // 5))
        width = random.randint(1, max(2, w // 60))
        style = random.choice(["grid", "bars"])
        for x in range(0, big, gap):
            d.line([(x, 0), (x, big)], fill=color, width=width)
        if style == "grid":
            for y in range(0, big, gap):
                d.line([(0, y), (big, y)], fill=color, width=width)
        angle = random.choice([0, 45, random.uniform(-15, 15)])
        layer = layer.rotate(angle, resample=Image.Resampling.BILINEAR)
        left, top = (big - w) // 2, (big - h) // 2
        layer = layer.crop((left, top, left + w, top + h))
        if random.random() < 0.6:
            layer = layer.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.0)))
        out = img.convert("RGBA")
        out.alpha_composite(layer)
        return out.convert("RGB")


class GlassGlare:
    """Vệt loá mờ trên kính chuồng."""

    def __init__(self, p: float = 0.25):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        cx, cy = random.randint(0, w), random.randint(0, h)
        rx, ry = random.randint(w // 8, w // 2), random.randint(h // 10, h // 3)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(255, 255, 255, random.randint(50, 120)))
        layer = layer.filter(ImageFilter.GaussianBlur(max(w, h) / 15))
        out = img.convert("RGBA")
        out.alpha_composite(layer)
        return out.convert("RGB")


def train_transform(zoo_aug: bool = True) -> transforms.Compose:
    ops = [transforms.RandomResizedCrop(IMG_SIZE, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
           transforms.RandomHorizontalFlip()]
    if zoo_aug:
        ops += [FenceOverlay(p=0.5), GlassGlare(p=0.25),
                transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.3, 2.0))], p=0.2)]
    ops += [transforms.ColorJitter(0.3, 0.3, 0.3, 0.03), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


def eval_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def read_split(split: str) -> list[dict]:
    with (DATASET / "split.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


class SplitDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, classes: list[str], transform, ood: bool = False):
        self.rows = read_split(split)
        self.classes, self.transform, self.ood = classes, transform, ood
        self.idx = {c: i for i, c in enumerate(classes)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(DATASET / r["path"]).convert("RGB")
        target = -1 if self.ood else self.idx[r["label"]]
        return self.transform(img), target


def load_checkpoint(path: Path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_loader(model: nn.Module, loader, dev) -> tuple[torch.Tensor, torch.Tensor]:
    model.to(dev).eval()
    probs, targets = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(dev)), dim=1).cpu())
        targets.append(y)
    return torch.cat(probs), torch.cat(targets)
