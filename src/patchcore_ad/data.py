"""MVTec AD klasör yapısı için veri kümesi.

    <root>/<kategori>/train/good/*.png
    <root>/<kategori>/test/<good|hata_tipi>/*.png
    <root>/<kategori>/ground_truth/<hata_tipi>/<ad>_mask.png
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MVTEC_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)


@dataclass(frozen=True)
class Sample:
    image_path: Path
    mask_path: Path | None
    label: int  # 0 = sağlam, 1 = hatalı
    defect_type: str


def collect_samples(root: str | Path, category: str, split: str) -> list[Sample]:
    base = Path(root) / category
    if not (base / split).exists():
        raise FileNotFoundError(f"{base / split} bulunamadı. Önce scripts/download_data.py çalıştırın.")
    samples: list[Sample] = []
    for defect_dir in sorted(p for p in (base / split).iterdir() if p.is_dir()):
        defect = defect_dir.name
        for image_path in sorted(defect_dir.glob("*.png")):
            if defect == "good":
                samples.append(Sample(image_path, None, 0, defect))
            else:
                mask = base / "ground_truth" / defect / f"{image_path.stem}_mask.png"
                samples.append(Sample(image_path, mask if mask.exists() else None, 1, defect))
    return samples


def image_transform(resize: int, crop: int) -> T.Compose:
    return T.Compose([
        T.Resize((resize, resize), interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(crop),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def mask_transform(resize: int, crop: int) -> T.Compose:
    return T.Compose([
        T.Resize((resize, resize), interpolation=T.InterpolationMode.NEAREST),
        T.CenterCrop(crop),
        T.ToTensor(),
    ])


class MVTecDataset(Dataset):
    """(görüntü [3,H,W], maske [1,H,W], etiket, hata tipi, yol) döner."""

    def __init__(self, root: str | Path, category: str, split: str, resize: int = 256, crop: int = 224) -> None:
        self.samples = collect_samples(root, category, split)
        self.image_tf = image_transform(resize, crop)
        self.mask_tf = mask_transform(resize, crop)
        self.crop = crop

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, str, str]:
        s = self.samples[index]
        image = self.image_tf(Image.open(s.image_path).convert("RGB"))
        if s.mask_path is not None:
            mask = (self.mask_tf(Image.open(s.mask_path).convert("L")) > 0.5).float()
        else:
            mask = torch.zeros(1, self.crop, self.crop)
        return image, mask, s.label, s.defect_type, str(s.image_path)


def denormalize(image: torch.Tensor) -> np.ndarray:
    """Normalize edilmiş [3,H,W] tensörü görselleştirme için uint8 RGB'ye çevirir."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    out = (image.cpu() * std + mean).clamp(0, 1)
    return (out.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
