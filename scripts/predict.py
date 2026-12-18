"""Kaydedilmiş hafıza bankasıyla yeni görüntüleri puanlar ve ısı haritası kaydeder.

Örnek:
    python scripts/predict.py --bank memory_banks/patchcore_wrn50/bottle.pt --input yeni.png \
        --threshold 1.8 --out tahminler/
Eşik değeri results/<ad>/<kategori>/metrics.json içindeki image_threshold'dan alınabilir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchcore_ad.data import denormalize, image_transform  # noqa: E402
from patchcore_ad.model import PatchCore  # noqa: E402
from patchcore_ad.visualize import heatmap_overlay  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bank", required=True)
    parser.add_argument("--input", required=True, help="Görüntü veya klasör")
    parser.add_argument("--threshold", type=float, default=None, help="Görüntü skoru eşiği")
    parser.add_argument("--metrics", default=None, help="Eşiği okumak için metrics.json")
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--crop", type=int, default=224)
    parser.add_argument("--out", default="predictions")
    args = parser.parse_args()

    threshold = args.threshold
    if threshold is None and args.metrics:
        threshold = json.loads(Path(args.metrics).read_text(encoding="utf-8"))["image_threshold"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PatchCore.load(args.bank, device)
    tf = image_transform(args.resize, args.crop)
    src = Path(args.input)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}) if src.is_dir() else [src]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in files:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0)
        score, amap = model.predict(x)
        image = denormalize(x[0])
        vis = heatmap_overlay(image, amap[0], float(amap.min()), float(amap.max()))
        cv2.imwrite(str(out / f"{path.stem}_heatmap.jpg"), cv2.cvtColor(np.hstack([image, vis]), cv2.COLOR_RGB2BGR))
        verdict = "" if threshold is None else (" -> HATALI" if score[0] >= threshold else " -> sağlam")
        print(f"{path.name}: skor {score[0]:.3f}{verdict}")


if __name__ == "__main__":
    main()
