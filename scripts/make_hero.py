"""README kapak görseli: her kategoriden bir hatalı ürün, ısı haritası ve tahmin.

Kullanım:
    python scripts/make_hero.py --experiment patchcore_wrn50 --out docs/figures/hero.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchcore_ad.config import load_config
from patchcore_ad.data import MVTecDataset, denormalize
from patchcore_ad.model import PatchCore
from patchcore_ad.visualize import heatmap_overlay, segmentation_overlay


def pick_example(model: PatchCore, ds: MVTecDataset) -> dict:
    """Her hata tipinin ilk görüntüsünü puanlar, en yüksek skorluyu döndürür."""
    first_of_type: dict[str, int] = {}
    for i, s in enumerate(ds.samples):
        if s.label == 1 and s.defect_type not in first_of_type:
            first_of_type[s.defect_type] = i
    best: dict | None = None
    for idx in first_of_type.values():
        x, m, _, defect, _ = ds[idx]
        score, amap = model.predict(x.unsqueeze(0))
        if best is None or score[0] > best["score"]:
            best = {"image": denormalize(x), "mask": m[0].numpy().astype(np.uint8),
                    "map": amap[0], "score": float(score[0]), "defect": defect}
    assert best is not None
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="patchcore_wrn50")
    parser.add_argument("--config", default="configs/patchcore_wrn50.yaml")
    parser.add_argument("--out", default="docs/figures/hero.png")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cats = cfg.data.categories
    fig, axes = plt.subplots(3, len(cats), figsize=(3.2 * len(cats), 9.6))
    for col, cat in enumerate(cats):
        model = PatchCore.load(Path("memory_banks") / args.experiment / f"{cat}.pt", device)
        metrics = json.loads((Path("results") / args.experiment / cat / "metrics.json").read_text(encoding="utf-8"))
        ds = MVTecDataset(cfg.data.root, cat, "test", cfg.data.resize, cfg.data.crop)
        with torch.no_grad():
            ex = pick_example(model, ds)
        thr = metrics["pixel_threshold"]
        vmin, vmax = float(ex["map"].min()), max(float(ex["map"].max()), thr * 1.2)
        panels = [ex["image"], heatmap_overlay(ex["image"], ex["map"], vmin, vmax),
                  segmentation_overlay(ex["image"], (ex["map"] > thr).astype(np.uint8), ex["mask"])]
        for row, img in enumerate(panels):
            axes[row, col].imshow(img)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[0, col].set_title(f"{cat} · {ex['defect']}", fontsize=11)
    for row, label in enumerate(["Hatalı ürün", "Anomali haritası", "Tahmin (kırmızı)\ngerçek (yeşil)"]):
        axes[row, 0].set_ylabel(label, fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
