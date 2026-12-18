"""Tek kategori için uçtan uca: hafıza bankası kur -> test et -> metrikleri ve görselleri kaydet."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import MVTecDataset, denormalize
from .metrics import best_f1, image_auroc, pixel_auroc, pro_auc
from .model import PatchCore, memory_bank_megabytes
from .visualize import anomaly_grid, score_histogram


def run_category(cfg: Config, category: str, device: torch.device, save_bank: bool = True) -> dict:
    out = Path(cfg.output_dir) / cfg.name / category
    out.mkdir(parents=True, exist_ok=True)
    d = cfg.data
    train_ds = MVTecDataset(d.root, category, "train", d.resize, d.crop)
    test_ds = MVTecDataset(d.root, category, "test", d.resize, d.crop)

    model = PatchCore(cfg.model, device, cfg.seed)
    t0 = time.time()
    fit_info = model.fit(DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False))
    fit_seconds = time.time() - t0
    if save_bank:
        model.save(Path("memory_banks") / cfg.name / f"{category}.pt")

    images, masks, labels, defects, scores, maps = [], [], [], [], [], []
    t0 = time.time()
    for x, m, y, defect, _ in DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False):
        s, a = model.predict(x)
        scores.append(s)
        maps.append(a)
        masks.append(m[:, 0].numpy())
        labels.append(y.numpy())
        defects.extend(defect)
        images.extend(denormalize(img) for img in x)
    infer_seconds = time.time() - t0
    scores_arr, maps_arr = np.concatenate(scores), np.concatenate(maps)
    masks_arr, labels_arr = np.concatenate(masks).astype(np.uint8), np.concatenate(labels)

    f1, image_threshold = best_f1(labels_arr, scores_arr)
    pixel_f1, pixel_threshold = best_f1(*_pixel_sample(masks_arr, maps_arr))
    result = {
        "category": category,
        "train_images": len(train_ds),
        "test_images": len(test_ds),
        "test_defective": int(labels_arr.sum()),
        "image_auroc": round(image_auroc(labels_arr, scores_arr), 4),
        "image_f1": round(f1, 4),
        "pixel_auroc": round(pixel_auroc(masks_arr, maps_arr), 4),
        "pixel_f1": round(pixel_f1, 4),
        "pro": round(pro_auc(masks_arr, maps_arr), 4),
        "memory_bank_patches": fit_info["memory_bank"],
        "memory_bank_mb": round(memory_bank_megabytes(model.memory_bank), 1),
        "fit_seconds": round(fit_seconds, 1),
        "inference_ms_per_image": round(1000 * infer_seconds / len(test_ds), 1),
        "image_threshold": round(image_threshold, 4),
        "pixel_threshold": round(pixel_threshold, 4),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Görseller: her hata tipinden en yüksek skorlu örnek + bir sağlam örnek
    vmin, vmax = float(np.percentile(maps_arr, 1)), float(np.percentile(maps_arr, 99.9))
    rows, seen = [], set()
    for i in np.argsort(-scores_arr):
        if labels_arr[i] == 1 and defects[i] not in seen:
            seen.add(defects[i])
            rows.append(i)
    good = [i for i in np.argsort(scores_arr) if labels_arr[i] == 0][:1]
    picked = rows[:4] + good
    anomaly_grid(
        [{"image": images[i], "mask": masks_arr[i], "map": maps_arr[i], "score": float(scores_arr[i]),
          "defect": defects[i], "label": int(labels_arr[i])} for i in picked],
        out / "examples.png", vmin, vmax, pixel_threshold,
        f"PatchCore · {category} · görüntü AUROC {result['image_auroc']:.3f}",
    )
    score_histogram(scores_arr, labels_arr, image_threshold, out / "score_hist.png", f"{category}: skor dağılımı")
    return result


def _pixel_sample(masks: np.ndarray, maps: np.ndarray, max_pixels: int = 2_000_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    y, s = masks.reshape(-1), maps.reshape(-1)
    if y.size > max_pixels:
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        y, s = y[idx], s[idx]
    return y, s
