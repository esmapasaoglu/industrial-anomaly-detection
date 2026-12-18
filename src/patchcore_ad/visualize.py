"""Anomali haritası görselleştirmeleri."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def heatmap_overlay(image: np.ndarray, amap: np.ndarray, vmin: float, vmax: float, alpha: float = 0.5) -> np.ndarray:
    norm = np.clip((amap - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return (image * (1 - alpha) + color * alpha).astype(np.uint8)


def segmentation_overlay(image: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = image.copy()
    out[pred.astype(bool)] = (0.5 * out[pred.astype(bool)] + 0.5 * np.array([255, 60, 60])).astype(np.uint8)
    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (60, 255, 60), 2)
    return out


def anomaly_grid(rows: list[dict], path: str | Path, vmin: float, vmax: float, threshold: float, title: str) -> None:
    """rows: {'image','mask','map','score','defect','label'} — her satır 4 panel."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3 * len(rows)))
    axes = np.atleast_2d(axes)
    headers = ["Görüntü", "Gerçek hata", "Anomali haritası", "Tahmin (kırmızı) / gerçek (yeşil)"]
    for i, r in enumerate(rows):
        panels = [
            r["image"],
            r["mask"],
            heatmap_overlay(r["image"], r["map"], vmin, vmax),
            segmentation_overlay(r["image"], r["map"] >= threshold, r["mask"]),
        ]
        for j, p in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(p, cmap="gray" if p.ndim == 2 else None, vmin=0, vmax=1 if p.ndim == 2 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(headers[j], fontsize=10)
        axes[i, 0].set_ylabel(f"{r['defect']}\nskor {r['score']:.2f}", fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def score_histogram(scores: np.ndarray, labels: np.ndarray, threshold: float, path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.linspace(scores.min(), scores.max(), 30)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.7, label="Sağlam", color="#2a9d8f")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.7, label="Hatalı", color="#e76f51")
    ax.axvline(threshold, color="black", ls="--", lw=1, label="F1-optimal eşik")
    ax.set_xlabel("Görüntü anomali skoru")
    ax.set_ylabel("Görüntü sayısı")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
