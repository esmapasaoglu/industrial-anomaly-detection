"""Anomali tespiti metrikleri: görüntü/piksel AUROC, en iyi F1 ve PRO (Per-Region Overlap)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import precision_recall_curve, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray, max_pixels: int = 5_000_000, seed: int = 0) -> float:
    """Tüm pikseller üzerinde AUROC. Bellek için gerekirse sabit tohumla alt örnekleme yapılır."""
    y = masks.reshape(-1).astype(np.uint8)
    s = maps.reshape(-1)
    if y.size > max_pixels:
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        y, s = y[idx], s[idx]
    return float(roc_auc_score(y, s))


def best_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Eşik taranarak elde edilen en yüksek F1 ve o eşik."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thresholds) else 0
    return float(f1[i]), float(thresholds[i]) if len(thresholds) else 0.0


def pro_auc(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, num_thresholds: int = 200) -> float:
    """PRO eğrisi altındaki alan (FPR <= 0.3, [0,1]'e normalize). Her hatalı bölge eşit ağırlıklıdır;
    böylece büyük bir hatayı bulup küçükleri kaçıran model ödüllendirilmez (Bergmann vd., 2021).

    masks: [N,H,W] ikili, maps: [N,H,W] anomali skorları.
    """
    masks = masks.astype(bool)
    regions: list[tuple[int, np.ndarray]] = []  # (görüntü indeksi, bölge maskesi)
    for i, m in enumerate(masks):
        labeled, n = connected_components(m)
        regions.extend((i, labeled == r) for r in range(1, n + 1))
    if not regions:
        return float("nan")

    normal = ~masks
    n_normal = max(int(normal.sum()), 1)
    thresholds = np.linspace(float(maps.max()), float(maps.min()), num_thresholds)
    fprs, pros = [], []
    for t in thresholds:
        binary = maps >= t
        fprs.append((binary & normal).sum() / n_normal)
        pros.append(float(np.mean([(binary[i] & r).sum() / r.sum() for i, r in regions])))
    fprs_arr, pros_arr = np.asarray(fprs), np.asarray(pros)
    keep = fprs_arr <= fpr_limit
    if keep.sum() < 2:
        return 0.0
    x = np.concatenate([fprs_arr[keep], [fpr_limit]])
    y = np.concatenate([pros_arr[keep], [np.interp(fpr_limit, fprs_arr, pros_arr)]])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(y, x) / fpr_limit)
