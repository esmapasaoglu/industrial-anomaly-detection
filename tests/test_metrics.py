import numpy as np

from patchcore_ad.metrics import best_f1, image_auroc, pixel_auroc, pro_auc


def test_image_auroc_perfect_and_random() -> None:
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert image_auroc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_best_f1_finds_separating_threshold() -> None:
    f1, thr = best_f1(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert f1 == 1.0 and 0.2 < thr <= 0.8


def test_pixel_auroc_with_perfect_map() -> None:
    masks = np.zeros((2, 8, 8), dtype=np.uint8)
    masks[0, 2:4, 2:4] = 1
    assert pixel_auroc(masks, masks.astype(float)) == 1.0


def test_pro_perfect_and_region_weighting() -> None:
    masks = np.zeros((1, 32, 32), dtype=np.uint8)
    masks[0, 2:4, 2:4] = 1  # küçük bölge
    masks[0, 10:30, 10:30] = 1  # büyük bölge
    assert pro_auc(masks, masks.astype(float)) > 0.99
    # sadece büyük bölgeyi bulan harita: piksel bazında çoğu doğru, ama PRO yaklaşık yarıya düşer
    only_big = np.zeros_like(masks, dtype=float)
    only_big[0, 10:30, 10:30] = 1
    assert 0.4 < pro_auc(masks, only_big) < 0.6


def test_pro_nan_without_defects() -> None:
    assert np.isnan(pro_auc(np.zeros((1, 4, 4)), np.random.rand(1, 4, 4)))
