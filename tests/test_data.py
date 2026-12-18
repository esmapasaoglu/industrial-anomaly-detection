from pathlib import Path

import numpy as np
from PIL import Image

from patchcore_ad.data import MVTecDataset, collect_samples


def _make_category(root: Path) -> None:
    cat = root / "widget"
    for d in ("train/good", "test/good", "test/scratch", "ground_truth/scratch"):
        (cat / d).mkdir(parents=True)
    img = Image.fromarray(np.full((40, 40, 3), 120, dtype=np.uint8))
    img.save(cat / "train/good/000.png")
    img.save(cat / "test/good/000.png")
    img.save(cat / "test/scratch/000.png")
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    Image.fromarray(mask).save(cat / "ground_truth/scratch/000_mask.png")


def test_collect_and_load(tmp_path: Path) -> None:
    _make_category(tmp_path)
    samples = collect_samples(tmp_path, "widget", "test")
    assert [s.label for s in samples] == [0, 1]
    ds = MVTecDataset(tmp_path, "widget", "test", resize=32, crop=28)
    image, mask, label, defect, _ = ds[1]
    assert image.shape == (3, 28, 28) and mask.shape == (1, 28, 28)
    assert label == 1 and defect == "scratch" and mask.sum() > 0
    _, good_mask, *_ = ds[0]
    assert good_mask.sum() == 0
