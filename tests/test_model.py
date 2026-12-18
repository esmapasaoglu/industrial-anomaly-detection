import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from patchcore_ad.config import ModelConfig, load_config
from patchcore_ad.model import PatchCore, aggregate_patches
from patchcore_ad.sampling import greedy_coreset


def test_coreset_size_and_coverage() -> None:
    torch.manual_seed(0)
    # İki uzak küme: coreset ikisinden de nokta seçmeli
    a = torch.randn(200, 16)
    b = torch.randn(200, 16) + 50
    idx = greedy_coreset(torch.cat([a, b]), ratio=0.05, projection_dim=8, seed=0)
    assert len(idx) == 20 and len(set(idx.tolist())) == 20
    assert (idx < 200).any() and (idx >= 200).any()


def test_coreset_deterministic() -> None:
    x = torch.randn(300, 32)
    assert torch.equal(greedy_coreset(x, 0.1, seed=3), greedy_coreset(x, 0.1, seed=3))


def test_aggregate_patches_shapes() -> None:
    maps = [torch.randn(2, 8, 8, 8), torch.randn(2, 16, 4, 4)]
    feats, hw = aggregate_patches(maps, patch_size=3, target_dim=12)
    assert hw == (8, 8) and feats.shape == (2 * 64, 12)


def test_patchcore_flags_out_of_distribution_image(tmp_path) -> None:
    """Düz gri görüntülerle kurulan hafızada, ortasına parlak kare eklenen görüntü daha yüksek skor almalı
    ve anomali haritası karenin olduğu yerde tepe yapmalı."""
    torch.manual_seed(0)
    cfg = ModelConfig(backbone="resnet18", layers=["layer2", "layer3"], target_dim=64, coreset_ratio=0.5, blur_sigma=1.0)
    model = PatchCore(cfg, torch.device("cpu"))
    normal = torch.zeros(4, 3, 64, 64) + 0.05 * torch.randn(4, 3, 64, 64)
    model.fit(DataLoader(TensorDataset(normal), batch_size=2))
    test = torch.zeros(2, 3, 64, 64)
    test[1, :, 24:40, 24:40] = 3.0
    scores, maps = model.predict(test)
    assert maps.shape == (2, 64, 64)
    assert scores[1] > scores[0]
    peak = np.unravel_index(np.argmax(maps[1]), maps[1].shape)
    assert 16 <= peak[0] <= 48 and 16 <= peak[1] <= 48

    model.save(tmp_path / "bank.pt")
    loaded = PatchCore.load(tmp_path / "bank.pt", torch.device("cpu"))
    assert np.allclose(loaded.predict(test)[0], scores, atol=1e-4)


def test_config_override(tmp_path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nmodel:\n  coreset_ratio: 0.2\n", encoding="utf-8")
    cfg = load_config(p, {"data.categories": ["screw"]})
    assert cfg.model.coreset_ratio == 0.2 and cfg.data.categories == ["screw"] and cfg.name == "t"
