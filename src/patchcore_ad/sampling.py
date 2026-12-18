"""Açgözlü (greedy) k-merkez coreset seçimi.

Hafıza bankasındaki milyonlarca yamadan, tüm dağılımı en iyi kapsayan küçük bir alt küme seçilir:
her adımda mevcut merkezlere en uzak nokta eklenir (2-yaklaşık k-merkez). Hesap, Johnson–Lindenstrauss
gereği mesafeleri koruyan rastgele düşük boyutlu bir izdüşüm üzerinde yapılır.
"""
from __future__ import annotations

import torch


def greedy_coreset(
    features: torch.Tensor,
    ratio: float,
    projection_dim: int | None = 128,
    seed: int = 0,
    start_index: int | None = None,
) -> torch.Tensor:
    """features [N, D] içinden seçilen satırların indekslerini döner (uzunluk = ceil(N * ratio))."""
    if not 0 < ratio <= 1:
        raise ValueError("ratio (0, 1] aralığında olmalı")
    n = features.shape[0]
    k = max(1, int(round(n * ratio)))
    if k >= n:
        return torch.arange(n)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    reduced = features
    if projection_dim is not None and projection_dim < features.shape[1]:
        proj = torch.randn(features.shape[1], projection_dim, generator=generator) / projection_dim**0.5
        reduced = features @ proj.to(features.device, features.dtype)

    if start_index is None:
        start_index = int(torch.randint(n, (1,), generator=generator).item())
    selected = [start_index]
    min_dist = torch.cdist(reduced, reduced[start_index : start_index + 1]).squeeze(1)
    for _ in range(k - 1):
        idx = int(torch.argmax(min_dist).item())
        selected.append(idx)
        min_dist = torch.minimum(min_dist, torch.cdist(reduced, reduced[idx : idx + 1]).squeeze(1))
    return torch.tensor(selected, dtype=torch.long)
