"""PatchCore: ön eğitimli CNN'in orta katman yamalarından sağlam ürün hafızası kurup
yeni görüntünün yamalarını en yakın komşu mesafesiyle puanlar."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from .config import ModelConfig
from .sampling import greedy_coreset


class FeatureExtractor(nn.Module):
    """Dondurulmuş omurgadan istenen ara katman çıktılarını alır."""

    def __init__(self, backbone: str, layers: list[str]) -> None:
        super().__init__()
        weights = {
            "wide_resnet50_2": models.Wide_ResNet50_2_Weights.IMAGENET1K_V1,
            "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
            "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
        }
        if backbone not in weights:
            raise ValueError(f"Desteklenmeyen omurga: {backbone}")
        net = getattr(models, backbone)(weights=weights[backbone])
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.blocks = nn.ModuleDict({name: getattr(net, name) for name in ("layer1", "layer2", "layer3", "layer4")})
        last = max(int(l[-1]) for l in layers)
        self.blocks = nn.ModuleDict({k: v for k, v in self.blocks.items() if int(k[-1]) <= last})
        self.layers = layers
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        outputs = []
        for name, block in self.blocks.items():
            x = block(x)
            if name in self.layers:
                outputs.append(x)
        return outputs


def aggregate_patches(feature_maps: list[torch.Tensor], patch_size: int, target_dim: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Katmanları yerel ortalama havuzlama ile birleştirir, ilk katmanın çözünürlüğüne getirir ve
    her yamayı sabit boyutlu bir vektöre indirger. Dönüş: [B*H*W, target_dim], (H, W)."""
    ref_h, ref_w = feature_maps[0].shape[-2:]
    pooled = []
    for fmap in feature_maps:
        fmap = F.avg_pool2d(fmap, kernel_size=patch_size, stride=1, padding=patch_size // 2)
        if fmap.shape[-2:] != (ref_h, ref_w):
            fmap = F.interpolate(fmap, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
        b, c, h, w = fmap.shape
        # Her katmanı kanal ekseninde eşit boyuta indir (adaptif ortalama havuzlama)
        fmap = fmap.permute(0, 2, 3, 1).reshape(-1, 1, c)
        pooled.append(F.adaptive_avg_pool1d(fmap, target_dim).squeeze(1))
    features = torch.stack(pooled, dim=1)  # [N, katman, target_dim]
    features = F.adaptive_avg_pool1d(features.reshape(features.shape[0], 1, -1), target_dim).squeeze(1)
    return features, (ref_h, ref_w)


class PatchCore:
    def __init__(self, cfg: ModelConfig, device: torch.device, seed: int = 0) -> None:
        self.cfg = cfg
        self.device = device
        self.seed = seed
        self.extractor = FeatureExtractor(cfg.backbone, cfg.layers).to(device)
        self.memory_bank: torch.Tensor | None = None
        self.feature_hw: tuple[int, int] | None = None

    @torch.no_grad()
    def embed(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        return aggregate_patches(self.extractor(images.to(self.device)), self.cfg.patch_size, self.cfg.target_dim)

    @torch.no_grad()
    def fit(self, loader: DataLoader) -> dict[str, int]:
        """Yalnızca sağlam eğitim görüntülerinden hafıza bankası kurar (geri yayılım yok)."""
        all_features = []
        for images, *_ in tqdm(loader, desc="özellik çıkarımı", leave=False):
            feats, self.feature_hw = self.embed(images)
            all_features.append(feats.cpu())
        features = torch.cat(all_features)
        idx = greedy_coreset(features.to(self.device), self.cfg.coreset_ratio, self.cfg.projection_dim, self.seed)
        self.memory_bank = features[idx.cpu()].to(self.device)
        return {"patches": features.shape[0], "memory_bank": self.memory_bank.shape[0]}

    @torch.no_grad()
    def _nearest(self, queries: torch.Tensor, k: int, chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.memory_bank is not None, "Önce fit() çağrılmalı"
        dists, idxs = [], []
        for start in range(0, queries.shape[0], chunk):
            d = torch.cdist(queries[start : start + chunk], self.memory_bank)
            values, indices = d.topk(k, dim=1, largest=False)
            dists.append(values)
            idxs.append(indices)
        return torch.cat(dists), torch.cat(idxs)

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Görüntü skorları [B] ve giriş çözünürlüğünde anomali haritaları [B,H,W] döner."""
        assert self.memory_bank is not None and self.feature_hw is not None
        b, _, in_h, in_w = images.shape
        feats, (h, w) = self.embed(images)
        patch_dist, patch_idx = self._nearest(feats, k=1)
        patch_scores = patch_dist[:, 0].reshape(b, h * w)

        # Görüntü skoru: en anormal yamanın mesafesi, o yamanın hafızadaki komşusunun ne kadar
        # "yalnız" olduğuna göre yeniden ağırlıklandırılır (makaledeki Denklem 7).
        image_scores = []
        for i in range(b):
            j = int(torch.argmax(patch_scores[i]))
            query = feats[i * h * w + j : i * h * w + j + 1]
            nearest = self.memory_bank[patch_idx[i * h * w + j, 0] : patch_idx[i * h * w + j, 0] + 1]
            k = min(self.cfg.num_neighbors, self.memory_bank.shape[0])
            _, nn_idx = self._nearest(nearest, k=k)
            neighbors = self.memory_bank[nn_idx[0]]
            dists_to_query = torch.cdist(query, neighbors)[0]
            weight = 1 - torch.softmax(dists_to_query, dim=0)[0]
            image_scores.append(float(weight * patch_scores[i, j]))

        maps = patch_scores.reshape(b, 1, h, w)
        maps = F.interpolate(maps, size=(in_h, in_w), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        maps = np.stack([gaussian_filter(m, sigma=self.cfg.blur_sigma) for m in maps])
        return np.asarray(image_scores, dtype=np.float32), maps.astype(np.float32)

    def save(self, path: str | Path) -> None:
        assert self.memory_bank is not None
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"memory_bank": self.memory_bank.cpu(), "feature_hw": self.feature_hw, "cfg": self.cfg.__dict__}, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> "PatchCore":
        state = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(ModelConfig(**state["cfg"]), device)
        model.memory_bank = state["memory_bank"].to(device)
        model.feature_hw = tuple(state["feature_hw"])
        return model


def memory_bank_megabytes(bank: torch.Tensor) -> float:
    return bank.numel() * bank.element_size() / 2**20


def expected_bank_size(num_images: int, feature_hw: tuple[int, int], ratio: float) -> int:
    return max(1, int(round(num_images * feature_hw[0] * feature_hw[1] * ratio)))


