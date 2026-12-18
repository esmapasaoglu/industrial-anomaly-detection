"""YAML yapılandırması."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data/mvtec"
    categories: list[str] = field(default_factory=lambda: ["bottle"])
    resize: int = 256
    crop: int = 224


@dataclass
class ModelConfig:
    backbone: str = "wide_resnet50_2"
    layers: list[str] = field(default_factory=lambda: ["layer2", "layer3"])
    patch_size: int = 3  # yerel komşuluk havuzlama penceresi
    target_dim: int = 1024  # katmanlar birleştirildikten sonra özellik boyutu
    coreset_ratio: float = 0.1  # hafıza bankasında tutulacak yama oranı
    projection_dim: int = 128  # coreset seçimi için rastgele izdüşüm boyutu
    num_neighbors: int = 9  # görüntü skoru yeniden ağırlıklandırma için komşu sayısı
    blur_sigma: float = 4.0  # anomali haritası yumuşatma


@dataclass
class Config:
    name: str = "patchcore_wrn50"
    seed: int = 0
    output_dir: str = "results"
    batch_size: int = 8
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value

    def build(cls: type, values: dict[str, Any] | None) -> Any:
        values = values or {}
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"{cls.__name__} için bilinmeyen alan(lar): {sorted(unknown)}")
        return cls(**values)

    top = {k: v for k, v in raw.items() if k not in ("data", "model")}
    return Config(**{**build(Config, top).__dict__, "data": build(DataConfig, raw.get("data")), "model": build(ModelConfig, raw.get("model"))})
