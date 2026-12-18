"""Yapılandırmadaki her kategori için PatchCore'u kurar, test eder ve özet tabloyu yazar.

Örnek:
    python scripts/run_benchmark.py --config configs/patchcore_wrn50.yaml
    python scripts/run_benchmark.py --config configs/patchcore_wrn50.yaml --set data.categories=[bottle,screw]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchcore_ad.config import load_config  # noqa: E402
from patchcore_ad.pipeline import run_category  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--threads", type=int, default=None, help="CPU iş parçacığı sayısı (varsayılan: tüm çekirdekler)")
    args = parser.parse_args()
    overrides = {k: yaml.safe_load(v) for k, _, v in (p.partition("=") for p in args.set)}
    cfg = load_config(args.config, overrides)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.threads or os.cpu_count() or 1)
    print(f"{cfg.name} | {cfg.model.backbone} {cfg.model.layers} | coreset %{cfg.model.coreset_ratio * 100:g} | {device}")

    results = []
    for category in cfg.data.categories:
        result = run_category(cfg, category, device)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))

    table = pd.DataFrame(results)
    cols = ["image_auroc", "image_f1", "pixel_auroc", "pixel_f1", "pro"]
    mean = {"category": "ortalama", **{c: round(float(table[c].mean()), 4) for c in cols}}
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)
    out = Path(cfg.output_dir) / cfg.name
    table.to_csv(out / "summary.csv", index=False)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    print(table[["category", *cols]].to_string(index=False))


if __name__ == "__main__":
    main()
