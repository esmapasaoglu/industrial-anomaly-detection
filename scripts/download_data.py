"""MVTec AD kategorilerini indirir ve açar.

Veri seti CC BY-NC-SA 4.0 lisanslıdır (yalnızca ticari olmayan kullanım):
https://www.mvtec.com/company/research/datasets/mvtec-ad

Kullanım:
    python scripts/download_data.py --categories bottle screw --out data/mvtec
    python scripts/download_data.py --categories all --out data/mvtec   # ~4.9 GB
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchcore_ad.data import MVTEC_CATEGORIES  # noqa: E402

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/{}.tar.xz"


def safe_extract(archive: Path, dest: Path) -> None:
    """Arşiv dışına yazmaya çalışan (../ içeren) girdileri reddederek açar."""
    dest = dest.resolve()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest)):
                raise RuntimeError(f"Güvensiz arşiv girdisi: {member.name}")
        tar.extractall(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=["bottle"])
    parser.add_argument("--out", default="data/mvtec")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()

    categories = list(MVTEC_CATEGORIES) if args.categories == ["all"] else args.categories
    unknown = set(categories) - set(MVTEC_CATEGORIES)
    if unknown:
        parser.error(f"Bilinmeyen kategori(ler): {sorted(unknown)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for category in categories:
        if (out / category / "train").exists():
            print(f"{category}: zaten mevcut, atlanıyor")
            continue
        archive = out / f"{category}.tar.xz"
        if not archive.exists():
            print(f"{category}: indiriliyor...")
            try:
                urllib.request.urlretrieve(BASE_URL.format(category), archive)
            except urllib.error.HTTPError as err:
                archive.unlink(missing_ok=True)
                sys.exit(
                    f"{category}: indirme başarısız (HTTP {err.code}). Arşivi resmi sayfadan elle indirip "
                    f"{out}/ klasörüne koyun ve bu komutu tekrar çalıştırın:\n"
                    "https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads"
                )
        print(f"{category}: açılıyor...")
        safe_extract(archive, out)
        if not args.keep_archives:
            archive.unlink()
    print("Tamam.")


if __name__ == "__main__":
    main()
