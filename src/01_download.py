"""Download all raw data.

Usage: python src/01_download.py

Downloads (idempotent — skips files that already exist):
- 4 WB registry snapshots (all-poo-fr-{v8,v9,v10,v12}.json)
- OSM Moscow (PBF, ~200 MB)
- Kontur Population 2023 (gpkg)
- Russia Real Estate 2021 (HuggingFace CSV -> parquet)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RAW, download, SNAP, SNAP  # noqa


def main():
    print("=" * 60)
    print("01_download: Downloading raw data")
    print("=" * 60)

    # WB snapshots
    print("\n[1/4] WB registry snapshots")
    for s, (v, d) in SNAP.items():
        js = RAW / "wb" / f"all-poo-fr-{v}.json"
        download(f"https://static-basket-01.wb.ru/vol0/data/all-poo-fr-{v}.json", js)
        print(f"  {s} ({v}, {d}): {js.stat().st_size / 1e6:.1f} MB")

    # Kontur
    print("\n[2/4] Kontur Population 2023")
    import gzip, shutil

    kontur_gz = download(
        "https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/"
        "kontur_population_RU_20231101.gpkg.gz",
        RAW / "kontur" / "kontur_population_RU_20231101.gpkg.gz",
    )
    kontur_gpkg = RAW / "kontur" / "kontur_population_RU_20231101.gpkg"
    if not kontur_gpkg.exists():
        with gzip.open(kontur_gz, "rb") as a, open(kontur_gpkg, "wb") as b:
            shutil.copyfileobj(a, b)
        print(f"  Extracted: {kontur_gpkg.stat().st_size / 1e6:.1f} MB")
    else:
        print(f"  Already exists: {kontur_gpkg.stat().st_size / 1e6:.1f} MB")

    # OSM Moscow
    print("\n[3/4] OSM Moscow (PBF)")
    pbf = download(
        "https://download.bbbike.org/osm/bbbike/Moscow/Moscow.osm.pbf",
        RAW / "osm" / "Moscow.osm.pbf",
    )
    print(f"  {pbf.stat().st_size / 1e6:.1f} MB")

    # Realty
    print("\n[4/4] Russia Real Estate 2021")
    import pandas as pd

    realty_csv = RAW / "district" / "realty_2021.csv"
    realty_msk = RAW / "district" / "realty_2021_moscow.parquet"
    if not realty_msk.exists():
        download(
            "https://huggingface.co/datasets/daniilakk/Russia_Real_Estate_2021/resolve/main/data.csv",
            realty_csv,
        )
        parts = [
            c[c.geo_lat.between(55.55, 55.95) & c.geo_lon.between(37.3, 37.9)]
            for c in pd.read_csv(realty_csv, chunksize=500_000)
        ]
        pd.concat(parts).to_parquet(realty_msk)
        print(f"  Filtered Moscow: {realty_msk.stat().st_size / 1e6:.1f} MB")
    else:
        print(f"  Already exists: {realty_msk.stat().st_size / 1e6:.1f} MB")

    # Summary
    print("\n" + "=" * 60)
    print("Done. Raw files:")
    print("=" * 60)
    for f in sorted(RAW.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(RAW)!s:55} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
