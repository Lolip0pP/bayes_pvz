"""Common paths, constants, and utilities for the bayes_pvz project.

Import from any script in src/:
    from common import ROOT, RAW, PROC, FIGS, TABS, SNAP, download, to_m
"""
import gzip
import shutil
import warnings
from pathlib import Path

import requests
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

# --- Paths ---
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "output" / "figs"
TABS = ROOT / "output" / "tables"

for p in [RAW / "wb", RAW / "osm", RAW / "kontur", RAW / "district", PROC, FIGS, TABS]:
    p.mkdir(parents=True, exist_ok=True)

# --- Constants ---
CRS_M = 32637          # UTM 37N (Moscow)
KREMLIN = (55.7520, 37.6175)
RES = 8                # H3 resolution 8 (~400 m)
UA = {"User-Agent": "study-project-client/1.0"}

SNAP = {
    "S0": ("v8", "2025-01-19"),
    "S1": ("v9", "2025-03-24"),
    "S2": ("v10", "2025-10-28"),
    "S3": ("v12", "2026-11-29"),
}
ORDER = list(SNAP)
INTERVALS = [(ORDER[i], ORDER[i + 1]) for i in range(len(ORDER) - 1)]
DAYS = {f"{a}_{b}": (pd.Timestamp(SNAP[b][1]) - pd.Timestamp(SNAP[a][1])).days
        for a, b in INTERVALS}

PVZ_TYPES = {1: "t34", 34: "t34", 8: "t8", 14: "t14"}


# --- Utilities ---

def download(url: str, path: Path) -> Path:
    """Download a file if it doesn't already exist."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    print(f"  Downloading {url} -> {path.relative_to(ROOT)}")
    with requests.get(url, headers=UA, stream=True, timeout=900) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path


def to_m(gdf):
    """Convert a GeoDataFrame to UTM 37N (meters)."""
    return gdf.to_crs(CRS_M)


def week_hours(s):
    """Parse workTime string into weekly hours."""
    import re
    if not isinstance(s, str) or not s:
        return np.nan
    if "руглосуточно" in s:
        return 168.0

    def dur(a, b):
        h1, m1 = map(int, a.split(":"))
        h2, m2 = map(int, b.split(":"))
        d = (h2 * 60 + m2 - h1 * 60 - m1) / 60
        return d + 24 if d <= 0 else d

    pairs = re.findall(r"(\d{1,2}:\d{2})\s*[-\u2013]\s*(\d{1,2}:\d{2})", s)
    if not pairs:
        return np.nan
    if s.lower().startswith("ежедневно") or "с пн по вск" in s:
        return 7 * dur(*pairs[0])
    total = 0.0
    for chunk in s.split(","):
        p = re.findall(r"(\d{1,2}:\d{2})\s*[-\u2013]\s*(\d{1,2}:\d{2})", chunk)
        if p:
            total += -dur(*p[0]) if "перерыв" in chunk else dur(*p[0])
    return total


def xy_m(df):
    """Convert a DataFrame with lat/lon columns to UTM (meters)."""
    import geopandas as gpd
    g = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs=4326).to_crs(CRS_M)
    return np.c_[g.x, g.y]
