"""Generate EDA plots. Usage: python src/04_eda.py"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RAW, PROC, CRS_M, KREMLIN, RES, to_m, SNAP
from common import PVZ_TYPES, ORDER, INTERVALS, DAYS
import numpy as np, pandas as pd, geopandas as gpd, h3, pyogrio, pyproj
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hexes = gpd.read_file(PROC / 'hexes.gpkg')
    points = pd.read_parquet(PROC / 'points_S2_S3.parquet')

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
    spec = [("pop_dens", "Плотность населения, чел./км²", "Blues"),
            ("res_share", "Доля жилья в площади зданий", "Blues"),
            ("price_m2", "Индекс цены жилья, руб./м² (2018-2021)", "Blues"),
            ("N_S2", "ПВЗ WB в гексагоне, 10.2025", "Blues")]
    for ax, (c, t, cm) in zip(axes, spec):
        hexes.plot(column=c, cmap=cm, scheme="quantiles", k=6, legend=True, ax=ax, linewidth=0,
                   legend_kwds={"fontsize": 7, "loc": "lower left", "frameon": False})
        mkad.boundary.plot(ax=ax, color="#555", linewidth=0.6)
        ax.set_title(t, fontsize=10)
        ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(FIGS / "01_maps_covariates.png", dpi=150)
    plt.show()

    # корреляции
    cols = ["N_S2", "pop_dens", "res_share", "fl_business", "n_office_poi", "price_m2", "new_share", "dist_center",
            "dist_metro", "n_malls", "n_comp", "entryc_S2_S3", "exitc_S2_S3"]
    hexes[cols].corr(method="spearman").round(2)

    print("EDA figures saved to", FIGS)


if __name__ == "__main__":
    main()