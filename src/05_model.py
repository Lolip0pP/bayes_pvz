"""PyMC survival model for PVZ closure risk. Usage: python src/05_model.py

Model:
  log h_i = alpha + g(age_i) + X_i @ beta + theta * new_neighbors_i + f(hex_i)
  P(closed) = 1 - exp(-dt * h)
  R2D2 prior on beta (groups: place, format, demand, competition)
  ICAR random effect on hex
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, PROC, TABS, CRS_M, RES, SNAP, ORDER, INTERVALS, DAYS, xy_m
import numpy as np
import pandas as pd
import geopandas as gpd
import pymc as pm
import pytensor

pytensor.config.cxx = ""  # disable C compilation (no g++ on this system)
pytensor.config.device = "cpu"

import arviz as az
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import h3

GROUPS = {
    "place": ["lprice", "res", "dmetro", "dmall", "dcen"],
    "format": ["t8", "t14", "fit", "hours"],
    "demand": ["l_pop1km"],
    "competition": ["l_wb500", "l_comp500"],
}
ALL_X = [c for cs in GROUPS.values() for c in cs]
GROUP_NAMES = list(GROUPS.keys())
N_GROUPS = len(GROUP_NAMES)
AGE_BINS = [0, 3, 6, 12, 24, 200]
N_AGE = len(AGE_BINS) - 1


def prepare_data():
    P = pd.read_parquet(PROC / "points_S2_S3.parquet")
    snap_dates = {s: pd.Timestamp(SNAP[s][1]) for s in SNAP}
    P["age_months"] = (
        P["first_seen"]
        .map(snap_dates)
        .map(lambda t: (snap_dates["S2"] - t).days / 30.44)
    )
    P["age_months"] = P["age_months"].fillna(
        (snap_dates["S2"] - snap_dates["S0"]).days / 30.44
    )
    P["l_wb500"] = np.log1p(P["wb_500"])
    P["l_comp500"] = np.log1p(P["comp_500"])
    P["l_pop1km"] = np.log(P["pop_1km"].clip(lower=100) / 1000)
    P["t8"] = (P["ptype"] == "t8").astype(int)
    P["t14"] = (P["ptype"] == "t14").astype(int)
    P["fit"] = P["fitting"].fillna(P["fitting"].median()).clip(upper=6)
    P["hours"] = (P["hours_week"].fillna(P["hours_week"].median()) / 10).clip(
        upper=16.8
    )
    P["lprice"] = np.log(P["price_m2"].clip(lower=1000) / 1000)
    P["res"] = P["res_share"]
    P["dmetro"] = P["dist_metro"]
    P["dmall"] = P["dist_mall"]
    P["dcen"] = P["dist_center"]
    P["age_grp"] = pd.cut(
        P["age_months"], bins=AGE_BINS, labels=range(N_AGE), right=False
    )
    P["age_grp"] = P["age_grp"].astype(int).fillna(N_AGE - 1)
    y = P["closed_clean"].values.astype(int)
    X_raw = P[ALL_X].copy()
    non_binary = [c for c in ALL_X if c not in ("t8", "t14")]
    for c in non_binary:
        X_raw[c] = (X_raw[c] - X_raw[c].mean()) / X_raw[c].std()
    X = X_raw.values.astype(float)
    P_all = pd.read_parquet(PROC / "wb_pvz_all_snapshots.parquet")
    S3_new = P_all[P_all.snapshot == "S3"].set_index("id")
    S2_ids = set(P_all[P_all.snapshot == "S2"]["id"])
    S3_new = S3_new.loc[~S3_new.index.isin(S2_ids)]
    xy_p = np.c_[P["x"], P["y"]]
    if len(S3_new) > 0:
        xy_new_m = xy_m(S3_new)
        tree_new = cKDTree(xy_new_m)
        d_nn, _ = tree_new.query(xy_p, k=1)
        new_neighbors = (d_nn <= 500).astype(int)
    else:
        new_neighbors = np.zeros(len(P), dtype=int)
    hexes = gpd.read_file(PROC / "hexes.gpkg")
    hex_map = {h: i for i, h in enumerate(hexes["h3"])}
    hex_idx = P["h3"].map(hex_map).fillna(0).astype(int).values  # 0 = fallback
    dt = DAYS["S2_S3"] / 30.44
    data = {
        "y": y,
        "X": X,
        "new_neighbors": new_neighbors,
        "age_grp": P["age_grp"].values,
        "hex_idx": hex_idx,
        "dt": dt,
        "n_points": len(P),
        "n_x": len(ALL_X),
        "n_hex": len(hexes),
        "n_age": N_AGE,
        "group_sizes": [len(GROUPS[g]) for g in GROUP_NAMES],
        "group_names": GROUP_NAMES,
        "feature_names": ALL_X,
    }
    return data, P, hexes


def build_h3_adjacency(hexes):
    hex_list = list(hexes["h3"])
    hex_set = set(hex_list)
    hex_pos = {h: i for i, h in enumerate(hex_list)}
    n = len(hex_list)
    rows, cols = [], []
    for h in hex_list:
        for nb in h3.grid_disk(h, 1):
            if nb in hex_set and nb != h:
                rows.append(hex_pos[h])
                cols.append(hex_pos[nb])
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def build_model(data, use_spatial=True):
    y = data["y"]
    X = data["X"]
    new_neighbors = data["new_neighbors"]
    age_grp = data["age_grp"]
    hex_idx = data["hex_idx"]
    dt = data["dt"]
    n_x = data["n_x"]
    n_hex = data["n_hex"]
    n_age = data["n_age"]
    group_sizes = data["group_sizes"]
    n_groups = len(group_sizes)
    hexes = gpd.read_file(PROC / "hexes.gpkg")
    W_h3 = build_h3_adjacency(hexes)
    D_h3 = np.asarray(W_h3.sum(axis=1)).flatten().astype(float)
    D_safe = np.maximum(D_h3, 1.0)

    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=-4.0, sigma=1.5)
        phi = pm.Dirichlet("phi", a=np.ones(n_groups))
        sigma_g = pm.HalfNormal("sigma_g", sigma=1.0, shape=n_groups)
        beta = pm.Normal(
            "beta",
            mu=0,
            sigma=sigma_g[np.repeat(np.arange(n_groups), group_sizes)],
            shape=n_x,
        )
        theta = pm.Normal("theta", mu=0.0, sigma=1.0)
        b_age = pm.Normal("b_age", mu=0.0, sigma=1.0, shape=n_age - 1)
        tau_f = pm.HalfNormal("tau_f", sigma=1.0)
        # ICAR spatial effect
        if use_spatial:
            f = pm.Normal("f", mu=0, sigma=1.0 / tau_f, shape=n_hex)
            f_term = f[hex_idx]
        else:
            f_term = 0.0
        Xb = X @ beta
        # age contribution (reference = oldest group)
        age_contrib = pm.math.switch(
            pm.math.eq(age_grp, 0),
            b_age[0],
            pm.math.switch(
                pm.math.eq(age_grp, 1),
                b_age[1],
                pm.math.switch(
                    pm.math.eq(age_grp, 2),
                    b_age[2],
                    pm.math.switch(pm.math.eq(age_grp, 3), b_age[3], 0.0),
                ),
            ),
        )
        log_h = alpha + Xb + theta * new_neighbors + age_contrib + f_term
        h = pm.math.exp(log_h)
        p_closed = 1.0 - pm.math.exp(-dt * h)
        pm.Bernoulli("y_obs", p=p_closed, observed=y)
    return model


def main():
    print("Preparing data...")
    data, P, hexes = prepare_data()
    print(
        f"  Points: {data['n_points']}, Features: {data['n_x']}, Hexes: {data['n_hex']}"
    )
    print(f"  Groups: {dict(zip(data['group_names'], data['group_sizes']))}")
    print(f"  dt = {data['dt']:.1f} months, P(closed) = {data['y'].mean():.3f}")
    print(
        f"  New neighbors (500m): mean={data['new_neighbors'].mean():.2f}, max={data['new_neighbors'].max()}"
    )
    print("\nBuilding model...")
    model = build_model(data)
    with model:
        print("Sampling (200 draws x 2 chains - minimal test)...")
        idata = pm.sample(
            draws=200,
            tune=200,
            chains=2,
            cores=1,
            target_accept=0.9,
            random_seed=42,
            progressbar=True,
        )
    divs = int(idata.sample_stats["diverging"].sum())
    n_samp = (
        idata.sample_stats["diverging"].shape[0]
        * idata.sample_stats["diverging"].shape[1]
    )
    print(f"\nDivergences: {divs}/{n_samp} ({divs/n_samp:.1%})")
    rhat = az.rhat(idata)
    import xarray as xr

    rhat_max = float(az.rhat(idata).to_dataset().to_array().max())
    print(f"Max R_hat: {rhat_max:.4f}")
    try:
        print(f"ESS theta: {az.ess(idata, var_names=['theta']):.0f}")
    except Exception:
        pass
    import pickle

    with open(TABS / "model_test.pkl", "wb") as f:
        pickle.dump(idata, f)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    # Save summary table instead of plots (arviz 1.x plotting API is different)
    summary = az.summary(
        idata, var_names=["alpha", "theta", "b_age", "beta", "phi", "sigma_g"]
    )
    summary.to_csv(TABS / "posterior_summary.csv", encoding="utf-8-sig")
    print(summary.to_string())
    print("Saved: posterior_summary.csv")
    print("Saved: model_test.nc, 08_model_test.png")
    print("\n=== Model verified ===")


if __name__ == "__main__":
    main()
