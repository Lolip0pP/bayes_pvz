"""Generate EDA plots. Usage: python src/04_eda.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, PROC, FIGS, TABS, CRS_M, to_m, SNAP, xy_m
from common import PVZ_TYPES, ORDER, INTERVALS, DAYS
import numpy as np, pandas as pd, geopandas as gpd


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    hexes = gpd.read_file(PROC / "hexes.gpkg")
    points = pd.read_parquet(PROC / "points_S2_S3.parquet")
    mkad = gpd.read_file(PROC / "mkad.gpkg")

    # --- 1. Covariate maps (4 panels) ---
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
    spec = [
        ("pop_dens", "Плотность населения, чел./км²"),
        ("res_share", "Доля жилья в площади зданий"),
        ("price_m2", "Индекс цены жилья, руб./м²"),
        ("N_S2", "ПВЗ WB в гексагоне (S2)"),
    ]
    for ax, (c, t) in zip(axes, spec):
        hexes.plot(
            column=c,
            cmap="Blues",
            scheme="quantiles",
            k=6,
            legend=True,
            ax=ax,
            linewidth=0,
            legend_kwds={"fontsize": 7, "loc": "lower left", "frameon": False},
        )
        mkad.boundary.plot(ax=ax, color="#555", linewidth=0.6)
        ax.set_title(t, fontsize=10)
        ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(FIGS / "01_maps_covariates.png", dpi=150)
    plt.close()
    print("Saved: 01_maps_covariates.png")

    # --- 2. Distributions of key covariates ---
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    dist_cols = [
        "pop_dens",
        "res_share",
        "price_m2",
        "new_share",
        "dist_center",
        "dist_metro",
        "n_malls",
        "n_comp",
    ]
    dist_labels = [
        "Плотность населения",
        "Доля жилья",
        "Цена жилья (индекс)",
        "Доля новых зданий",
        "Расст. до центра, км",
        "Расст. до метро, км",
        "ТЦ в гексагоне",
        "Конкуренты в гексагоне",
    ]
    for ax, c, label in zip(axes.flat, dist_cols, dist_labels):
        vals = hexes[c].dropna()
        ax.hist(vals, bins=30, edgecolor="white", alpha=0.8)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(FIGS / "02_distributions.png", dpi=150)
    plt.close()
    print("Saved: 02_distributions.png")

    # --- 3. Correlation matrix (Spearman) ---
    corr_cols = [
        "N_S2",
        "pop_dens",
        "res_share",
        "fl_business",
        "n_office_poi",
        "price_m2",
        "new_share",
        "dist_center",
        "dist_metro",
        "n_malls",
        "n_comp",
    ]
    corr = hexes[corr_cols].corr(method="spearman").round(2)
    corr.to_csv(TABS / "correlations_spearman.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        center=0,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        xticklabels=corr_cols,
        yticklabels=corr_cols,
        ax=ax,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Корреляции Спирмана (гексагоны)", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGS / "03_correlations.png", dpi=150)
    plt.close()
    print("Saved: 03_correlations.png, correlations_spearman.csv")

    # --- 4. Survival curve (Kaplan-Meier) ---
    from scipy.stats import rankdata

    P = points
    # age in months at S2 (from first_seen)
    snap_dates = {s: pd.Timestamp(SNAP[s][1]) for s in SNAP}
    P = P.copy()
    P["age_months"] = (
        P["first_seen"]
        .map(snap_dates)
        .map(lambda t: (snap_dates["S2"] - t).days / 30.44)
    )
    P["age_months"] = P["age_months"].fillna(
        (snap_dates["S2"] - snap_dates["S0"]).days / 30.44
    )
    # censoring: closed=1 (event), closed=0 (censored at S3)
    event = P["closed_clean"].values
    time = P["age_months"].values
    # simple KM estimator
    order = np.argsort(time)
    t_sorted, e_sorted = time[order], event[order]
    unique_t = np.unique(t_sorted)
    n_at_risk = np.array([np.sum(t_sorted >= t) for t in unique_t])
    events = np.array([np.sum((t_sorted == t) & (e_sorted == 1)) for t in unique_t])
    surv = np.cumprod(1 - events / np.maximum(n_at_risk, 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].step(unique_t, surv, where="post", color="steelblue")
    axes[0].axhline(0.5, ls="--", color="grey", lw=0.8)
    axes[0].set_xlabel("Возраст ПВЗ, мес.")
    axes[0].set_ylabel("Вероятность выживания")
    axes[0].set_title("Каплай-майер: выживание ПВЗ (S2->S3)")
    # median survival
    med_idx = np.argmax(surv < 0.5)
    if surv[med_idx] < 0.5:
        axes[0].axvline(unique_t[med_idx], ls="--", color="red", lw=0.8)
        axes[0].text(
            unique_t[med_idx] + 1,
            0.05,
            f"медиана ≈ {unique_t[med_idx]:.0f} мес.",
            fontsize=9,
        )

    # bar chart by age group
    bins = [0, 3, 6, 12, 24, 200]
    labels = ["<3м", "3-6м", "6-12м", "12-24м", ">24м"]
    P["age_grp"] = pd.cut(P["age_months"], bins=bins, labels=labels, right=False)
    grp = P.groupby("age_grp", observed=True).agg(
        n=("closed", "count"), closed_n=("closed_clean", "sum")
    )
    grp["rate"] = grp["closed_n"] / grp["n"]
    axes[1].bar(
        range(len(grp)), grp["rate"], color="salmon", alpha=0.8, edgecolor="white"
    )
    axes[1].set_xticks(range(len(grp)))
    axes[1].set_xticklabels(grp.index, rotation=30, ha="right")
    axes[1].set_ylabel("Доля закрытых")
    axes[1].set_title("Вероятность закрытия по возрасту (S2->S3)")
    for i, (rate, n) in enumerate(zip(grp["rate"], grp["n"])):
        axes[1].text(i, rate + 0.01, f"n={n}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGS / "04_survival.png", dpi=150)
    plt.close()
    print("Saved: 04_survival.png")
    print(
        f"Median survival: {unique_t[med_idx]:.0f} мес."
        if surv[med_idx] < 0.5
        else "Median > max observation"
    )

    # --- 5. Moran's I + LISA for exitc ---
    from libpysal.weights import Queen
    import esda

    hx = hexes.set_index("h3")
    w = Queen.from_dataframe(hx)
    y = hx["exitc_S2_S3"].values.astype(float)
    mi = esda.moran.Moran(y, w)
    print(f"Moran's I (exitc_S2_S3): {mi.I:.4f}, p-value: {mi.p_sim:.4f}")

    lisa = esda.moran.Moran_Local(y, w, permutations=999)
    fig, ax = plt.subplots(figsize=(8, 8))
    hx.plot(column="exitc_S2_S3", cmap="Reds", ax=ax, linewidth=0)
    ax.set_title(
        f"I Морана = {mi.I:.3f} (p={mi.p_sim:.3f})\nЗакрытия ПВЗ S2->S3", fontsize=11
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(FIGS / "05_moran_lisa.png", dpi=150)
    plt.close()
    print("Saved: 05_moran_lisa.png")

    # --- 6. Power analysis: closures vs new neighbor ---
    # Simplified: for each interval, count closures and new openings from hexes panel
    power_rows = []
    for a, b in INTERVALS:
        key = f"{a}_{b}"
        n_start = hexes[f"N_{a}"].sum()
        n_closed = hexes[f"exitc_{key}"].sum()
        n_opened = hexes[f"entryc_{key}"].sum()
        n_end = hexes[f"N_{b}"].sum()
        power_rows.append(
            {
                "интервал": f"{a}->{b}",
                "дней": DAYS[key],
                "Начало": n_start,
                "Закрытия (чистые)": n_closed,
                "Открытия (чистые)": n_opened,
                "Конец": n_end,
                "Закрытия %/год": round(n_closed / n_start * 365 / DAYS[key] * 100, 1),
                "Открытия %/год": round(n_opened / n_start * 365 / DAYS[key] * 100, 1),
            }
        )
    power = pd.DataFrame(power_rows)
    power.to_csv(TABS / "power_analysis.csv", index=False, encoding="utf-8-sig")
    print("Saved: power_analysis.csv")
    print(power.to_string(index=False))

    print("\n=== EDA complete ===")
    print(f"Figures in {FIGS}")
    print(f"Tables in {TABS}")

    # --- 7. Structure: by format, district, age (1.5) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    # by format
    fmt = (
        P.groupby("ptype")["closed_clean"]
        .agg(["count", "mean"])
        .rename(columns={"count": "n", "mean": "закрылись"})
    )
    axes[0].bar(
        fmt.index, fmt["закрылись"], color="steelblue", alpha=0.8, edgecolor="white"
    )
    axes[0].set_title(
        f"Доля закрытых по формату (S2->S3)\nобщее: {P.closed_clean.mean():.1%}",
        fontsize=10,
    )
    axes[0].set_ylabel("Доля закрытых")
    for i, (v, n) in enumerate(zip(fmt["закрылись"], fmt["n"])):
        axes[0].text(i, v + 0.005, f"n={int(n)}", ha="center", fontsize=8)
    # by district (top 10 by N_S2)
    top_d = hexes.groupby("district")["N_S2"].sum().nlargest(10).index
    d_rate = P.groupby("district")["closed_clean"].mean().reindex(top_d)
    d_n = P.groupby("district")["closed_clean"].count().reindex(top_d)
    axes[1].bar(
        range(len(d_rate)), d_rate.values, color="salmon", alpha=0.8, edgecolor="white"
    )
    axes[1].set_xticks(range(len(d_rate)))
    axes[1].set_xticklabels(d_rate.index, rotation=45, ha="right", fontsize=7)
    axes[1].set_title("Доля закрытых по районам (top 10 по N_S2)", fontsize=10)
    axes[1].set_ylabel("Доля закрытых")
    # by age group (reused from survival)
    axes[2].bar(
        range(len(grp)), grp["rate"], color="steelblue", alpha=0.8, edgecolor="white"
    )
    axes[2].set_xticks(range(len(grp)))
    axes[2].set_xticklabels(grp.index, fontsize=8)
    axes[2].set_title("Доля закрытых по возрасту", fontsize=10)
    axes[2].set_ylabel("Доля закрытых")
    for i, (rate, n) in enumerate(zip(grp["rate"], grp["n"])):
        axes[2].text(i, rate + 0.005, f"n={int(n)}", ha="center", fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGS / "06_structure.png", dpi=150)
    plt.close()
    print("Saved: 06_structure.png")

    # --- 8. Openings/closures maps (1.6) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (a, b) in zip(axes, INTERVALS):
        key = f"{a}_{b}"
        net = hexes[f"entryc_{key}"] - hexes[f"exitc_{key}"]
        hexes.plot(
            column=net,
            cmap="RdBu_r",
            vmin=-net.abs().max(),
            vmax=net.abs().max(),
            ax=ax,
            linewidth=0,
        )
        mkad.boundary.plot(ax=ax, color="#555", linewidth=0.6)
        ax.set_title(
            f"{a}→{b} ({DAYS[key]} дн.)\n+{hexes[f'entryc_{key}'].sum()} открытий, −{hexes[f'exitc_{key}'].sum()} закрытий",
            fontsize=10,
        )
        ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(FIGS / "07_flows_maps.png", dpi=150)
    plt.close()
    print("Saved: 07_flows_maps.png")

    # --- 9. Power for theta (1.11) ---
    # For S2->S3: how many closed points had a NEW WB point appear within 500m in S3?
    from scipy.spatial import cKDTree

    P_all = pd.read_parquet(PROC / "wb_pvz_all_snapshots.parquet")
    S2_pts = P_all[P_all.snapshot == "S2"].set_index("id")
    S3_pts = P_all[P_all.snapshot == "S3"].set_index("id")
    new_in_S3 = S3_pts.loc[~S3_pts.index.isin(S2_pts.index)]
    xy_s2 = xy_m(S2_pts)
    xy_new = xy_m(new_in_S3) if len(new_in_S3) > 0 else np.empty((0, 2))
    if len(xy_new) > 0:
        tree_new = cKDTree(xy_new)
        d_nn, _ = tree_new.query(xy_s2, k=1)
        n_new_neighbors_500 = int((d_nn <= 500).sum())
    else:
        n_new_neighbors_500 = 0
    n_closed_s2 = int(P["closed_clean"].sum())
    theta_table = pd.DataFrame(
        {
            "интервал": [f"{a}->{b}" for a, b in INTERVALS],
            "дней": [DAYS[f"{a}_{b}"] for a, b in INTERVALS],
            "закрытия_чистые": [hexes[f"exitc_{a}_{b}"].sum() for a, b in INTERVALS],
            "открытия_чистые": [hexes[f"entryc_{a}_{b}"].sum() for a, b in INTERVALS],
        }
    )
    theta_table.to_csv(TABS / "theta_power.csv", index=False, encoding="utf-8-sig")
    print("Saved: theta_power.csv")
    print(
        f"S2->S3: новых точек в S3 = {len(new_in_S3)}, из них в 500м от точки S2: {n_new_neighbors_500}"
    )
    print(f"S2->S3: закрытий = {n_closed_s2}")
    print(
        f"Мощность для θ: {n_new_neighbors_500}/{len(S2_pts)} точек имеют нового соседа в 500м"
    )

    # --- 10. Variable reference table (1.12) ---
    var_rows = []
    for c in hexes.columns:
        if c == "geometry":
            continue
        var_rows.append(
            {
                "переменная": c,
                "тип": str(hexes[c].dtype),
                "NaN": int(hexes[c].isna().sum()),
                "min": hexes[c].min() if hexes[c].dtype != object else "—",
                "max": hexes[c].max() if hexes[c].dtype != object else "—",
                "источник": (
                    "02_build_hexes"
                    if c not in [f"N_{s}" for s in ORDER]
                    else "03_build_points"
                ),
            }
        )
    for c in P.columns:
        var_rows.append(
            {
                "переменная": f"[точка] {c}",
                "тип": str(P[c].dtype),
                "NaN": int(P[c].isna().sum()),
                "min": P[c].min() if P[c].dtype != object else "—",
                "max": P[c].max() if P[c].dtype != object else "—",
                "источник": "03_build_points",
            }
        )
    var_tab = pd.DataFrame(var_rows)
    var_tab.to_csv(TABS / "variables_reference.csv", index=False, encoding="utf-8-sig")
    print("Saved: variables_reference.csv")
    print(f"  гексагонов: {len(hexes)} строк x {len(hexes.columns)} колонок")
    print(f"  точек S2: {len(P)} строк x {len(P.columns)} колонок")


if __name__ == "__main__":
    main()
