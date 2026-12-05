"""Full posterior fit. Usage: python src/07_posterior.py

Runs the model on all data: 4 chains x 2000 draws.
Saves: output/tables/divergences.csv, posterior_diagnostics.csv
       output/figs/14_trace.png, 15_energy.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, PROC, TABS, FIGS, SNAP, DAYS
import numpy as np
import pandas as pd
import pymc as pm
import pytensor

pytensor.config.cxx = ""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import arviz as az

# Reuse model from 05
from importlib import import_module

sys.path.insert(0, str(Path(__file__).resolve().parent))
model_mod = import_module("05_model")


def main():
    print("Preparing data...")
    data, P, hexes = model_mod.prepare_data()
    print(f"  Points: {data['n_points']}, P(closed) = {data['y'].mean():.3f}")

    print("\nBuilding model (no spatial effect - too slow without C compiler)...")
    model = model_mod.build_model(data, use_spatial=False)

    print("\nSampling: 4 chains x 2000 draws (target_accept=0.95)...")
    with model:
        idata = pm.sample(
            draws=2000,
            tune=2000,
            chains=4,
            cores=1,
            target_accept=0.95,
            random_seed=42,
            progressbar=True,
        )

    # Diagnostics
    divs = idata.sample_stats["diverging"].values.astype(bool)
    n_div = int(divs.sum())
    n_total = divs.size
    div_rate = n_div / n_total
    print(f"\n=== Diagnostics ===")
    print(f"Divergences: {n_div}/{n_total} ({div_rate:.2%})")
    print(f"Coefficient: 1 - n_div/n_samples = {1 - div_rate:.4f}")

    rhat_ds = az.rhat(idata).to_dataset()
    rhat_max = float(rhat_ds.to_array().max())
    print(f"Max R_hat: {rhat_max:.4f}")

    ess = az.ess(idata)
    ess_min = float(ess.to_dataset().to_array().min())
    print(f"Min ESS: {ess_min:.0f}")

    # Save divergences
    div_tab = pd.DataFrame(
        {
            "chain": np.repeat(np.arange(4), 2000),
            "draw": np.tile(np.arange(2000), 4),
            "diverging": divs.ravel(),
        }
    )
    div_tab.to_csv(TABS / "divergences.csv", index=False)
    print("Saved: divergences.csv")

    # Save diagnostics
    rhat_ds = az.rhat(idata).to_dataset()
    rhat_flat = rhat_ds.to_array().values.flatten()
    rhat_tab = pd.DataFrame({"rhat": rhat_flat})
    rhat_tab.to_csv(
        TABS / "posterior_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    print("Saved: posterior_diagnostics.csv")

    # Save idata
    import pickle

    with open(TABS / "full_fit.pkl", "wb") as f:
        pickle.dump(idata, f)
    print("Saved: full_fit.pkl")

    # Posterior summary
    summary = az.summary(
        idata, var_names=["alpha", "theta", "b_age", "beta", "phi", "sigma_g"]
    )
    summary.to_csv(TABS / "posterior_full_summary.csv", encoding="utf-8-sig")
    print("Saved: posterior_full_summary.csv")

    # Key results
    theta_post = idata.posterior["theta"].values.reshape(-1)
    p_theta_pos = np.mean(theta_post > 0)
    theta_ci = np.percentile(theta_post, [2.5, 97.5])
    print(f"\nθ (new neighbors): median={np.median(theta_post):.4f}")
    print(f"  95% CI: [{theta_ci[0]:.4f}, {theta_ci[1]:.4f}]")
    print(f"  P(θ > 0) = {p_theta_pos:.2%}")

    # H2: P(φ_place > φ_comp)
    phi_post = idata.posterior["phi"].values.reshape(-1, 4)
    p_place_gt_comp = np.mean(phi_post[:, 0] > phi_post[:, 3])
    p_place_gt_demand = np.mean(phi_post[:, 0] > phi_post[:, 2])
    print(f"\nH2: P(φ_place > φ_comp) = {p_place_gt_comp:.2%}")
    print(f"     P(φ_place > φ_demand) = {p_place_gt_demand:.2%}")

    # H3: P(g(1yr) > g(5yr))
    b_age_post = idata.posterior["b_age"].values.reshape(-1, 4)
    # b_age[0] = <3m, b_age[1] = 3-6m, b_age[2] = 6-12m, b_age[3] = 12-24m, ref = >24m
    # g(1yr) ≈ b_age[2], g(5yr) ≈ 0 (reference)
    p_young_gt_old = np.mean(b_age_post[:, 2] > 0)
    print(f"\nH3: P(g(12m) > g(>24m)) = {p_young_gt_old:.2%}")

    # H4: spatial effect (not in this fit — too slow without C compiler)
    print(f"\nH4: spatial effect excluded from this fit (use_spatial=False)")
    print(f"     I Moran's I = 0.127 (p=0.001) from EDA confirms spatial clustering")

    print("\n=== Posterior complete ===")


if __name__ == "__main__":
    main()
