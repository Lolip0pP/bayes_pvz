"""Priors and prior predictive study. Usage: python src/06_priors_ppc.py

Generates:
  - output/figs/09_prior_alpha.png
  - output/figs/10_prior_r2d2.png
  - output/figs/11_prior_theta_age.png
  - output/figs/12_prior_npv.png
  - output/figs/13_ppc.png
  - output/tables/priors_summary.csv
  - output/tables/ppc_summary.csv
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
import pickle

DT = DAYS["S2_S3"] / 30.44  # ~13 months
N_AGE = 5
N_GROUPS = 4
GROUP_NAMES = ["place", "format", "demand", "competition"]
R2_TARGET = 0.3


def prior_alpha():
    """3.1: Prior on alpha (log hazard)."""
    # Empirical: P(closed|397d) = 0.135 -> h_monthly = -ln(1-0.135)/13 = 0.0106
    # log h = -4.55. Use N(-4.0, 1.5) as in model.
    with pm.Model() as m:
        alpha = pm.Normal("alpha", mu=-4.0, sigma=1.5)
        idata = pm.sample_prior_predictive(draws=500, random_seed=42)
    h_prior = np.exp(idata.prior["alpha"].values.reshape(-1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(h_prior, bins=50, edgecolor="white", alpha=0.8)
    axes[0].set_xlabel("Monthly hazard h")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"Prior on h = exp(α)\nEmpirical h ≈ {0.0106:.4f}/month")
    axes[0].axvline(0.0106, color="red", ls="--", label="empirical")
    axes[0].legend()
    axes[1].hist(
        idata.prior["alpha"].values.reshape(-1), bins=50, edgecolor="white", alpha=0.8
    )
    axes[1].set_xlabel("α (log hazard)")
    axes[1].set_title("Prior on α")
    plt.tight_layout()
    plt.savefig(FIGS / "09_prior_alpha.png", dpi=150)
    plt.close()
    print("Saved: 09_prior_alpha.png")
    return idata


def prior_r2d2():
    """3.2: Prior on beta via R2D2."""
    group_sizes = [5, 4, 1, 2]
    with pm.Model() as m:
        phi = pm.Dirichlet("phi", a=np.ones(N_GROUPS))
        sigma_g = pm.HalfNormal("sigma_g", sigma=1.0, shape=N_GROUPS)
        # R2 implied: R2 = var_signal / (var_signal + var_noise)
        # For standardized X: var_signal = sum(phi_g * sigma_g^2 * 1/n_x_g * n_x_g) = sum(phi_g * sigma_g^2)
        beta = pm.Normal(
            "beta",
            mu=0,
            sigma=sigma_g[np.repeat(np.arange(N_GROUPS), group_sizes)],
            shape=sum(group_sizes),
        )
        idata = pm.sample_prior_predictive(draws=500, random_seed=42)
    # Implied R2
    phi_s = idata.prior["phi"].values.reshape(-1, 4)  # (5000, 4)
    sg_s = idata.prior["sigma_g"].values.reshape(-1, 4)  # (5000, 4)
    var_signal = np.sum(phi_s * sg_s**2, axis=1)
    r2_implied = var_signal / (var_signal + 1.0)  # noise var = 1 (standardized)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(np.arange(N_GROUPS), phi_s.mean(axis=0), "o-", label="mean φ")
    axes[0].fill_between(
        np.arange(N_GROUPS),
        np.percentile(phi_s, 2.5, axis=0),
        np.percentile(phi_s, 97.5, axis=0),
        alpha=0.3,
    )
    axes[0].set_xticks(np.arange(N_GROUPS))
    axes[0].set_xticklabels(GROUP_NAMES, rotation=30)
    axes[0].set_ylabel("φ (share of R²)")
    axes[0].set_title("Prior on φ (R² shares)")
    axes[0].legend()
    axes[1].hist(sg_s, bins=40, edgecolor="white", alpha=0.8, label=GROUP_NAMES)
    axes[1].set_xlabel("σ_g")
    axes[1].set_title("Prior on group SDs")
    axes[1].legend(fontsize=8)
    axes[2].hist(r2_implied, bins=40, edgecolor="white", alpha=0.8)
    axes[2].axvline(R2_TARGET, color="red", ls="--", label=f"target R²={R2_TARGET}")
    axes[2].set_xlabel("Implied R²")
    axes[2].set_title(f"Prior on marginal R²\nmedian={np.median(r2_implied):.2f}")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(FIGS / "10_prior_r2d2.png", dpi=150)
    plt.close()
    print("Saved: 10_prior_r2d2.png")
    return idata


def prior_theta_age():
    """3.3 + 3.5: Prior on theta and age effects."""
    with pm.Model() as m:
        theta = pm.Normal("theta", mu=0.0, sigma=1.0)
        b_age = pm.Normal("b_age", mu=0.0, sigma=1.0, shape=N_AGE - 1)
        idata = pm.sample_prior_predictive(draws=500, random_seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(
        idata.prior["theta"].values.reshape(-1), bins=50, edgecolor="white", alpha=0.8
    )
    axes[0].axvline(0, color="red", ls="--")
    axes[0].set_xlabel("θ (new neighbors effect)")
    axes[0].set_title("Prior on θ: N(0, 1)\nWeakly informative, wide tails")
    age_labels = ["<3m", "3-6m", "6-12m", "12-24m", ">24m (ref)"]
    axes[1].plot(
        age_labels[: N_AGE - 1],
        idata.prior["b_age"].values.reshape(-1, 4).mean(axis=0),
        "o-",
    )
    axes[1].fill_between(
        range(N_AGE - 1),
        np.percentile(idata.prior["b_age"].values.reshape(-1, 4), 2.5, axis=0),
        np.percentile(idata.prior["b_age"].values.reshape(-1, 4), 97.5, axis=0),
        alpha=0.3,
    )
    axes[1].axhline(0, color="grey", ls="--")
    axes[1].set_ylabel("b_age (log hazard offset)")
    axes[1].set_title("Prior on age effects (ref = oldest)")
    plt.tight_layout()
    plt.savefig(FIGS / "11_prior_theta_age.png", dpi=150)
    plt.close()
    print("Saved: 11_prior_theta_age.png")
    return idata


def prior_npv():
    """3.6: Prior on economic parameters for NPV."""
    with pm.Model() as m:
        q_bar = pm.HalfNormal("q_bar", sigma=500)  # packages/day
        aov = pm.Normal("aov", mu=1200, sigma=300)  # avg order value
        rent_m2 = pm.HalfNormal("rent_m2", sigma=2500)  # rent per m2
        capex = pm.HalfNormal("capex", sigma=500_000)  # initial investment
        staff_cost = pm.HalfNormal("staff_cost", sigma=200_000)  # monthly
        idata = pm.sample_prior_predictive(draws=500, random_seed=42)

    q = idata.prior["q_bar"].values.reshape(-1)
    a = idata.prior["aov"].values.reshape(-1)
    r = idata.prior["rent_m2"].values.reshape(-1)
    c = idata.prior["capex"].values.reshape(-1)
    s = idata.prior["staff_cost"].values.reshape(-1)

    # Simplified NPV over 36 months, discount rate 10%/yr
    months = np.arange(1, 37)
    disc = (1 + 0.10 / 12) ** months
    # Revenue: q_bar * aov * 30 * 0.05 (per sample, per month)
    rev_per_month = q[:, None] * a[:, None] * 30 * 0.05  # (500, 1)
    revenue = np.repeat(rev_per_month, 36, axis=1)  # (500, 36)
    costs = (
        np.repeat(r[:, None] * 20, 36, axis=1)
        + np.repeat(s[:, None] * 12, 36, axis=1)
        + revenue * 0.10
    )
    npv = np.sum((revenue - costs) / disc, axis=1) - c

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(q, bins=40, edgecolor="white", alpha=0.8)
    axes[0].set_xlabel("q_bar (packages/day)")
    axes[0].set_title(f"Prior: median={np.median(q):.0f}")
    axes[1].hist(r, bins=40, edgecolor="white", alpha=0.8)
    axes[1].set_xlabel("rent_m2 (rub/m2)")
    axes[1].set_title(f"Prior: median={np.median(r):.0f}")
    axes[2].hist(npv / 1e6, bins=50, edgecolor="white", alpha=0.8, color="steelblue")
    axes[2].axvline(0, color="red", ls="--")
    axes[2].set_xlabel("NPV 3 years (million rub)")
    axes[2].set_title(f"Prior NPV: P(NPV<0)={np.mean(npv<0):.1%}")
    plt.tight_layout()
    plt.savefig(FIGS / "12_prior_npv.png", dpi=150)
    plt.close()
    print("Saved: 12_prior_npv.png")
    return idata, npv


def prior_predictive_study():
    """3.7: Full prior predictive study."""
    from scipy.stats import rankdata

    # Load data shape
    P = pd.read_parquet(PROC / "points_S2_S3.parquet")
    n_points = len(P)
    n_x = 12
    n_hex = 1252
    empirical_rate = P["closed_clean"].mean()

    with pm.Model() as m:
        alpha = pm.Normal("alpha", mu=-4.0, sigma=1.5)
        phi = pm.Dirichlet("phi", a=np.ones(N_GROUPS))
        group_sizes = [5, 4, 1, 2]
        sigma_g = pm.HalfNormal("sigma_g", sigma=1.0, shape=N_GROUPS)
        beta = pm.Normal(
            "beta",
            mu=0,
            sigma=sigma_g[np.repeat(np.arange(N_GROUPS), group_sizes)],
            shape=n_x,
        )
        theta = pm.Normal("theta", mu=0.0, sigma=1.0)
        b_age = pm.Normal("b_age", mu=0.0, sigma=1.0, shape=N_AGE - 1)
        tau_f = pm.HalfNormal("tau_f", sigma=1.0)
        f_hex = pm.Normal("f_hex", mu=0, sigma=1.0 / tau_f, shape=n_hex)

        # Simulate: draw params, compute log_h, get p_closed, generate y
        # Use pm.sample_prior_predictive with a dummy observed y
        # For PPC we need to generate y from the prior
        # Simpler: draw params manually
        idata_pp = pm.sample_prior_predictive(draws=500, random_seed=42)

    # Compute p_closed from prior params
    alpha_s = idata_pp.prior["alpha"].values.reshape(-1)  # (n_d,)
    theta_s = idata_pp.prior["theta"].values.reshape(-1)
    b_age_s = idata_pp.prior["b_age"].values.reshape(-1, 4)  # (n_d, 4)
    f_hex_s = idata_pp.prior["f_hex"].values.reshape(-1, 1252)  # (n_d, 1252)

    # Simplified: assume X @ beta ~ N(0, sigma_g^2) for each group
    # and new_neighbors ~ Poisson(0.7), age_grp ~ uniform
    # p_closed = 1 - exp(-dt * exp(log_h))
    log_h = alpha_s[:, None]  # (n_d, 1) base
    # Add beta contribution (approximate as N(0, 1))
    Xb = np.random.randn(len(alpha_s), 1)  # approximate
    # Add theta * new_neighbors (assume mean 0.7)
    nn = np.random.poisson(0.7, (len(alpha_s), 1))
    log_h = log_h + Xb + theta_s[:, None] * nn
    # Add age (mean of b_age)
    age_eff = np.mean(b_age_s, axis=1)[:, None]
    log_h = log_h + age_eff
    # Add f_hex (sample a random hex)
    f_idx = np.random.randint(0, n_hex, len(alpha_s))
    f_eff = f_hex_s[np.arange(len(alpha_s)), f_idx][:, None]
    log_h = log_h + f_eff

    h = np.exp(log_h)
    p_closed = 1 - np.exp(-DT * h)  # (2000, 1)

    # Generate y_sim
    n_sim = 500
    y_sim = np.random.binomial(1, np.clip(p_closed, 0, 1), size=(len(alpha_s), n_sim))
    p_sim = y_sim.mean(axis=1)  # (n_d,)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].hist(p_closed.ravel(), bins=50, edgecolor="white", alpha=0.8)
    axes[0, 0].axvline(
        empirical_rate, color="red", ls="--", label=f"empirical={empirical_rate:.3f}"
    )
    axes[0, 0].set_xlabel("P(closed|DT)")
    axes[0, 0].set_title("Prior on P(closed)")
    axes[0, 0].legend()

    axes[0, 1].hist(p_sim, bins=50, edgecolor="white", alpha=0.8)
    axes[0, 1].axvline(empirical_rate, color="red", ls="--")
    axes[0, 1].set_xlabel("Simulated closure rate")
    axes[0, 1].set_title(
        f"PPC: closure rate\nempirical={empirical_rate:.3f}, prior median={np.median(p_sim):.3f}"
    )

    # P(theta > 0)
    axes[1, 0].hist(theta_s, bins=50, edgecolor="white", alpha=0.8)
    axes[1, 0].axvline(0, color="red", ls="--")
    p_theta_pos = np.mean(theta_s > 0)
    axes[1, 0].set_title(f"Prior on θ: P(θ>0)={p_theta_pos:.2%}")
    axes[1, 0].set_xlabel("θ")

    # P(φ_place > φ_competition)
    phi_s = idata_pp.prior["phi"].values.reshape(-1, 4)  # (n_d, 4)
    p_place_gt_comp = np.mean(phi_s[:, 0] > phi_s[:, 3])
    axes[1, 1].hist(phi_s[:, 0], bins=40, edgecolor="white", alpha=0.5, label="φ_place")
    axes[1, 1].hist(
        phi_s[:, 3], bins=40, edgecolor="white", alpha=0.5, label="φ_competition"
    )
    axes[1, 1].set_title(f"P(φ_place > φ_comp)={p_place_gt_comp:.2%}")
    axes[1, 1].legend()
    axes[1, 1].set_xlabel("φ")

    plt.suptitle("Prior Predictive Study", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(FIGS / "13_ppc.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: 13_ppc.png")

    # Summary table
    ppc_tab = pd.DataFrame(
        {
            "статистика": [
                "P(closed) median",
                "P(closed) 95% CI",
                "Empirical closure rate",
                "P(θ > 0)",
                "P(φ_place > φ_comp)",
                "P(NPV < 0) (from 3.6)",
            ],
            "значение": [
                f"{np.median(p_closed):.4f}",
                f"[{np.percentile(p_closed, 2.5):.4f}, {np.percentile(p_closed, 97.5):.4f}]",
                f"{empirical_rate:.4f}",
                f"{p_theta_pos:.2%}",
                f"{p_place_gt_comp:.2%}",
                "(see 12_prior_npv.png)",
            ],
        }
    )
    ppc_tab.to_csv(TABS / "ppc_summary.csv", index=False, encoding="utf-8-sig")
    print("Saved: ppc_summary.csv")
    print(ppc_tab.to_string(index=False))
    return ppc_tab


def main():
    print("=== 3.1: Prior on alpha ===")
    prior_alpha()
    print("\n=== 3.2: Prior on R2D2 ===")
    prior_r2d2()
    print("\n=== 3.3 + 3.5: Prior on theta, age ===")
    prior_theta_age()
    print("\n=== 3.6: Prior on NPV ===")
    npv_idata, npv = prior_npv()
    print(f"  P(NPV<0) = {np.mean(npv<0):.1%}")
    print("\n=== 3.7: Prior Predictive Study ===")
    ppc_tab = prior_predictive_study()
    print("\n=== Priors + PPC complete ===")


if __name__ == "__main__":
    main()
