#!/usr/bin/env python3
"""
exp097 alt_gr_capacity: Adversarially test whether ANY GR-corrective-capacity metric
rivals dip-error magnitude as a failure (rmse) predictor.

For each candidate GR metric X compute:
  - spearman(rmse, X)
  - partial spearman(rmse, X | sum_abs_motion)
And symmetrically test whether dip-error survives controlling EACH GR metric:
  - partial(rmse, dip_error | gr_metric)

If dip-error survives all GR controls AND no GR-capacity metric retains independent
predictive power beyond being a consequence of motion, the verdict holds.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
DVG = f"{ROOT}/EXP/exp097/dip_vs_gr_well.csv"
WM = f"{ROOT}/EXP/exp096/well_metrics.csv"


def rankit(x):
    """Convert to ranks (average ties) for Spearman/partial-Spearman computations."""
    return stats.rankdata(x)


def partial_spearman(df, a, b, controls):
    """Partial Spearman correlation between a and b controlling for `controls`.
    Implemented as Pearson correlation of residuals of rank-transformed variables
    regressed on rank-transformed controls (standard rank-based partial correlation)."""
    if isinstance(controls, str):
        controls = [controls]
    cols = [a, b] + list(controls)
    sub = df[cols].dropna()
    n = len(sub)
    R = {c: rankit(sub[c].values) for c in cols}
    # design matrix for controls (rank-transformed) + intercept
    Z = np.column_stack([R[c] for c in controls] + [np.ones(n)])

    def resid(yv):
        beta, *_ = np.linalg.lstsq(Z, yv, rcond=None)
        return yv - Z @ beta

    ra = resid(R[a])
    rb = resid(R[b])
    r, _ = stats.pearsonr(ra, rb)
    # approximate p-value via t-stat with dof = n - 2 - #controls
    dof = n - 2 - len(controls)
    if dof > 0 and abs(r) < 1.0:
        t = r * np.sqrt(dof / (1 - r * r))
        p = 2 * stats.t.sf(abs(t), dof)
    else:
        p = np.nan
    return r, p, n


def sp(df, a, b):
    sub = df[[a, b]].dropna()
    r, p = stats.spearmanr(sub[a], sub[b])
    return r, p, len(sub)


def main():
    dvg = pd.read_csv(DVG)
    wm = pd.read_csv(WM)[["wid", "pf_rmse", "persist_rmse", "frac_seed_div",
                          "pos_range_eval", "eval_md_len"]]
    df = dvg.merge(wm, on="wid", how="left")

    # Derived candidate metrics
    df["abs_sum_pull"] = df["sum_pull"].abs()
    df["gsens_gap"] = df["gsens_corr_hi"] - df["gsens_unc_hi"]
    # corr_eff = fraction of dip-drift GR cancelled (defined in task spec)
    df["corr_eff"] = df["sum_restoring"] / df["sum_abs_motion"]
    # dip-error candidates
    df["dip_mag"] = df["mean_abs_diperr"]
    df["dip_drift"] = df["sum_abs_motion"]

    # sanity: decomposition residual
    print("=" * 78)
    print("DECOMPOSITION RESIDUAL CHECK (should be ~0)")
    print(f"  median |decomp_resid| = {df['decomp_resid'].abs().median():.4f} ft")
    print(f"  max    |decomp_resid| = {df['decomp_resid'].abs().max():.4f} ft")

    print(f"\n  N wells = {len(df)}   mode counts: {dict(df['mode'].value_counts())}")

    # ----------------------------------------------------------------------
    # 1. Raw Spearman of rmse vs each candidate
    # ----------------------------------------------------------------------
    gr_metrics = ["med_gsens", "corr_eff", "sum_restoring", "sum_pull",
                  "abs_sum_pull", "gsens_gap"]
    dip_metrics = ["dip_mag", "dip_drift"]

    print("\n" + "=" * 78)
    print("1. RAW spearman(rmse, X)")
    print(f"{'metric':<16}{'rho':>9}{'p':>11}{'n':>6}   type")
    for m in dip_metrics:
        r, p, n = sp(df, "rmse", m)
        print(f"{m:<16}{r:>9.3f}{p:>11.2e}{n:>6}   DIP-ERROR")
    for m in gr_metrics:
        r, p, n = sp(df, "rmse", m)
        print(f"{m:<16}{r:>9.3f}{p:>11.2e}{n:>6}   GR-capacity")

    # ----------------------------------------------------------------------
    # 2. partial(rmse, X | sum_abs_motion) for GR metrics
    #    -> does the GR metric retain predictive power beyond motion?
    # ----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("2. partial(rmse, X | sum_abs_motion)  [does GR survive controlling motion?]")
    print(f"{'GR metric':<16}{'rho_raw':>9}{'rho_partial':>13}{'p_partial':>12}{'n':>6}")
    for m in gr_metrics:
        rr, _, _ = sp(df, "rmse", m)
        r, p, n = partial_spearman(df, "rmse", m, "sum_abs_motion")
        print(f"{m:<16}{rr:>9.3f}{r:>13.3f}{p:>12.2e}{n:>6}")

    # ----------------------------------------------------------------------
    # 3. partial(rmse, dip_error | EACH GR metric)
    #    -> does dip-error survive controlling each GR metric?
    # ----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("3. partial(rmse, dip_error | GR metric)  [does dip-error survive GR controls?]")
    for dm in dip_metrics:
        rr, _, _ = sp(df, "rmse", dm)
        print(f"\n  --- dip-error = {dm}  (raw rho={rr:+.3f}) ---")
        print(f"  {'controlling for':<18}{'rho_partial':>13}{'p_partial':>12}{'n':>6}")
        for gm in gr_metrics:
            r, p, n = partial_spearman(df, "rmse", dm, gm)
            print(f"  {gm:<18}{r:>13.3f}{p:>12.2e}{n:>6}")
        # also control for ALL GR metrics jointly
        r, p, n = partial_spearman(df, "rmse", dm, gr_metrics)
        print(f"  {'ALL GR jointly':<18}{r:>13.3f}{p:>12.2e}{n:>6}")

    # ----------------------------------------------------------------------
    # 4. Symmetric head-to-head: partial(rmse, GR | dip_error)
    #    -> if any GR metric vanishes when controlling dip-error, it was a proxy
    # ----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("4. partial(rmse, GR | dip_error)  [does GR survive controlling dip-error?]")
    for dm in dip_metrics:
        print(f"\n  --- controlling dip-error = {dm} ---")
        print(f"  {'GR metric':<16}{'rho_raw':>9}{'rho_partial':>13}{'p_partial':>12}{'n':>6}")
        for gm in gr_metrics:
            rr, _, _ = sp(df, "rmse", gm)
            r, p, n = partial_spearman(df, "rmse", gm, dm)
            print(f"  {gm:<16}{rr:>9.3f}{r:>13.3f}{p:>12.2e}{n:>6}")

    # ----------------------------------------------------------------------
    # 5. Cross-correlation: how much is each GR metric just a function of motion?
    # ----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("5. spearman(GR metric, sum_abs_motion)  [is GR metric a consequence of motion?]")
    print(f"{'GR metric':<16}{'rho_vs_motion':>15}{'p':>12}")
    for m in gr_metrics:
        r, p, n = sp(df, m, "sum_abs_motion")
        print(f"{m:<16}{r:>15.3f}{p:>12.2e}")
    # dip_mag vs motion
    r, p, n = sp(df, "dip_mag", "sum_abs_motion")
    print(f"{'dip_mag':<16}{r:>15.3f}{p:>12.2e}   (dip-error vs motion)")

    # ----------------------------------------------------------------------
    # 6. Robustness: repeat key tests on the CLEANER outcome pf_rmse
    #    (32-seed ensemble) instead of the single-seed `rmse`
    # ----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("6. ROBUSTNESS on pf_rmse (32-seed ensemble outcome)")
    if df["pf_rmse"].notna().sum() > 10:
        print(f"  N with pf_rmse = {df['pf_rmse'].notna().sum()}")
        print(f"  {'metric':<16}{'rho_raw':>9}{'partial|motion':>16}{'type':>14}")
        for m in dip_metrics:
            rr, _, _ = sp(df, "pf_rmse", m)
            rp, _, _ = partial_spearman(df, "pf_rmse", m, "sum_abs_motion")
            print(f"  {m:<16}{rr:>9.3f}{rp:>16.3f}{'DIP':>14}")
        for m in gr_metrics:
            rr, _, _ = sp(df, "pf_rmse", m)
            rp, _, _ = partial_spearman(df, "pf_rmse", m, "sum_abs_motion")
            print(f"  {m:<16}{rr:>9.3f}{rp:>16.3f}{'GR':>14}")
        # dip survives controlling all GR for pf_rmse?
        for dm in dip_metrics:
            r, p, n = partial_spearman(df, "pf_rmse", dm, gr_metrics)
            print(f"  partial(pf_rmse, {dm} | ALL GR) = {r:+.3f}  p={p:.2e}  n={n}")
    else:
        print("  (insufficient pf_rmse coverage)")

    # ----------------------------------------------------------------------
    # 7. Group medians table (good / easy_over / diverge)
    # ----------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("7. GROUP MEDIANS by mode")
    order = ["good", "easy_over", "diverge"]
    show = ["rmse", "dip_mag", "sum_abs_motion", "med_gsens", "corr_eff",
            "sum_restoring", "abs_sum_pull", "gsens_gap"]
    g = df.groupby("mode")[show].median()
    g = g.reindex([m for m in order if m in g.index])
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print(g.round(4).to_string())

    return df, gr_metrics, dip_metrics


if __name__ == "__main__":
    main()
