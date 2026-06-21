#!/usr/bin/env python
"""exp097 ensemble_outcome:
Re-test the "dip-error primary, gsens ~null" verdict using the 32-seed ENSEMBLE
pf_rmse (cleaner outcome) instead of the single-seed rmse.

Outcome: pf_rmse from EXP/exp096/well_metrics.csv (merged on wid).
Predictors (per-well, from EXP/exp097/dip_vs_gr_well.csv):
  - dip-error magnitude: sum_abs_motion, mean_abs_diperr
  - GR positional sensitivity: med_gsens
  - GR corrective efficacy: corr_eff
"""
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
dvg = pd.read_csv(f"{BASE}/EXP/exp097/dip_vs_gr_well.csv")
wm = pd.read_csv(f"{BASE}/EXP/exp096/well_metrics.csv")

# corr_eff = sum_restoring / sum_abs_motion (fraction of dip-drift GR cancelled)
dvg["corr_eff"] = dvg["sum_restoring"] / dvg["sum_abs_motion"]

# merge ensemble outcome on wid
m = dvg.merge(wm[["wid", "pf_rmse", "persist_rmse", "frac_seed_div",
                  "pos_range_eval", "eval_md_len"]], on="wid", how="inner")
print(f"dvg rows={len(dvg)}, wm rows={len(wm)}, merged rows={len(m)}")
print(f"merge match rate: {len(m)}/{len(dvg)} dvg wells matched")
print()

# ----- spearman correlations: single-seed rmse vs ensemble pf_rmse -----
def sp(a, b):
    r, p = stats.spearmanr(m[a], m[b])
    return r, p

print("=== Spearman correlations ===")
print("Outcome = SINGLE-SEED rmse (for reference):")
for v in ["mean_abs_diperr", "sum_abs_motion", "med_gsens", "corr_eff"]:
    r, p = sp("rmse", v)
    print(f"  spearman(rmse, {v:16s}) = {r:+.4f}  (p={p:.2e})")
print()
print("Outcome = 32-seed ENSEMBLE pf_rmse:")
for v in ["mean_abs_diperr", "sum_abs_motion", "med_gsens", "corr_eff"]:
    r, p = sp("pf_rmse", v)
    print(f"  spearman(pf_rmse, {v:16s}) = {r:+.4f}  (p={p:.2e})")
print()

# ----- standardized regression: pf_rmse ~ z(sum_abs_motion)+z(med_gsens)+z(corr_eff) -----
def zscore(x):
    return (x - x.mean()) / x.std(ddof=0)

reg = m.dropna(subset=["pf_rmse", "sum_abs_motion", "med_gsens", "corr_eff"]).copy()
print(f"regression n={len(reg)} (after dropna)")

preds = ["sum_abs_motion", "med_gsens", "corr_eff"]
X = np.column_stack([zscore(reg[p]).values for p in preds])
X = np.column_stack([np.ones(len(reg)), X])  # intercept
y = zscore(reg["pf_rmse"]).values  # standardized outcome -> betas comparable

beta, *_ = np.linalg.lstsq(X, y, rcond=None)
yhat = X @ beta
ss_res = np.sum((y - yhat) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2_full = 1 - ss_res / ss_tot

print()
print("=== Standardized regression: z(pf_rmse) ~ z(sum_abs_motion)+z(med_gsens)+z(corr_eff) ===")
print(f"  intercept      beta = {beta[0]:+.4f}")
for name, b in zip(preds, beta[1:]):
    print(f"  {name:16s} beta = {b:+.4f}")
print(f"  full model R2 = {r2_full:.4f}")
print()

# ----- unique contribution (partial / delta-R2 by dropping each predictor) -----
print("=== Unique contribution (delta R2 when predictor dropped) ===")
def fit_r2(cols):
    Xc = np.column_stack([zscore(reg[c]).values for c in cols])
    Xc = np.column_stack([np.ones(len(reg)), Xc])
    b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    yh = Xc @ b
    return 1 - np.sum((y - yh) ** 2) / ss_tot

for p in preds:
    rest = [c for c in preds if c != p]
    r2_wo = fit_r2(rest)
    print(f"  drop {p:16s}: R2 {r2_full:.4f} -> {r2_wo:.4f}  (unique deltaR2 = {r2_full - r2_wo:+.4f})")
print()

# dip-error metrics together vs GR metrics together
r2_dip_only = fit_r2(["sum_abs_motion"])
r2_gr_only = fit_r2(["med_gsens", "corr_eff"])
print("=== dip-error vs GR partition ===")
print(f"  R2 dip-error only  (sum_abs_motion)        = {r2_dip_only:.4f}")
print(f"  R2 GR metrics only (med_gsens + corr_eff)  = {r2_gr_only:.4f}")
print(f"  unique dip-error (full - GR_only)          = {r2_full - r2_gr_only:+.4f}")
print(f"  unique GR        (full - dip_only)         = {r2_full - r2_dip_only:+.4f}")
print()

# ----- partial spearman: pf_rmse vs each, controlling for the other family -----
def partial_spearman(x, y, z):
    """spearman(x,y | z) via residualizing rank vars on z-rank."""
    rx = stats.rankdata(m[x].values)
    ry = stats.rankdata(m[y].values)
    rz = stats.rankdata(m[z].values)
    # residualize rx and ry on rz (+intercept)
    Z = np.column_stack([np.ones(len(rz)), rz])
    bx, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
    ex = rx - Z @ bx
    ey = ry - Z @ by
    r, p = stats.pearsonr(ex, ey)
    return r, p

print("=== Partial Spearman (ensemble outcome) ===")
r, p = partial_spearman("pf_rmse", "sum_abs_motion", "corr_eff")
print(f"  partial(pf_rmse, sum_abs_motion | corr_eff) = {r:+.4f} (p={p:.2e})")
r, p = partial_spearman("pf_rmse", "sum_abs_motion", "med_gsens")
print(f"  partial(pf_rmse, sum_abs_motion | med_gsens) = {r:+.4f} (p={p:.2e})")
r, p = partial_spearman("pf_rmse", "med_gsens", "sum_abs_motion")
print(f"  partial(pf_rmse, med_gsens | sum_abs_motion) = {r:+.4f} (p={p:.2e})")
r, p = partial_spearman("pf_rmse", "corr_eff", "sum_abs_motion")
print(f"  partial(pf_rmse, corr_eff | sum_abs_motion)  = {r:+.4f} (p={p:.2e})")
print()

# ----- group medians by mode -----
print("=== Group medians by mode (ensemble outcome) ===")
g = m.groupby("mode").agg(
    n=("wid", "size"),
    pf_rmse_med=("pf_rmse", "median"),
    single_rmse_med=("rmse", "median"),
    mean_abs_diperr_med=("mean_abs_diperr", "median"),
    sum_abs_motion_med=("sum_abs_motion", "median"),
    med_gsens_med=("med_gsens", "median"),
    corr_eff_med=("corr_eff", "median"),
)
print(g.to_string())
print()

# Save merged table for record
out = m[["wid", "mode", "rmse", "pf_rmse", "persist_rmse", "frac_seed_div",
         "mean_abs_diperr", "sum_abs_motion", "med_gsens", "corr_eff",
         "sum_restoring", "final_absE"]].copy()
out.to_csv(f"{BASE}/EXP/exp097/dip_vs_gr_ensemble_merged.csv", index=False)
print(f"saved merged -> EXP/exp097/dip_vs_gr_ensemble_merged.csv ({len(out)} rows)")
