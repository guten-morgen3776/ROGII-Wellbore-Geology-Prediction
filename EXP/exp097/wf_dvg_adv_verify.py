#!/usr/bin/env python
"""exp097 ADVERSARIAL verification of the ensemble_outcome verdict.

Verdict under test: dip-error MAGNITUDE (sum_abs_motion / mean_abs_diperr) is the
PRIMARY driver of PF failure; GR positional SENSITIVITY (med_gsens) is statistically
NULL; corr_eff (failure-to-cancel) is a secondary real effect.

I independently recompute everything from the two raw CSVs and then try to REFUTE:
 (A) Circularity: is sum_abs_motion mechanically equal to the error it 'predicts'?
 (B) Is med_gsens null only because the metric is mis-scaled / confounded?
     Try alt GR-capacity channels (gsens_corr_hi/gsens_unc_hi, their gap, gs).
 (C) Robustness: pearson, log outcome, drop diverge tail, residualize on
     well-difficulty (persist_rmse / pos_range_eval), interaction motion*gsens.
"""
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
dvg = pd.read_csv(f"{BASE}/EXP/exp097/dip_vs_gr_well.csv")
wm = pd.read_csv(f"{BASE}/EXP/exp096/well_metrics.csv")

dvg["corr_eff"] = dvg["sum_restoring"] / dvg["sum_abs_motion"]
dvg["gsens_gap"] = dvg["gsens_corr_hi"] - dvg["gsens_unc_hi"]

m = dvg.merge(
    wm[["wid", "pf_rmse", "persist_rmse", "pf_minus_pers", "frac_seed_div",
        "pos_range_eval", "eval_md_len", "gs", "gr_match_oracle",
        "gr_nan_frac_ev", "dip_mismatch"]],
    on="wid", how="inner")
print(f"merged rows = {len(m)}")
print()

def sp(a, b, df=m):
    r, p = stats.spearmanr(df[a], df[b])
    return r, p

# ---------------------------------------------------------------
# (A) CIRCULARITY PROBE
# sum_abs_motion = sum |rate-true_dip|*dMD = cumulative dip drift.
# final_absE = |final error|. rmse ~ outcome. If sum_abs_motion ~= final_absE
# then 'dip drift predicts rmse' is near-tautological.
# Test: how strongly does sum_abs_motion track final_absE / rmse mechanically?
# And: does sum_abs_motion still predict the ENSEMBLE pf_rmse (different seeds,
#      so NOT the same error path) -> if yes, less tautological.
print("=== (A) Circularity probe ===")
r, p = sp("sum_abs_motion", "final_absE")
print(f"  spearman(sum_abs_motion, final_absE[same seed]) = {r:+.4f} (p={p:.1e})")
r, p = sp("sum_abs_motion", "rmse")
print(f"  spearman(sum_abs_motion, rmse[same seed])       = {r:+.4f} (p={p:.1e})")
r, p = sp("sum_abs_motion", "pf_rmse")
print(f"  spearman(sum_abs_motion, pf_rmse[32-seed ens])  = {r:+.4f} (p={p:.1e})")
# pure |sum_motion| (net) vs |Σ|motion|| -- if rmse tracks NET motion it's drift;
# if it tracks total |motion| regardless of sign, more about jitter
r, p = sp("sum_motion", "pf_rmse")  # signed net
print(f"  spearman(|net sum_motion|, pf_rmse)             = "
      f"{stats.spearmanr(m['sum_motion'].abs(), m['pf_rmse'])[0]:+.4f}")
# mean_abs_diperr is NOT a running-error accumulation (it's mean |rate-dip|),
# so it is the LEAST circular dip metric. Its corr is the key honest test.
r, p = sp("mean_abs_diperr", "pf_rmse")
print(f"  spearman(mean_abs_diperr, pf_rmse) [least circular] = {r:+.4f} (p={p:.1e})")
print()

# ---------------------------------------------------------------
# (B) IS med_gsens NULL BECAUSE THE METRIC IS BAD? try every GR-capacity channel
print("=== (B) Alternative GR-capacity channels vs pf_rmse ===")
for v in ["med_gsens", "gsens_corr_hi", "gsens_unc_hi", "gsens_gap",
          "gs", "gr_match_oracle", "gr_nan_frac_ev", "corr_eff"]:
    if v in m.columns:
        r, p = sp(v, "pf_rmse")
        print(f"  spearman(pf_rmse, {v:16s}) = {r:+.4f} (p={p:.2e})")
print()

# interaction: does GR sensitivity matter ONLY when dip drift is large?
# split on median sum_abs_motion, test gsens within each half
print("  -- gsens effect within high vs low dip-drift halves --")
med_mot = m["sum_abs_motion"].median()
for lbl, sub in [("low-motion", m[m.sum_abs_motion <= med_mot]),
                 ("high-motion", m[m.sum_abs_motion > med_mot])]:
    r, p = stats.spearmanr(sub["med_gsens"], sub["pf_rmse"])
    print(f"     {lbl:11s} (n={len(sub)}): spearman(med_gsens, pf_rmse) = {r:+.4f} (p={p:.2f})")
print()

# ---------------------------------------------------------------
# (C) ROBUSTNESS
print("=== (C) Robustness checks ===")
# C1 pearson on log pf_rmse
m["log_pf"] = np.log(m["pf_rmse"])
for v in ["mean_abs_diperr", "sum_abs_motion", "med_gsens", "corr_eff"]:
    r, p = stats.pearsonr(m[v], m["log_pf"])
    print(f"  pearson(log pf_rmse, {v:16s}) = {r:+.4f} (p={p:.2e})")
print()

# C2 drop the divergence tail (top 25% pf_rmse) -- is dip-error still dominant
#    when the catastrophic wells are removed?
q75 = m["pf_rmse"].quantile(0.75)
core = m[m["pf_rmse"] < q75]
print(f"  -- core wells (pf_rmse < q75={q75:.2f}), n={len(core)} --")
for v in ["mean_abs_diperr", "sum_abs_motion", "med_gsens", "corr_eff"]:
    r, p = stats.spearmanr(core[v], core["pf_rmse"])
    print(f"     spearman(pf_rmse, {v:16s}) = {r:+.4f} (p={p:.2e})")
print()

# C3 control for raw well difficulty: pf_minus_pers (PF over persistence) and
#    residualize on persist_rmse + pos_range_eval. Does dip-error still lead?
print("  -- outcome = pf_minus_pers (PF excess over persistence) --")
for v in ["mean_abs_diperr", "sum_abs_motion", "med_gsens", "corr_eff"]:
    r, p = stats.spearmanr(m[v], m["pf_minus_pers"])
    print(f"     spearman(pf_minus_pers, {v:16s}) = {r:+.4f} (p={p:.2e})")
print()

# C4 partial: control BOTH med_gsens AND well-difficulty, does motion survive?
def partial_sp_multi(yv, xv, zvs, df=m):
    ry = stats.rankdata(df[yv].values)
    rx = stats.rankdata(df[xv].values)
    Z = np.column_stack([np.ones(len(df))] + [stats.rankdata(df[z].values) for z in zvs])
    by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
    bx, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    ey, ex = ry - Z @ by, rx - Z @ bx
    return stats.pearsonr(ex, ey)

print("  -- partial spearman controlling for difficulty + gsens --")
r, p = partial_sp_multi("pf_rmse", "sum_abs_motion", ["persist_rmse", "pos_range_eval", "med_gsens"])
print(f"     partial(pf_rmse, sum_abs_motion | persist,posrange,gsens) = {r:+.4f} (p={p:.1e})")
r, p = partial_sp_multi("pf_rmse", "med_gsens", ["persist_rmse", "pos_range_eval", "sum_abs_motion"])
print(f"     partial(pf_rmse, med_gsens | persist,posrange,motion)     = {r:+.4f} (p={p:.2f})")
r, p = partial_sp_multi("pf_rmse", "mean_abs_diperr", ["persist_rmse", "pos_range_eval", "med_gsens"])
print(f"     partial(pf_rmse, mean_abs_diperr | persist,posrange,gsens)= {r:+.4f} (p={p:.1e})")
print()

# C5 the prior agent's secondary claim: corr_eff (failure-to-cancel) real but ~4x smaller.
#    But corr_eff = sum_restoring/sum_abs_motion is DERIVED from motion -> shares it.
#    Is corr_eff's effect just re-expressing motion? partial it on motion AND on
#    mean_abs_diperr (the non-circular dip metric).
r, p = partial_sp_multi("pf_rmse", "corr_eff", ["mean_abs_diperr"])
print(f"     partial(pf_rmse, corr_eff | mean_abs_diperr[noncirc]) = {r:+.4f} (p={p:.1e})")
print()

# C6 the inverted-cause check: does HIGH gsens ever co-occur with LOW rmse beyond
#    what dip-error explains? Among good wells, is gsens higher? (group medians)
print("  -- group means of GR channels by mode (does GR capacity separate?) --")
g = m.groupby("mode")[["med_gsens", "gsens_corr_hi", "gsens_unc_hi", "gs",
                       "mean_abs_diperr", "sum_abs_motion", "corr_eff"]].median()
print(g.to_string())
