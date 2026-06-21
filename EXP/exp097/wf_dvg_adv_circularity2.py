#!/usr/bin/env python3
"""
exp097 ADVERSARIAL deep-dive on the two real weaknesses found:
  W1. dip_mag is measured on the SAME (worst-of-6) trajectory whose rmse it predicts.
      If a well happens to diverge on that seed, the particle-mean `rate` wanders far
      from true dip AS A RESULT of divergence, inflating dip_err. => possible circularity:
      large rmse -> large dip_err, not the other way round.
  W2. Within the diverge group, dip_mag rho with rmse is weak (+0.14, n.s.). So dip_mag
      mainly separates MODES, not severity within a mode. Is the whole +0.74 a
      between-group (mode) effect that could be a seed-selection artifact?

Attacks:
  A. WITHIN-GROUP spearman(rmse, dip_mag) for each mode (and dip_drift). If dip_mag has
     NO within-group signal anywhere, its global rho is purely the mode ordering.
  B. Decompose dip_mag into an EX-ANTE part (true dip variability, geometry) vs an
     OUTCOME part. Proxy ex-ante geometry = pos_lin_resid (true-trajectory nonlinearity,
     never sees PF). Does pf_rmse track ex-ante geometry, supporting "geometry/dip
     difficulty is the cause" independent of the circular single-seed dip_mag?
  C. Strict circularity test: regress dip_mag on the OUTCOME (final_absE / rmse) and see
     residual dip_mag's correlation with rmse. If residual collapses, dip_mag is mostly
     an echo of the outcome.
  D. The ANCHOR claim is "GR's corrective INCAPACITY is NOT the cause." Even granting
     dip_mag may be partly circular, the GR-capacity (med_gsens) being FLAT and ~0 is the
     load-bearing half of the verdict. Re-test it the hardest way: rank wells by pf_rmse,
     does the worst tercile have lower med_gsens than the best tercile? (one-sided)
"""
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
dvg = pd.read_csv(f"{ROOT}/EXP/exp097/dip_vs_gr_well.csv")
wm = pd.read_csv(f"{ROOT}/EXP/exp096/well_metrics.csv")
df = dvg.merge(wm, on="wid", how="left")
df["dip_mag"] = df["mean_abs_diperr"]
df["dip_drift"] = df["sum_abs_motion"]
df["corr_eff"] = df["sum_restoring"] / df["sum_abs_motion"]


def sp(d, a, b):
    s = d[[a, b]].dropna()
    r, p = stats.spearmanr(s[a], s[b])
    return r, p, len(s)


print("=" * 70)
print("A. WITHIN-GROUP spearman(rmse, X)  [is signal only between modes?]")
for g in ["good", "easy_over", "diverge"]:
    sub = df[df["mode"] == g]
    rd, pd_, n = sp(sub, "rmse", "dip_mag")
    rdr, pdr, _ = sp(sub, "rmse", "dip_drift")
    rg, pg, _ = sp(sub, "rmse", "med_gsens")
    rc, pc, _ = sp(sub, "rmse", "corr_eff")
    print(f"  {g:<10} n={n:>3}  dip_mag={rd:+.3f}(p{pd_:.2f})  dip_drift={rdr:+.3f}(p{pdr:.2f})  "
          f"gsens={rg:+.3f}(p{pg:.2f})  corr_eff={rc:+.3f}(p{pc:.2f})")
print("  NOTE: 'good' rmse range is tiny (all <5), so within-good corr is near-degenerate.")

print("\n" + "=" * 70)
print("B. EX-ANTE GEOMETRY (pos_lin_resid: true-trajectory nonlinearity, NO PF) vs pf_rmse")
r, p, n = sp(df, "pf_rmse", "pos_lin_resid")
print(f"   spearman(pf_rmse, pos_lin_resid) = {r:+.3f} p={p:.2e} n={n}")
# within diverge
sub = df[df["mode"] == "diverge"]
r, p, n = sp(sub, "pf_rmse", "pos_lin_resid")
print(f"   within diverge: pf_rmse vs pos_lin_resid = {r:+.3f} p={p:.2e} n={n}")
r, p, n = sp(sub, "pf_rmse", "med_gsens")
print(f"   within diverge: pf_rmse vs med_gsens     = {r:+.3f} p={p:.2e} n={n}")

print("\n" + "=" * 70)
print("C. CIRCULARITY: residualize dip_mag on the OUTCOME, does it still predict rmse?")
# rank-residualize dip_mag on final_absE, then corr residual with rmse
def rank_resid(y, x):
    ry, rx = stats.rankdata(y), stats.rankdata(x)
    b = np.polyfit(rx, ry, 1)
    return ry - np.polyval(b, rx)
m = df[["rmse", "dip_mag", "final_absE"]].dropna()
res_dip = rank_resid(m["dip_mag"].values, m["final_absE"].values)
res_rmse = rank_resid(m["rmse"].values, m["final_absE"].values)
r, p = stats.pearsonr(res_dip, res_rmse)
print(f"   partial(rmse, dip_mag | final_absE) = {r:+.3f} p={p:.2e}")
print("   (final_absE and rmse are nearly the same outcome, so this is the STRICTEST")
print("    possible circularity control; if dip_mag is pure echo it -> 0.)")
# also control on pf_rmse (independent 32-seed outcome) - is single-seed dip just echo of THAT outcome?
m2 = df[["rmse", "dip_mag", "pf_rmse"]].dropna()
res_dip2 = rank_resid(m2["dip_mag"].values, m2["pf_rmse"].values)
res_rmse2 = rank_resid(m2["rmse"].values, m2["pf_rmse"].values)
r2, p2 = stats.pearsonr(res_dip2, res_rmse2)
print(f"   partial(rmse, dip_mag | pf_rmse)    = {r2:+.3f} p={p2:.2e}")

print("\n" + "=" * 70)
print("D. LOAD-BEARING HALF: does WORSE pf_rmse coincide with LOWER GR capacity?")
df_s = df.dropna(subset=["pf_rmse", "med_gsens"]).copy()
df_s["terc"] = pd.qcut(df_s["pf_rmse"], 3, labels=["best", "mid", "worst"])
print("   med_gsens by pf_rmse tercile:")
print(df_s.groupby("terc", observed=True)["med_gsens"].median().round(4).to_string())
best = df_s[df_s["terc"] == "best"]["med_gsens"]
worst = df_s[df_s["terc"] == "worst"]["med_gsens"]
u = stats.mannwhitneyu(worst, best, alternative="less")  # H1: worst has LOWER capacity
print(f"   Mann-Whitney (worst < best capacity?) U={u.statistic:.0f} p={u.pvalue:.3f}")
print("   -> if p NOT small, the worst wells do NOT have lower GR capacity (verdict half holds)")
print("   dip_mag by pf_rmse tercile (contrast):")
print(df_s.groupby("terc", observed=True)["dip_mag"].median().round(4).to_string())
