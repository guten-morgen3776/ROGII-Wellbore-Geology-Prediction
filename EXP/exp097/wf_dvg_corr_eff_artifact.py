#!/usr/bin/env python3
"""
exp097 alt_gr_capacity FOLLOW-UP: scrutinize the only GR metric that "survives"
the motion control: corr_eff (= sum_restoring / sum_abs_motion) with
partial(rmse, corr_eff | sum_abs_motion) = -0.49.

ADVERSARIAL QUESTION: is corr_eff genuine GR-corrective capacity, or a mechanical
ratio artifact? corr_eff = sum_restoring/sum_abs_motion. sum_restoring is itself a
GR-pull quantity, but its denominator IS the control variable. We test whether the
"survival" is just the numerator (sum_restoring) leaking dip-error/outcome info, and
whether corr_eff is a CONSEQUENCE of divergence rather than a CAUSE.

Key tests:
  A. Decompose: is corr_eff predictive via numerator (restoring) or denom (motion)?
  B. corr_eff is bounded/saturating once a well diverges: when |E| explodes, GR pull
     becomes negligible relative to the runaway motion, mechanically driving corr_eff->0.
     So low corr_eff may be an EFFECT of large final error, not a cause.
  C. Does corr_eff predict rmse AMONG good wells only (no divergence) where the
     mechanical saturation cannot operate? If the signal vanishes there, it's an artifact.
  D. Causal-ordering proxy: corr_eff vs final_absE and vs sum_abs_motion jointly.
"""
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
DVG = f"{ROOT}/EXP/exp097/dip_vs_gr_well.csv"


def rankit(x):
    return stats.rankdata(x)


def partial_spearman(df, a, b, controls):
    if isinstance(controls, str):
        controls = [controls]
    cols = [a, b] + list(controls)
    sub = df[cols].dropna()
    n = len(sub)
    R = {c: rankit(sub[c].values) for c in cols}
    Z = np.column_stack([R[c] for c in controls] + [np.ones(n)])

    def resid(yv):
        beta, *_ = np.linalg.lstsq(Z, yv, rcond=None)
        return yv - Z @ beta

    ra, rb = resid(R[a]), resid(R[b])
    r, _ = stats.pearsonr(ra, rb)
    dof = n - 2 - len(controls)
    t = r * np.sqrt(dof / (1 - r * r)) if dof > 0 and abs(r) < 1 else np.nan
    p = 2 * stats.t.sf(abs(t), dof) if dof > 0 else np.nan
    return r, p, n


def sp(df, a, b):
    sub = df[[a, b]].dropna()
    r, p = stats.spearmanr(sub[a], sub[b])
    return r, p, len(sub)


df = pd.read_csv(DVG)
df["corr_eff"] = df["sum_restoring"] / df["sum_abs_motion"]
df["dip_mag"] = df["mean_abs_diperr"]

print("=" * 78)
print("A. Is corr_eff's survival from the NUMERATOR (restoring) or just the ratio form?")
print("   partial(rmse, corr_eff | sum_abs_motion, sum_restoring)")
r, p, n = partial_spearman(df, "rmse", "corr_eff", ["sum_abs_motion", "sum_restoring"])
print(f"     -> rho = {r:+.3f}  p={p:.2e}")
print("   partial(rmse, corr_eff | sum_abs_motion, dip_mag)  [control dip-error too]")
r, p, n = partial_spearman(df, "rmse", "corr_eff", ["sum_abs_motion", "dip_mag"])
print(f"     -> rho = {r:+.3f}  p={p:.2e}")

print("\n" + "=" * 78)
print("B. MECHANICAL SATURATION: is corr_eff just a consequence of the final error?")
print("   corr_eff = restoring/motion; once a well runs away, restoring is dwarfed.")
r, p, n = sp(df, "corr_eff", "final_absE")
print(f"   spearman(corr_eff, final_absE) = {r:+.3f}  p={p:.2e}")
r, p, n = sp(df, "corr_eff", "rmse")
print(f"   spearman(corr_eff, rmse)       = {r:+.3f}  p={p:.2e}")
# If corr_eff predicts rmse ONLY through final_absE/divergence, partialling it kills it
r, p, n = partial_spearman(df, "rmse", "corr_eff", "final_absE")
print(f"   partial(rmse, corr_eff | final_absE) = {r:+.3f}  p={p:.2e}")

print("\n" + "=" * 78)
print("C. AMONG 'good' WELLS ONLY (no divergence -> no mechanical saturation):")
good = df[df["mode"] == "good"].copy()
print(f"   N good = {len(good)}")
r, p, n = sp(good, "rmse", "corr_eff")
print(f"   spearman(rmse, corr_eff | good only)   = {r:+.3f}  p={p:.2e}")
r, p, n = sp(good, "rmse", "dip_mag")
print(f"   spearman(rmse, dip_mag  | good only)   = {r:+.3f}  p={p:.2e}")
r, p, n = partial_spearman(good, "rmse", "corr_eff", "sum_abs_motion")
print(f"   partial(rmse, corr_eff | motion, good) = {r:+.3f}  p={p:.2e}")
# good+easy_over (exclude only diverge)
ge = df[df["mode"] != "diverge"].copy()
print(f"\n   N (good+easy_over) = {len(ge)}")
r, p, n = sp(ge, "rmse", "corr_eff")
print(f"   spearman(rmse, corr_eff | non-diverge) = {r:+.3f}  p={p:.2e}")
r, p, n = sp(ge, "rmse", "dip_mag")
print(f"   spearman(rmse, dip_mag  | non-diverge) = {r:+.3f}  p={p:.2e}")

print("\n" + "=" * 78)
print("D. Does dip_mag survive controlling BOTH corr_eff AND final_absE?")
r, p, n = partial_spearman(df, "rmse", "dip_mag", ["corr_eff", "sum_abs_motion"])
print(f"   partial(rmse, dip_mag | corr_eff, motion) = {r:+.3f}  p={p:.2e}")
# symmetric
r, p, n = partial_spearman(df, "rmse", "corr_eff", ["dip_mag", "sum_abs_motion"])
print(f"   partial(rmse, corr_eff | dip_mag, motion) = {r:+.3f}  p={p:.2e}")

print("\n" + "=" * 78)
print("E. Direction sanity: a TRUE corrective-capacity story predicts that on the")
print("   high-motion (hard) steps, gsens should be HIGHER on corrected vs uncorrected.")
print("   Observed group medians of (gsens_corr_hi - gsens_unc_hi):")
print("   (positive = GR felt corrected steps more, the corrective-capacity signature)")
for m in ["good", "easy_over", "diverge"]:
    sub = df[df["mode"] == m]
    gap = (sub["gsens_corr_hi"] - sub["gsens_unc_hi"]).median()
    frac_pos = (sub["gsens_corr_hi"] > sub["gsens_unc_hi"]).mean()
    print(f"   {m:<10} median gap = {gap:+.4f}   frac wells gap>0 = {frac_pos:.2f}")
allgap = df["gsens_corr_hi"] - df["gsens_unc_hi"]
print(f"   ALL        median gap = {allgap.median():+.4f}   frac gap>0 = {(allgap>0).mean():.2f}")
t = stats.wilcoxon(df["gsens_corr_hi"].values, df["gsens_unc_hi"].values)
print(f"   Wilcoxon corr_hi vs unc_hi: stat={t.statistic:.1f} p={t.pvalue:.3f}")
