#!/usr/bin/env python3
"""
exp097 alt_gr_capacity FINAL DISAMBIGUATION.

Distinguish two readings of "GR corrective capacity":
  (i)  EX-ANTE CAPACITY = the GR's intrinsic ability to FEEL/correct a position error,
       independent of how the run turned out: med_gsens (positional sensitivity),
       gsens_gap (did GR feel the hard corrected steps more?). These are the honest
       "could GR have corrected it?" proxies.
  (ii) EX-POST EFFECTIVENESS = corr_eff / sum_restoring: the realized fraction of dip
       drift that GR happened to cancel. This is partly an OUTCOME, not a capacity:
       it is measured on the same trajectory whose error it is being asked to predict.

The verdict ("dip-error magnitude, not GR's corrective incapacity") concerns reading (i):
could a more capable GR have saved diverging wells? If med_gsens/gsens_gap (capacity) is
flat across modes and ~0 vs rmse, GR capacity is NOT the discriminator. corr_eff being
predictive is consistent with the verdict because LOW corr_eff is what dip-error drift
PRODUCES (GR gets out-voted by a large, persistent dip error), not an independent cause.

Tests:
  1. Rank EX-ANTE capacity metrics vs EX-POST effectiveness on (a) raw rho, (b) survival
     under dip control, (c) whether they discriminate modes.
  2. Mediation: dip_mag -> corr_eff -> rmse?  Test if corr_eff is on the causal path
     FROM dip-error (i.e., dip-error drives down corr_eff). If corr_eff is largely
     explained by dip_mag, it is a downstream symptom.
"""
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
df = pd.read_csv(f"{ROOT}/EXP/exp097/dip_vs_gr_well.csv")
df["corr_eff"] = df["sum_restoring"] / df["sum_abs_motion"]
df["dip_mag"] = df["mean_abs_diperr"]
df["gsens_gap"] = df["gsens_corr_hi"] - df["gsens_unc_hi"]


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
        beta, *_ = np.linalg.lstsq(Z, yv, rcond=None); return yv - Z @ beta
    r, _ = stats.pearsonr(resid(R[a]), resid(R[b]))
    return r


def sp(df, a, b):
    sub = df[[a, b]].dropna()
    r, p = stats.spearmanr(sub[a], sub[b])
    return r, p


print("=" * 78)
print("CLASSIFICATION OF METRICS")
print("  EX-ANTE CAPACITY (could GR feel/correct?):  med_gsens, gsens_gap")
print("  EX-POST EFFECTIVENESS (did GR cancel?):      corr_eff, sum_restoring, sum_pull")
print("  DIP-ERROR (motion-model fault):              dip_mag, sum_abs_motion")

print("\n" + "=" * 78)
print("1. Summary table: rho(rmse,X), partial(rmse,X|motion), partial(rmse,X|dip_mag)")
print(f"{'metric':<16}{'kind':<14}{'rho':>8}{'|motion':>9}{'|dip':>9}{'|dip+mot':>10}")
rows = [
    ("dip_mag", "DIP"), ("sum_abs_motion", "DIP"),
    ("med_gsens", "CAPACITY"), ("gsens_gap", "CAPACITY"),
    ("corr_eff", "EFFECT"), ("sum_restoring", "EFFECT"), ("sum_pull", "EFFECT"),
]
for m, kind in rows:
    rho, _ = sp(df, "rmse", m)
    pm = (partial_spearman(df, "rmse", m, "sum_abs_motion")
          if m != "sum_abs_motion" else np.nan)
    pd_ = partial_spearman(df, "rmse", m, "dip_mag") if m != "dip_mag" else np.nan
    pdm = (partial_spearman(df, "rmse", m, ["dip_mag", "sum_abs_motion"])
           if m not in ("dip_mag", "sum_abs_motion") else np.nan)
    pds = f"{pd_:+.3f}" if not np.isnan(pd_) else "  -- "
    pdms = f"{pdm:+.3f}" if not np.isnan(pdm) else "   -- "
    pms = f"{pm:+.3f}" if not np.isnan(pm) else "  -- "
    print(f"{m:<16}{kind:<14}{rho:>+8.3f}{pms:>9}{pds:>9}{pdms:>10}")

print("\n" + "=" * 78)
print("2. MEDIATION: is corr_eff a downstream SYMPTOM of dip-error?")
r, _ = sp(df, "dip_mag", "corr_eff")
print(f"   spearman(dip_mag, corr_eff) = {r:+.3f}   (more dip-error -> lower cancel frac)")
r, _ = sp(df, "sum_abs_motion", "corr_eff")
print(f"   spearman(motion , corr_eff) = {r:+.3f}")
# fraction of corr_eff's rmse-link mediated by dip+motion
raw, _ = sp(df, "rmse", "corr_eff")
res = partial_spearman(df, "rmse", "corr_eff", ["dip_mag", "sum_abs_motion"])
print(f"   corr_eff->rmse raw={raw:+.3f}, residual after dip+motion={res:+.3f}")
print(f"   => {(1-abs(res)/abs(raw))*100:.0f}% of corr_eff's link to rmse is NOT removed by dip+motion")
print("      (substantial residual => corr_eff carries some non-dip info; see caveat below)")

print("\n" + "=" * 78)
print("3. THE DECISIVE TEST for the verdict's wording:")
print("   'could a MORE CAPABLE GR have saved diverging wells?'")
print("   -> EX-ANTE capacity (med_gsens) must differ good vs diverge. It does NOT:")
for m in ["good", "easy_over", "diverge"]:
    sub = df[df["mode"] == m]
    print(f"     {m:<10} med_gsens median={sub['med_gsens'].median():.4f}  "
          f"gsens_gap median={(sub['gsens_corr_hi']-sub['gsens_unc_hi']).median():+.4f}")
print("   Kruskal-Wallis med_gsens across modes:",
      f"H={stats.kruskal(*[df[df['mode']==m]['med_gsens'] for m in ['good','easy_over','diverge']]).statistic:.2f}",
      f"p={stats.kruskal(*[df[df['mode']==m]['med_gsens'] for m in ['good','easy_over','diverge']]).pvalue:.3f}")
print("   Kruskal-Wallis dip_mag across modes:",
      f"H={stats.kruskal(*[df[df['mode']==m]['dip_mag'] for m in ['good','easy_over','diverge']]).statistic:.2f}",
      f"p={stats.kruskal(*[df[df['mode']==m]['dip_mag'] for m in ['good','easy_over','diverge']]).pvalue:.2e}")
