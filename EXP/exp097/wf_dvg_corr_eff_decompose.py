#!/usr/bin/env python
"""
Disambiguate corr_eff (frac of dip-drift GR cancelled).
corr_eff = sum_restoring / sum_abs_motion.
Low corr_eff in diverge wells could be:
  (i) GR capacity (gsens) too low  -> GR lever, OR
  (ii) sum_restoring (absolute drift GR removed) is roughly FIXED while
       sum_abs_motion (denominator) blows up -> motion lever (GR simply outrun).
Test: does |sum_restoring| scale with sum_abs_motion, and is corr_eff driven by
the denominator? Also partial(corr_eff, rmse | motion): is GR-cancellation a
driver beyond motion at all?
"""
import numpy as np
import pandas as pd
from scipy import stats

BASE = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
df97 = pd.read_csv(f"{BASE}/EXP/exp097/dip_vs_gr_well.csv")
df96 = pd.read_csv(f"{BASE}/EXP/exp096/well_metrics.csv")
df = df97.merge(df96, on="wid", how="inner")
df["corr_eff"] = df["sum_restoring"] / df["sum_abs_motion"]
df["abs_restoring"] = df["sum_restoring"].abs()

def sp(a, b, d=df):
    m = np.isfinite(d[a]) & np.isfinite(d[b])
    return stats.spearmanr(d.loc[m, a], d.loc[m, b])[0]

def partial_spearman(x, y, z, d=df):
    m = np.isfinite(d[x]) & np.isfinite(d[y]) & np.isfinite(d[z])
    s = d.loc[m, [x, y, z]]
    rx, ry, rz = (stats.rankdata(s[c]) for c in [x, y, z])
    rxy = np.corrcoef(rx, ry)[0, 1]; rxz = np.corrcoef(rx, rz)[0, 1]; ryz = np.corrcoef(ry, rz)[0, 1]
    return (rxy - rxz*ryz) / np.sqrt((1-rxz**2)*(1-ryz**2))

print("Does ABSOLUTE drift removed (sum_restoring) scale with motion or with gsens?")
print(f"  spearman(|sum_restoring|, sum_abs_motion) = {sp('abs_restoring','sum_abs_motion'):+.3f}")
print(f"  spearman(|sum_restoring|, med_gsens)      = {sp('abs_restoring','med_gsens'):+.3f}")
print(f"  spearman(corr_eff,        sum_abs_motion) = {sp('corr_eff','sum_abs_motion'):+.3f}  (corr_eff falls as motion rises)")
print(f"  spearman(corr_eff,        med_gsens)      = {sp('corr_eff','med_gsens'):+.3f}  (corr_eff vs GR capacity)")
print()
print("Is corr_eff a driver of rmse BEYOND motion, or just motion in disguise?")
print(f"  spearman(corr_eff, rmse)            = {sp('corr_eff','rmse'):+.3f}")
print(f"  partial (corr_eff, rmse | motion)   = {partial_spearman('corr_eff','rmse','sum_abs_motion'):+.3f}")
print(f"  partial (motion,   rmse | corr_eff) = {partial_spearman('sum_abs_motion','rmse','corr_eff'):+.3f}")
print()
# absolute drift GR removed: is it actually higher (not lower) in diverge wells? (GR works harder, still loses)
for mode in ["good","easy_over","diverge"]:
    s = df[df["mode"]==mode]
    print(f"  {mode:9s}: |restoring|(median)={s['abs_restoring'].median():6.1f}ft  motion={s['sum_abs_motion'].median():6.1f}ft  corr_eff={s['corr_eff'].median():+.3f}  gsens={s['med_gsens'].median():.3f}")
print()
print("INTERPRETATION:")
print("  If |sum_restoring| correlates with motion (not gsens) and is NOT lower in")
print("  diverge wells, then low corr_eff = denominator blowup = GR is OUTRUN by")
print("  motion, not capacity-limited => motion lever, consistent with gsens~flat.")
