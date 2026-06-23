"""
Reconcile alpha~1.9 (smooth, trend-like at all scales) with low global-linear R^2=0.28.
Hypothesis: eval TVT is a SMOOTH wander whose local slope itself drifts (curvature/regime change),
so it is locally near-linear but globally non-linear. That is NOT a classic random walk (iid steps),
and it is NOT a single straight line. The user's (a,b) GLOBAL linear model fails because b is not constant.

Tests:
 A) local slope variability: split eval into halves, compare 1st-half slope vs 2nd-half slope.
    If slope is constant (true linear), they match (corr~1, ratio~1). If wandering, they differ.
 B) does a 2nd-order (quadratic) or local-linear improve a lot over global linear? (curvature present)
 C) "would a constant local drift extrapolated from PS help?" the user's b idea = use ONE slope.
    measure how predictive the slope just before PS is of the eval slope.
"""
import os, glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))
ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
keep = set(ref.index)

s1s2 = []      # (slope first half, slope second half)
r2_lin = []
r2_quad = []
pre_eval_slope = []  # (pre-PS slope using last segment, eval slope)
files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
for f in files:
    case = os.path.basename(f).split("__")[0]
    if case not in keep:
        continue
    df = pd.read_csv(f, usecols=["MD", "TVT", "TVT_input"])
    md = df["MD"].values.astype(float); TVT = df["TVT"].values.astype(float)
    known = df["TVT_input"].notna().values
    ev = ~known
    if ev.sum() < 100 or known.sum() < 100:
        continue
    t = TVT[ev]; x = md[ev] - md[ev][0]
    n = len(t); h = n // 2
    def slope(xx, yy):
        xx = xx - xx.mean()
        return float(np.sum(xx * (yy - yy.mean())) / np.sum(xx * xx)) if np.sum(xx*xx) > 0 else np.nan
    s1 = slope(x[:h], t[:h]); s2 = slope(x[h:], t[h:])
    s1s2.append((s1, s2))
    # global linear R2
    A1 = np.c_[np.ones_like(x), x]; c1, *_ = np.linalg.lstsq(A1, t, rcond=None)
    res1 = t - A1 @ c1
    A2 = np.c_[np.ones_like(x), x, x**2]; c2, *_ = np.linalg.lstsq(A2, t, rcond=None)
    res2 = t - A2 @ c2
    st = np.sum((t - t.mean())**2)
    if st > 0:
        r2_lin.append(1 - np.sum(res1**2)/st)
        r2_quad.append(1 - np.sum(res2**2)/st)
    # pre-PS slope (last 1000 ft of known TVT) vs eval slope (first part beyond PS)
    tk = TVT[known]; mk = md[known]
    seg = mk >= (mk[-1] - 1000)
    ps_slope = slope(mk[seg], tk[seg])
    ev_slope = slope(x, t)
    pre_eval_slope.append((ps_slope, ev_slope))

s1s2 = np.array(s1s2); pe = np.array(pre_eval_slope)
g = np.isfinite(s1s2).all(1)
corr_halves = np.corrcoef(s1s2[g,0], s1s2[g,1])[0,1]
print(f"n wells = {g.sum()}")
print(f"\nA) local slope wander: corr(1st-half slope, 2nd-half slope) = {corr_halves:.3f}")
print(f"   (=1 if slope constant/linear; low if slope itself wanders)")
median_change = np.median(np.abs(s1s2[g,0] - s1s2[g,1]))
print(f"   median |slope_2nd - slope_1st| = {median_change:.4f} ft/ft  (vs median |slope| {np.median(np.abs(s1s2[g].mean(1))):.4f})")
print(f"   median slope magnitude (half) = {np.median(np.abs(s1s2[g,0])):.4f}")

print(f"\nB) global linear R^2 median = {np.median(r2_lin):.3f}; quadratic R^2 median = {np.median(r2_quad):.3f}")
print(f"   curvature gain (quad-lin) median = {np.median(np.array(r2_quad)-np.array(r2_lin)):.3f}")

gp = np.isfinite(pe).all(1)
corr_pe = np.corrcoef(pe[gp,0], pe[gp,1])[0,1]
print(f"\nC) pre-PS slope predicts eval slope: corr = {corr_pe:.3f}  (low => can't extrapolate b from before PS)")
