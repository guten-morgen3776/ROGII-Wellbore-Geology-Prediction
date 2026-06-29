"""
exp152 approx-formula seeds (2)+(3):
  (3) closed-form GLOBALLY-fitted weighted anchor combining:
        persistence (delta=0), exp116 dip-extrapolation (leak-free), UK (uk_aug)
      tested standalone AND as a blend addition to the headline (proj_aug + u2net_ks).
  (2) curvature/2nd-order extension of the dip formula: add b2*N^2 term.

Dip-extrapolation arm (leak-free), per exp116 identity dTVT = dEGFDL - dz:
   delta(MD) = -c*(dz(MD) - b_lf * N(MD))     [shrink c; b_lf = pre-PS EGFDL slope = dip rate]
   curvature: delta = -c*(dz - b_lf*N - 0.5*b2_lf*N^2)
All coefficients (c, and arm weights) fitted by nested group-CV -> honest, no overfit.
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"

D = H.load()
well = D["well"]; target = D["target"]; group = D["group"]
dz = D["dz"]; N = D["md_since"]   # N = MD since PS = lateral lever arm (1ft sampled)

# ---- leak-free per-well pre-PS dip (EGFDL slope vs N) and curvature (quadratic) ----
cases = pd.unique(well)
dip1 = {}; dip2 = {}
for c in cases:
    h = pd.read_csv(os.path.join(ROOT, f"input/train/{c}__horizontal_well.csv"))
    known = h["TVT_input"].notna().values & h["EGFDL"].notna().values
    eg = h["EGFDL"].values[known]; md = h["MD"].values[known]
    if known.sum() < 40:
        dip1[c] = 0.0; dip2[c] = 0.0; continue
    nn = md - md[-1]   # measure relative to PS point (last known) so extrapolation continues smoothly
    # linear + quadratic fit of EGFDL vs nn (pre-PS)
    A1 = np.column_stack([nn, np.ones_like(nn)])
    c1, *_ = np.linalg.lstsq(A1, eg, rcond=None)
    A2 = np.column_stack([nn**2, nn, np.ones_like(nn)])
    c2, *_ = np.linalg.lstsq(A2, eg, rcond=None)
    dip1[c] = c1[0]               # dEGFDL/dN
    dip2[c] = 2.0 * c2[0]         # d2EGFDL/dN2

b_lf = np.nan_to_num(np.array([dip1[w] for w in well]), nan=0.0)
# clip curvature: per-well b2 can be unstable; cap to plausible range
b2map = {k: (0.0 if not np.isfinite(v) else float(np.clip(v, -1e-4, 1e-4))) for k, v in dip2.items()}
b2_lf = np.array([b2map[w] for w in well])

# ---- build dip-extrapolation delta arms ----
# Note: eval N is measured from PS; dz is cumulative dz since PS. EGFDL extrap = b_lf*N (+0.5 b2 N^2)
dip_lin = -(dz - b_lf * N)                      # c=1 raw (will be shrunk by weight in blend)
dip_quad = -(dz - b_lf * N - 0.5 * b2_lf * N**2)

print("persist sanity:", H.rmse(0*target, target))
print("dip_lin  raw (c=1) RMSE:", H.rmse(dip_lin, target))
print("dip_quad raw (c=1) RMSE:", H.rmse(dip_quad, target))

# global shrink sweep standalone (honest is just a single global scalar -> low overfit risk; confirm via CV)
def shrink_cv(arm):
    folds = H.well_folds(well, group, 5, 0)
    pred = np.zeros_like(target)
    for k in range(5):
        tr = folds != k; te = folds == k
        # 1-param closed form: minimize ||c*arm - target|| over c on train
        a = arm[tr]; t = target[tr]
        c = float(np.dot(a, t) / np.dot(a, a))
        pred[te] = c * arm[te]
    return H.rmse(pred, target), c

for nm, arm in [("dip_lin", dip_lin), ("dip_quad", dip_quad)]:
    rm, c = shrink_cv(arm)
    print(f"  {nm} shrunk(global c, cv) RMSE = {rm:.4f}  (c~{c:.3f})")

# ---- weighted anchor: nested convex/NNLS blend of {persist, dip arm, uk} ----
zuk = np.load(os.path.join(ROOT, "EXP/exp119/uk_aug_aligned.npz"), allow_pickle=True)
uk = zuk["uk_aug"].astype(float)
D["uk"] = uk
D["dip_lin"] = dip_lin
D["dip_quad"] = dip_quad

print("\n=== weighted-anchor (closed-form NNLS, nested CV) ===")
for combo in [["dip_lin", "uk"],
              ["dip_quad", "uk"],
              ["dip_lin", "uk", "hgb_top50"]]:
    rm, w = H.nested_convex_blend(combo, D, simplex=False, nonneg=True)
    print(f"  NNLS {combo}: RMSE={rm:.4f} w={np.round(w,3)}")

# ---- does the cheap dip arm ADD to the headline blend? ----
print("\n=== blend addition to headline (proj_aug + u2net_ks) ===")
rm_head, w_head = H.nested_convex_blend(["proj_aug", "u2net_ks"], D)
print(f"  headline proj_aug+u2net_ks: RMSE={rm_head:.4f} w={np.round(w_head,3)}")
for extra in ["dip_lin", "dip_quad", "uk"]:
    rm, w = H.nested_convex_blend(["proj_aug", "u2net_ks", extra], D)
    print(f"  +{extra:9s}: RMSE={rm:.4f} w={np.round(w,3)}")
# all together
rm, w = H.nested_convex_blend(["proj_aug", "u2net_ks", "uk", "dip_quad"], D)
print(f"  +uk+dip_quad: RMSE={rm:.4f} w={np.round(w,3)}")
