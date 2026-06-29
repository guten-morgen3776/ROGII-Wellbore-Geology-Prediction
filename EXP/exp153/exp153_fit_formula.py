"""
exp153 — minimal-sufficient global formula fitting.

Fit a GLOBAL (not per-well) small linear formula in delta space via honest
typewell-group 5-fold CV. Candidate leak-free terms:
  T0 = persistence       = 0
  Tz = dz                = Z_eval - Z_PS   (known trajectory)
  Td = bp * md_since     = neighbor-dip * dN   (exp116 dip)
  Tdo= bo * md_since     = own-dip   (oracle, upper bound)
  Th = hgb_top50         (heavy GBDT delta — proxy GR-level signal)
  Tl = hgb_likpf - hgb_top50  (the likpf GR-matching increment, exp143)
  Tu = u2net_ks          (heavy CNN delta)

We fit global coefficients out-of-fold (no per-well freedom) and report pooled CV.
This quantifies: how close a 3-term GLOBAL FORMULA gets to HGB(10.41) / stack(8.15).
"""
import numpy as np, os, sys
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H

z = np.load(os.path.join(ROOT, "EXP/exp153/terms.npz"), allow_pickle=True)
target = z["target"].astype(np.float64); well = z["well"]; group = z["group"]
dz = z["dz"]; md_since = z["md_since"]; bp = z["bp"]; bo = z["bo"]
hgb = z["hgb_top50"]; likpf = z["hgb_likpf"]; u2 = z["u2net_ks"]

Tz = dz
Td = bp * md_since
Tdo = bo * md_since
Tdz_resid = Td - dz          # the residual signal (b*dN - dz)
Tl = likpf - hgb            # likpf increment

folds = H.well_folds(well, group, K=5, seed=0)

def fit_global(terms, names, intercept=False):
    """terms: list of arrays. Global OLS coefs fit out-of-fold, pooled RMSE."""
    cols = [np.asarray(t, float) for t in terms]
    if intercept: cols = [np.ones_like(target)] + cols
    A = np.column_stack(cols)
    pred = np.zeros_like(target)
    coefs = np.zeros(A.shape[1])
    for k in range(5):
        tr = folds != k; te = folds == k
        w, *_ = np.linalg.lstsq(A[tr], target[tr], rcond=None)
        pred[te] = A[te] @ w
        coefs += w
    coefs /= 5
    r = H.rmse(pred, target)
    nm = (["1"] if intercept else []) + list(names)
    print(f"  {' + '.join(nm):45s} CV={r:.4f}  coefs={np.round(coefs,4).tolist()}")
    return r, pred

print("persistence:", round(H.rmse(0*target,target),4), " HGB:", round(H.rmse(hgb,target),4),
      " stack:", round(H.rmse(z['proj_aug'],target),4))
print("\n--- single-term global formulas ---")
fit_global([Tz], ["c*dz"])
fit_global([Td], ["c*(bp*dN)"])
fit_global([Tdz_resid], ["c*(bp*dN - dz)"])
fit_global([hgb], ["c*HGB"])

print("\n--- 2-term ---")
fit_global([Tz, Td], ["dz","bp*dN"])               # = exp116 with free a,b-scale
fit_global([Tdz_resid, md_since], ["(bp*dN-dz)","dN"])
fit_global([Tz, Td], ["dz","bp*dN"], intercept=True)

print("\n--- 3-term (formula + GR-level proxy) ---")
fit_global([Tz, Td, hgb], ["dz","bp*dN","HGB"])
fit_global([Tdz_resid, hgb, Tl], ["(bp*dN-dz)","HGB","likpf_inc"])
fit_global([Tz, Td, Tl], ["dz","bp*dN","likpf_inc"])

print("\n--- oracle dip upper bound ---")
fit_global([Tz, Tdo], ["dz","bo*dN"])
fit_global([Tdo - dz], ["c*(bo*dN-dz)"])

print("\n--- heavy combos (how much does formula approx the stack?) ---")
fit_global([hgb, u2], ["HGB","U2Net"])
fit_global([Tz, Td, hgb, u2], ["dz","bp*dN","HGB","U2Net"])
fit_global([z['proj_aug']], ["c*stack"])
