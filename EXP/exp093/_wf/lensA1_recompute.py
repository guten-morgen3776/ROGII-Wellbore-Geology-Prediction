import numpy as np

b = np.load('EXP/exp093/analysis_bundle.npz', allow_pickle=True)
target = b['target']
d41    = b['d41']
sub93  = b['sub93']
sub75  = b['sub75']
sub59  = b['sub59']
oof93  = b['oof93']
cols93 = b['cols93']
N = target.shape[0]
print(f"N = {N:,}")

def rmse(x):
    return float(np.sqrt(np.mean((x - target)**2)))

# ---- Step 1: pooled RMSE of each sub_1 delta and d41 ----
print("\n=== Step 1: pooled RMSE of deltas ===")
r93 = rmse(sub93); r75 = rmse(sub75); r59 = rmse(sub59); r41 = rmse(d41)
print(f"sub93 = {r93:.4f}  (log 10.1985)  d={r93-10.1985:+.4f}")
print(f"sub75 = {r75:.4f}  (log 10.4059)  d={r75-10.4059:+.4f}")
print(f"sub59 = {r59:.4f}  (log 10.6326)  d={r59-10.6326:+.4f}")
print(f"d41   = {r41:.4f}  (log  8.3492)  d={r41-8.3492:+.4f}")

# flat persistence sanity: target itself? we need flat=15.9099 from log.
# flat persistence delta = 0 (predict zero drift). rmse of zeros:
flat = float(np.sqrt(np.mean(target**2)))
print(f"flat (zeros) = {flat:.4f}  (log 15.9099)  d={flat-15.9099:+.4f}")

# ---- Step 2: blend curve d41/sub93 ----
print("\n=== Step 2: blend curve w*d41 + (1-w)*sub93 ===")
ws = np.round(np.arange(0.0, 1.0001, 0.01), 4)
blend = np.array([rmse(w*d41 + (1-w)*sub93) for w in ws])
imin = int(np.argmin(blend))
print(f"argmin: w*={ws[imin]:.2f}  blend*={blend[imin]:.4f}")
for wq in [0.80, 0.83, 0.85, 0.90]:
    i = int(np.argmin(np.abs(ws - wq)))
    print(f"  w={ws[i]:.2f}  blend={blend[i]:.4f}")

# fine sweep [0.80,0.90] step 0.001 (matches log fine sweep)
wf = np.round(np.arange(0.80, 0.9001, 0.001), 4)
bf = np.array([rmse(w*d41 + (1-w)*sub93) for w in wf])
ifm = int(np.argmin(bf))
print(f"fine sweep best = {bf[ifm]:.4f} @ w={wf[ifm]:.3f}  (log 8.2574 @ 0.83)")

# ---- Step 3: exp075 and exp059 best blends ----
print("\n=== Step 3: exp075 & exp059 best blends ===")
b75 = np.array([rmse(w*d41 + (1-w)*sub75) for w in ws])
i75 = int(np.argmin(b75))
print(f"exp075 best = {b75[i75]:.4f} @ w={ws[i75]:.2f}  (claim ~8.2582 @ 0.85)")
i85 = int(np.argmin(np.abs(ws - 0.85)))
print(f"exp075 @ w=0.85 = {b75[i85]:.4f}")

b59 = np.array([rmse(w*d41 + (1-w)*sub59) for w in ws])
i59 = int(np.argmin(b59))
print(f"exp059 best = {b59[i59]:.4f} @ w={ws[i59]:.2f}  (claim ~8.305 @ 0.90)")
i90 = int(np.argmin(np.abs(ws - 0.90)))
print(f"exp059 @ w=0.90 = {b59[i90]:.4f}")

# ---- Step 4: positive-weight least squares target ~ d41 + sub93 ----
print("\n=== Step 4: 2-var positive LSQ target ~ d41 + sub93 ===")
from scipy.optimize import nnls
A = np.column_stack([d41, sub93])
# unconstrained OLS first
coef_ols, *_ = np.linalg.lstsq(A, target, rcond=None)
pred_ols = A @ coef_ols
print(f"OLS coef = {coef_ols}  rmse={rmse(pred_ols):.4f}")
# nnls (non-negative)
coef_nn, _ = nnls(A, target)
pred_nn = A @ coef_nn
print(f"NNLS coef = {coef_nn}  rmse={rmse(pred_nn):.4f}")
# constrained convex w*d41+(1-w)*sub93 floor was blend*. Compare.
print(f"1-param convex sweep floor (step .001) = {bf[ifm]:.4f} @ w={wf[ifm]:.3f}")
# also the unconstrained 2-var floor must be <= convex floor
print(f"OLS floor <= convex floor? {rmse(pred_ols):.4f} <= {bf[ifm]:.4f} -> {rmse(pred_ols)<=bf[ifm]+1e-9}")
