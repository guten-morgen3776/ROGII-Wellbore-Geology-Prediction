import numpy as np
from itertools import combinations
from scipy.optimize import nnls

d = np.load('EXP/exp030/exp030_preds.npz', allow_pickle=True)
preds = d['preds'].astype(np.float64)   # (29, N)
truth = d['truth'].astype(np.float64)   # (N,)
names = [str(x) for x in d['names']]
N = truth.shape[0]
name2idx = {n: i for i, n in enumerate(names)}

def rmse(vec):
    return float(np.sqrt(np.mean((vec - truth) ** 2)))

# per-config pooled rmse
print("=== per-config pooled RMSE ===")
single = {}
for i, n in enumerate(names):
    r = rmse(preds[i])
    single[n] = r
    print(f"{n:12s} {r:.4f}")

PROD = 'prod_json'
prod_rmse = single[PROD]
print(f"\nprod_json RMSE = {prod_rmse:.4f}")

OVERFIT = {'dampden25', 'dampden30', 'blend80k', 'blend60k', 'drift150', 'drift200'}
honest_names = [n for n in names if n not in OVERFIT]
print(f"\n# honest members ({len(honest_names)}): {honest_names}")
print(f"# overfit/excluded: {sorted(OVERFIT)}")

def eq_avg(name_list):
    idx = [name2idx[n] for n in name_list]
    return preds[idx].mean(axis=0)

# ---------------------------------------------------------------
# (1) Equal-weight averages of curated near-optimal subsets
# ---------------------------------------------------------------
print("\n=== (1) Equal-weight averages (curated subsets) ===")
subsets = {
    'K3+K4(prod)+K5'        : ['K3', 'prod_json', 'K5'],
    'K2..K8 all'            : ['K2','K3','prod_json','K5','K6','K8'],
    'K3+prod+K5+K6'         : ['K3','prod_json','K5','K6'],
    'all 8 seeds'           : ['seed0','seed1','seed2','seed3','seed4','seed5','seed6','seed7'],
    'prod+8seeds'           : ['prod_json','seed0','seed1','seed2','seed3','seed4','seed5','seed6','seed7'],
    'ncap all'              : ['ncap100','ncap150','prod_json','ncap300','ncap400'],
    'drift honest (60,80)'  : ['drift60','drift80','prod_json'],
    'blend honest(20k,30k)' : ['blend20k','blend30k','prod_json'],
    'dampden15+prod'        : ['dampden15','prod_json'],
    'prod+K5'               : ['prod_json','K5'],
    'prod+K3'               : ['prod_json','K3'],
    'prod+K5+seeds'         : ['prod_json','K5','seed0','seed1','seed2','seed3','seed4','seed5','seed6','seed7'],
    'all honest avg'        : honest_names,
    'all 29 avg'            : names,
}
best_honest_eq = (None, 1e9)
for label, sub in subsets.items():
    has_overfit = any(n in OVERFIT for n in sub)
    r = rmse(eq_avg(sub))
    flag = '  <-- INCLUDES OVERFIT' if has_overfit else ''
    print(f"{label:24s} RMSE={r:.4f}  delta={prod_rmse-r:+.4f}{flag}")
    if not has_overfit and r < best_honest_eq[1]:
        best_honest_eq = (label, r)

print(f"\nbest honest equal-weight: {best_honest_eq[0]}  RMSE={best_honest_eq[1]:.4f}  delta={prod_rmse-best_honest_eq[1]:+.4f}")

# ---------------------------------------------------------------
# (1b) Brute-force ALL equal-weight subsets of honest near-optimal pool
#      (restrict to a reasonable near-optimal pool to keep combos tractable)
# ---------------------------------------------------------------
print("\n=== (1b) Brute-force equal-weight over honest near-optimal pool ===")
# near-optimal honest pool: prod + K configs + seeds + ncap + honest drift/blend/damp
pool = [n for n in honest_names]  # all honest
print(f"pool size {len(pool)}: {pool}")
best_bf = (None, 1e9)
# all subsets of size 2..min(8,len) plus full -- limit to keep tractable
maxk = min(8, len(pool))
count = 0
for k in range(2, maxk+1):
    for sub in combinations(pool, k):
        r = rmse(eq_avg(list(sub)))
        count += 1
        if r < best_bf[1]:
            best_bf = (sub, r)
print(f"evaluated {count} subsets (sizes 2..{maxk})")
print(f"best brute-force honest equal-weight: RMSE={best_bf[1]:.4f}  delta={prod_rmse-best_bf[1]:+.4f}")
print(f"  members: {list(best_bf[0])}")

# ---------------------------------------------------------------
# (2) ORACLE non-negative least squares linear blend (LEAKY upper bound)
# ---------------------------------------------------------------
print("\n=== (2) ORACLE NNLS linear blend (LEAKY upper bound) ===")
def nnls_ceiling(name_list, allow_intercept=False):
    idx = [name2idx[n] for n in name_list]
    A = preds[idx].T  # (N, m)
    if allow_intercept:
        A = np.column_stack([A, np.ones(A.shape[0])])
    w, _ = nnls(A, truth)
    pred = A @ w
    return rmse(pred), w

# (a) all 29 configs
r_all, w_all = nnls_ceiling(names)
print(f"(a) ALL 29 configs  oracle NNLS RMSE={r_all:.4f}  delta={prod_rmse-r_all:+.4f}")
nz_all = [(names[i], round(w_all[i],4)) for i in range(len(names)) if w_all[i] > 1e-6]
print(f"    nonzero weights: {nz_all}")

# (b) honest configs only
r_h, w_h = nnls_ceiling(honest_names)
print(f"(b) HONEST configs  oracle NNLS RMSE={r_h:.4f}  delta={prod_rmse-r_h:+.4f}")
nz_h = [(honest_names[i], round(w_h[i],4)) for i in range(len(honest_names)) if w_h[i] > 1e-6]
print(f"    nonzero weights: {nz_h}")

# convex-constrained (weights sum to 1) honest oracle via projecting: normalize NNLS weights
if w_h.sum() > 0:
    wn = w_h / w_h.sum()
    idx = [name2idx[n] for n in honest_names]
    r_conv = rmse((preds[idx].T @ wn))
    print(f"(b') honest NNLS weights renormalized to sum=1 (convex): RMSE={r_conv:.4f}  delta={prod_rmse-r_conv:+.4f}")

# ---------------------------------------------------------------
# Summary verdict
# ---------------------------------------------------------------
print("\n=== VERDICT ===")
best_honest = min(best_honest_eq[1], best_bf[1])
print(f"prod_json                       : {prod_rmse:.4f}")
print(f"best HONEST equal-weight        : {best_honest:.4f}  delta={prod_rmse-best_honest:+.4f}")
print(f"oracle NNLS honest (leaky UB)   : {r_h:.4f}  delta={prod_rmse-r_h:+.4f}")
print(f"oracle NNLS all29  (leaky UB)   : {r_all:.4f}  delta={prod_rmse-r_all:+.4f}")
print(f"threshold for 'meaningful'      : > 0.02 ft improvement")
