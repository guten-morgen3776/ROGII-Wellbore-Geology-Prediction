import numpy as np, sys, time
from itertools import combinations
from scipy.optimize import nnls

t0 = time.time()
def log(*a):
    print(*a); sys.stdout.flush()

d = np.load('EXP/exp030/exp030_preds.npz', allow_pickle=True)
preds = d['preds'].astype(np.float64)   # (29, N)
truth = d['truth'].astype(np.float64)   # (N,)
names = [str(x) for x in d['names']]
N = truth.shape[0]
name2idx = {n: i for i, n in enumerate(names)}
log(f"loaded preds {preds.shape} N={N}  ({time.time()-t0:.1f}s)")

def rmse(vec):
    diff = vec - truth
    return float(np.sqrt(np.dot(diff, diff) / N))

# per-config pooled rmse
log("\n=== per-config pooled RMSE ===")
single = {}
for i, n in enumerate(names):
    single[n] = rmse(preds[i])
    log(f"{n:12s} {single[n]:.4f}")

PROD = 'prod_json'
prod_rmse = single[PROD]
log(f"\nprod_json RMSE = {prod_rmse:.4f}")

OVERFIT = {'dampden25', 'dampden30', 'blend80k', 'blend60k', 'drift150', 'drift200'}
honest_names = [n for n in names if n not in OVERFIT]
honest_idx = [name2idx[n] for n in honest_names]
log(f"\n# honest members ({len(honest_names)}): {honest_names}")
log(f"# overfit/excluded: {sorted(OVERFIT)}")

def eq_avg_rmse(name_list):
    idx = [name2idx[n] for n in name_list]
    return rmse(preds[idx].mean(axis=0))

# ---------------------------------------------------------------
# (1) Equal-weight averages of curated near-optimal subsets
# ---------------------------------------------------------------
log("\n=== (1) Equal-weight averages (curated subsets) ===")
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
    r = eq_avg_rmse(sub)
    flag = '  <-- INCLUDES OVERFIT' if has_overfit else ''
    log(f"{label:24s} RMSE={r:.4f}  delta={prod_rmse-r:+.4f}{flag}")
    if not has_overfit and r < best_honest_eq[1]:
        best_honest_eq = (label, r)
log(f"\nbest honest curated equal-weight: {best_honest_eq[0]}  RMSE={best_honest_eq[1]:.4f}  delta={prod_rmse-best_honest_eq[1]:+.4f}")

# ---------------------------------------------------------------
# (1b) FAST greedy forward selection over honest pool (equal-weight running mean)
#      + bounded brute force over a small near-optimal honest pool
# ---------------------------------------------------------------
log("\n=== (1b) greedy forward equal-weight selection (honest pool) ===")
# Greedy: maintain running SUM of selected preds, add member that most lowers rmse
remaining = list(honest_names)
selected = []
running_sum = np.zeros(N)
best_greedy = (None, 1e9)
while remaining:
    best_add = None; best_r = 1e9
    for n in remaining:
        s = running_sum + preds[name2idx[n]]
        r = rmse(s / (len(selected)+1))
        if r < best_r:
            best_r = r; best_add = n
    selected.append(best_add); remaining.remove(best_add)
    running_sum += preds[name2idx[best_add]]
    if best_r < best_greedy[1]:
        best_greedy = (list(selected), best_r)
    log(f"  +{best_add:10s} -> size {len(selected):2d}  RMSE={best_r:.4f}  delta={prod_rmse-best_r:+.4f}")
log(f"best greedy honest equal-weight: RMSE={best_greedy[1]:.4f}  delta={prod_rmse-best_greedy[1]:+.4f}")
log(f"  members ({len(best_greedy[0])}): {best_greedy[0]}")

# bounded brute force over the strongest honest near-optimal members only
near = sorted(honest_names, key=lambda n: single[n])[:10]  # 10 best singles
log(f"\n=== (1c) brute-force equal-weight over 10 best honest singles: {near} ===")
best_bf = (None, 1e9); count = 0
for k in range(2, len(near)+1):
    for sub in combinations(near, k):
        idx = [name2idx[x] for x in sub]
        r = rmse(preds[idx].mean(axis=0)); count += 1
        if r < best_bf[1]:
            best_bf = (sub, r)
log(f"evaluated {count} subsets; best RMSE={best_bf[1]:.4f}  delta={prod_rmse-best_bf[1]:+.4f}")
log(f"  members: {list(best_bf[0])}  ({time.time()-t0:.1f}s)")

# ---------------------------------------------------------------
# (2) ORACLE non-negative least squares linear blend (LEAKY upper bound)
# ---------------------------------------------------------------
log("\n=== (2) ORACLE NNLS linear blend (LEAKY upper bound) ===")
def nnls_ceiling(name_list, intercept=False):
    idx = [name2idx[n] for n in name_list]
    A = preds[idx].T  # (N, m)
    if intercept:
        A = np.column_stack([A, np.ones(N)])
    w, _ = nnls(A, truth)
    return rmse(A @ w), w

r_all, w_all = nnls_ceiling(names)
nz_all = [(names[i], round(w_all[i],4)) for i in range(len(names)) if w_all[i] > 1e-6]
log(f"(a) ALL 29 configs  oracle NNLS RMSE={r_all:.4f}  delta={prod_rmse-r_all:+.4f}")
log(f"    nonzero weights: {nz_all}")

r_h, w_h = nnls_ceiling(honest_names)
nz_h = [(honest_names[i], round(w_h[i],4)) for i in range(len(honest_names)) if w_h[i] > 1e-6]
log(f"(b) HONEST configs  oracle NNLS RMSE={r_h:.4f}  delta={prod_rmse-r_h:+.4f}")
log(f"    nonzero weights: {nz_h}")

# convex (sum=1) honest: renormalize nnls weights
if w_h.sum() > 0:
    wn = w_h / w_h.sum()
    r_conv = rmse(preds[honest_idx].T @ wn)
    log(f"(b') honest NNLS weights renormalized sum=1 (convex): RMSE={r_conv:.4f}  delta={prod_rmse-r_conv:+.4f}")

# also: honest oracle WITH intercept (even more leaky)
r_hi, w_hi = nnls_ceiling(honest_names, intercept=True)
log(f"(b'') honest NNLS + intercept: RMSE={r_hi:.4f}  delta={prod_rmse-r_hi:+.4f}")

# ---------------------------------------------------------------
log("\n=== VERDICT ===")
best_honest = min(best_honest_eq[1], best_greedy[1], best_bf[1])
log(f"prod_json                       : {prod_rmse:.4f}")
log(f"best HONEST equal-weight        : {best_honest:.4f}  delta={prod_rmse-best_honest:+.4f}")
log(f"oracle NNLS honest (leaky UB)   : {r_h:.4f}  delta={prod_rmse-r_h:+.4f}")
log(f"oracle NNLS honest+intercept    : {r_hi:.4f}  delta={prod_rmse-r_hi:+.4f}")
log(f"oracle NNLS all29  (leaky UB)   : {r_all:.4f}  delta={prod_rmse-r_all:+.4f}")
log(f"threshold for 'meaningful'      : > 0.02 ft improvement")
log(f"\ntotal time {time.time()-t0:.1f}s")
