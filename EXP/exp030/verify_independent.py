"""
Independent verification of exp030's three quantitative claims.
Recomputes everything from exp030_preds.npz from scratch (no reuse of analyze.py helpers).
"""
import numpy as np

NPZ = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp030/exp030_preds.npz"

d = np.load(NPZ, allow_pickle=True)
preds = d["preds"].astype(np.float64)   # (29, n_pts)
truth = d["truth"].astype(np.float64)
names = list(d["names"])
groups = list(d["groups"])
pvals = d["pvals"]
n_cfg, n_pts = preds.shape
idx = {nm: i for i, nm in enumerate(names)}
assert not np.isnan(preds).any()
assert not np.isnan(truth).any()
print(f"configs={n_cfg} n_pts={n_pts}")

def rmse(p):
    p = np.asarray(p, np.float64)
    return float(np.sqrt(np.mean((p - truth) ** 2)))

# per-config pooled RMSE (independent)
rms = np.array([rmse(preds[i]) for i in range(n_cfg)])

print("\n" + "="*70)
print("CLAIM (1): seed self-ensemble bias-variance identity + std + ensemble vs best")
print("="*70)
sidx = [i for i in range(n_cfg) if groups[i] == "seed"]
S = len(sidx)
print(f"seed configs S={S}: {[names[i] for i in sidx]}")
P = preds[sidx]                      # (S, n_pts)
seed_rmse = rms[sidx]
seed_mse = seed_rmse**2

# LHS: mean_over_seeds(MSE(seed)) - mean_over_points(Var_over_seeds(pred))
mse_per_seed = np.array([np.mean((P[k] - truth)**2) for k in range(S)])  # recompute MSE per seed directly
mean_mse_over_seeds = mse_per_seed.mean()
var_over_seeds = P.var(axis=0)       # population variance (ddof=0) over seeds, per point
mean_var = var_over_seeds.mean()
lhs = mean_mse_over_seeds - mean_var

# RHS: MSE(mean_pred)
mean_pred = P.mean(axis=0)
rhs = np.mean((mean_pred - truth)**2)

residual = abs(lhs - rhs)
print(f"  mean_over_seeds(MSE(seed)) = {mean_mse_over_seeds:.10f}")
print(f"  mean_over_points(Var_over_seeds) = {mean_var:.10f}")
print(f"  LHS = mean_mse - mean_var = {lhs:.10f}")
print(f"  RHS = MSE(mean_pred)      = {rhs:.10f}")
print(f"  residual |LHS-RHS| = {residual:.3e}")
identity_ok = residual < 1e-10
print(f"  -> identity residual ~1e-14 expected: {identity_ok} (residual={residual:.2e})")

# mean per-point std across 8 seeds
std_per_point = np.sqrt(var_over_seeds)
mean_std = std_per_point.mean()
print(f"\n  mean per-point std across {S} seeds = {mean_std:.4f} ft (expect ~0.12)")

# seed self-ensemble pooled RMSE vs best single
rmse_ens = float(np.sqrt(rhs))
rmse_best_single = seed_rmse.min()
print(f"  seed self-ensemble pooled RMSE = {rmse_ens:.4f} (expect ~10.641)")
print(f"  best single seed RMSE          = {rmse_best_single:.4f} (expect ~10.632)")
print(f"  ensemble - best_single = {rmse_ens - rmse_best_single:+.4f} (>=0 means ens does NOT beat best)")
ens_no_beat = rmse_ens >= rmse_best_single
print(f"  ensemble does NOT beat best single: {ens_no_beat}")

claim1_ok = (identity_ok and
             abs(mean_std - 0.12) < 0.02 and
             abs(rmse_ens - 10.641) < 0.01 and
             abs(rmse_best_single - 10.632) < 0.01 and
             ens_no_beat)
print(f"  CLAIM(1) OK = {claim1_ok}")

print("\n" + "="*70)
print("CLAIM (2): K=3,4,5 pooled RMSE match exp029 published (K3=10.864, K4=10.641, K5=10.702)")
print("="*70)
# K=4 production is prod_json; K3 / K5 are their own rows
k4 = rms[idx["prod_json"]]
k3 = rms[idx["K3"]]
k5 = rms[idx["K5"]]
print(f"  K3 (idx {idx['K3']}) pooled RMSE = {k3:.4f}  vs published 10.864 -> d={k3-10.864:+.4f}")
print(f"  K4 (prod_json idx {idx['prod_json']}) pooled RMSE = {k4:.4f}  vs published 10.641 -> d={k4-10.641:+.4f}")
print(f"  K5 (idx {idx['K5']}) pooled RMSE = {k5:.4f}  vs published 10.702 -> d={k5-10.702:+.4f}")
TOL = 0.001  # published values quoted to 3 decimals
claim2_ok = (abs(k3-10.864) < TOL and abs(k4-10.641) < TOL and abs(k5-10.702) < TOL)
print(f"  CLAIM(2) OK (tol {TOL}) = {claim2_ok}")

print("\n" + "="*70)
print("CLAIM (3): for EVERY param group, equal-weight avg of near-optimal triple >= best single (Delta>=0)")
print("="*70)
OPT = {"K": 4, "N_CAP": 200, "BLEND_L": 40000, "DRIFT_CAP": 100, "DAMP_DEN": 20}
NEAR = {
    "K":        [3, 4, 5],
    "N_CAP":    [150, 200, 300],
    "BLEND_L":  [30000, 40000, 60000],
    "DRIFT_CAP":[80, 100, 150],
    "DAMP_DEN": [15, 20, 25],
}

def cfg_at(group, val):
    if val == OPT[group]:
        return idx["prod_json"]
    for i in range(n_cfg):
        if groups[i] == group and abs(pvals[i] - val) < 1e-6:
            return i
    return None

all_nonneg = True
deltas = {}
for group in ["K", "N_CAP", "BLEND_L", "DRIFT_CAP", "DAMP_DEN"]:
    ni = [cfg_at(group, v) for v in NEAR[group]]
    assert all(i is not None for i in ni), f"missing config for {group}: {NEAR[group]} -> {ni}"
    members = [names[i] for i in ni]
    Pn = preds[ni]
    ens_pred = Pn.mean(axis=0)               # equal-weight average
    r_ens = rmse(ens_pred)
    member_rms = [rms[i] for i in ni]
    r_best = min(member_rms)
    delta = r_ens - r_best
    deltas[group] = delta
    all_nonneg = all_nonneg and (delta >= -1e-9)
    print(f"  [{group:9s}] triple {NEAR[group]} ({members})")
    print(f"      member RMSEs = {[f'{m:.4f}' for m in member_rms]}")
    print(f"      ens={r_ens:.4f}  best_single={r_best:.4f}  Delta(ens-best)={delta:+.4f}  {'OK(>=0)' if delta>=-1e-9 else 'VIOLATION(<0)'}")

claim3_ok = all_nonneg
print(f"  CLAIM(3) OK (every group Delta>=0) = {claim3_ok}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"  CLAIM(1) seed identity/std/ensemble = {claim1_ok}")
print(f"  CLAIM(2) K3/K4/K5 consistency       = {claim2_ok}")
print(f"  CLAIM(3) averaging never beats best  = {claim3_ok}")
ALL = claim1_ok and claim2_ok and claim3_ok
print(f"  ALL THREE REPRODUCE = {ALL}")
