"""
exp153 — LEVEL-ONLY-COLLAPSE: reframe the whole problem as ONE level offset per well
+ a fixed smooth shape (persistence or exp116 dip).

Eval TVT is nearly constant (geosteered single formation). So decompose:
    pred_delta(MD) = L_well  +  S(MD)
where S(MD) is a FIXED smooth shape (0 = persistence, or exp116 dip shape),
and L_well is ONE number per well (the level offset).

Goals:
 (1) ORACLE FLOOR: if L_well were known perfectly (best per-well constant on top of
     each shape), what honest CV? -> this is the irreducible WITHIN-well component.
 (2) BEST SIMPLE leak-free level estimator among:
       persistence (L=0), neighbor-IDW level, typewell-GR-level-shift, group-mean level.
 (3) "best-simple-level + exp116-shape" honest CV vs exp116 12.15.
 (4) is residual the irreducible level wall? characterize within vs between.

All in DELTA space. persistence sanity = 15.9099.
"""
import numpy as np, pandas as pd, os, sys
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152"))
import harness as H

D = H.load()
well = D["well"]; target = D["target"].astype(np.float64); group = D["group"]
dz = D["dz"].astype(np.float64); md_since = D["md_since"].astype(np.float64)
N = len(target)
print("N points:", N, " persistence sanity:", round(H.rmse(np.zeros(N), target), 4))

# ---- per-well indexing ----
uw, first_idx = np.unique(well, return_index=True)
order = np.argsort(first_idx)
uw = uw[order]; first_idx = first_idx[order]
# build well -> array of row indices (well rows are contiguous & MD-ascending per harness doc)
wcode = pd.factorize(well)[0]
nW = len(uw)
print("wells:", nW)

# ---- exp116 dip shape ----
ea = pd.read_csv(os.path.join(ROOT, "EXP/exp116/estimation_accuracy.csv"))
ea["case"] = ea["case"].astype(str).str.zfill(8)
b_pred = dict(zip(ea["case"], ea["b_pred80"]))   # neighbor-estimated dip (leak-free)
b_own  = dict(zip(ea["case"], ea["b_am1"]))       # own dip (oracle, leak)
C = 0.6  # exp116 shrink constant

# build shape S116 = -C*(dz - b*md_since) per row, using neighbor dip
b_arr = np.array([b_pred.get(w, 0.0) for w in well])
b_own_arr = np.array([b_own.get(w, 0.0) for w in well])
S116 = -C * (dz - b_arr * md_since)
S116_own = -C * (dz - b_own_arr * md_since)
# persistence shape = 0
S0 = np.zeros(N)

def rmse(p): return H.rmse(p, target)

# sanity: exp116 arm as-is
print("\n=== reference shapes (no level) ===")
print(f"persistence (S0)          : {rmse(S0):.4f}")
print(f"exp116 dip (neighbor b)   : {rmse(S116):.4f}")
print(f"exp116 dip (own b, leak)  : {rmse(S116_own):.4f}")

# Also exp116 with c fit per the README's c (let me sweep C quickly on neighbor shape)
print("\n--- sweep C for neighbor-dip shape ---")
for c in [0.0,0.3,0.5,0.6,0.7,0.8,0.9,1.0]:
    Sc = -c*(dz - b_arr*md_since)
    print(f"  C={c:.2f}: {rmse(Sc):.4f}")

# ================= (1) ORACLE FLOOR: best per-well constant on top of a shape =================
# For shape S, oracle level L*_w = mean_w(target - S). Then pred = S + L*_w.
# pooled RMSE of (S + L*_w) = within-well RMSE of residual (target - S) after removing per-well mean.
def oracle_level_floor(S):
    r = target - S
    df = pd.DataFrame({"w": wcode, "r": r})
    mu = df.groupby("w")["r"].transform("mean")
    resid = r - mu.values   # within-well, mean removed
    pred = S + mu.values
    return rmse(pred), float(np.sqrt(np.mean(resid**2)))

print("\n=== (1) ORACLE per-well level floor (within-well component) ===")
for name,S in [("persistence",S0),("exp116 neighbor",S116),("exp116 own-dip",S116_own)]:
    full, within = oracle_level_floor(S)
    print(f"  {name:18s}: oracle(level+shape)={full:.4f}  (within-well resid={within:.4f})")

# between-well component of persistence target: per-well mean of target
df0 = pd.DataFrame({"w": wcode, "t": target})
mu0 = df0.groupby("w")["t"].mean()
print(f"\n  per-well mean(target) std = {mu0.std():.4f}  (between-well level spread)")
print(f"  pooled RMSE of pure per-well-mean prediction (oracle level, persist shape) "
      f"= {oracle_level_floor(S0)[0]:.4f}")
print(f"  -> persistence 15.91^2 = between {mu0.std():.2f}-ish^2 (+weight) + within {oracle_level_floor(S0)[1]:.2f}^2")
