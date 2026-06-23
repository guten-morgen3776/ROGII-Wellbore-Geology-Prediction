"""
exp116 rescue refine: 勝った変種(R2 partial-a+shrink dip, R5 UK-like IDW level residual)を
(1) 細かくスイープ (2) coef を別foldで選ぶ honest 検証 (3) なぜ効くか分解。
coef を 773 全体で選ぶと軽いリーク(係数チューニング)なので、
 - GroupKFold(grp で 5 fold): 各 fold の係数を「他fold」で選び、当該foldを採点 → out-of-fold honest RMSE
を出して「本当に持続するか」を確認する。
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))

ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
az_rad = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az_rad), np.cos(az_rad)]
B_struct = ref["b_full"].values
PSxy = ref[["ps_x", "ps_y"]].values
grp_all = ref["grp"].values
cases_ref = ref.index.to_numpy()
cidx = {c: i for i, c in enumerate(cases_ref)}

wells = {}
files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
for f in files:
    case = os.path.basename(f).split("__")[0]
    if case not in cidx:
        continue
    df = pd.read_csv(f)
    md, Z, TVT = df["MD"].values, df["Z"].values, df["TVT"].values
    known = df["TVT_input"].notna().values
    ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; true = TVT[ev]; tps = TVT[ps]
    wells[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps,
                       eval_mean_tvt=float(true.mean()))
cases = list(wells.keys())
print(f"n wells = {len(cases)}")

tree = cKDTree(PSxy)
KNN = 12
NB, DD, blocal = {}, {}, {}
for case in cases:
    i = cidx[case]
    d, nb = tree.query(PSxy[i], k=KNN + 1)
    keep = [(jj, dd) for jj, dd in zip(nb, d) if jj != i][:KNN]
    nb = np.array([jj for jj, dd in keep]); dd = np.array([dd for jj, dd in keep])
    NB[case] = nb; DD[case] = dd
    D, *_ = np.linalg.lstsq(U_all[nb], B_struct[nb], rcond=None)
    blocal[case] = float(D @ U_all[i])

# neighbor level residual (uses neighbor's eval_mean - neighbor's tps); IDW
nb_levelres = {}
for case in cases:
    nb = NB[case]; dd = DD[case]
    vals, wts = [], []
    for j, dist in zip(nb, dd):
        cj = cases_ref[j]
        if cj in wells:
            vals.append(wells[cj]["eval_mean_tvt"] - wells[cj]["tps"]); wts.append(1.0 / (dist + 1.0))
    nb_levelres[case] = float(np.sum(np.array(vals) * np.array(wts)) / np.sum(wts)) if vals else 0.0

# precompute per-well squared-sum building blocks for scalar (a,b,off) preds
SS = {}
for case in cases:
    w = wells[case]
    SS[case] = dict(base=w["tps"] - w["true"], dZ=w["dZ"], dN=w["dN"], n=len(w["true"]))

def sse_n_for(case, a, b, off):
    s = SS[case]
    err = s["base"] + a * s["dZ"] + b * s["dN"] + off
    return float(np.sum(err * err)), s["n"]

# predictor families parameterized by theta
def pred_R2(case, theta):  # theta=(a0, lam) ; b=(1-lam)*blocal, off=0
    a0, lam = theta
    return sse_n_for(case, a0, (1 - lam) * blocal[case], 0.0)

def pred_R5(case, theta):  # theta=(kappa,) ; off=kappa*nb_levelres
    (kap,) = theta
    return sse_n_for(case, 0.0, 0.0, kap * nb_levelres[case])

def pred_R2b(case, theta):  # combine: a0 partial + kappa level residual + shrink dip
    a0, lam, kap = theta
    return sse_n_for(case, a0, (1 - lam) * blocal[case], kap * nb_levelres[case])

def pooled_rmse(subset, pred_fn, theta):
    tot = 0.0; n = 0
    for case in subset:
        sse, nn = pred_fn(case, theta)
        tot += sse; n += nn
    return np.sqrt(tot / n)

PERS = pooled_rmse(cases, lambda c, t: sse_n_for(c, 0, 0, 0), None)
print(f"persistence (all) = {PERS:.4f}")

# ---- fine grids ----
print("\n== fine grid R2 (a0, lam) on full 773 ==")
gridR2 = [(a0, lam) for a0 in [0, -0.02, -0.04, -0.05, -0.06, -0.08, -0.1]
          for lam in [0.90, 0.93, 0.95, 0.97, 0.99, 1.0]]
bestR2 = min(gridR2, key=lambda t: pooled_rmse(cases, pred_R2, t))
print(f"  best R2 theta={bestR2}  rmse={pooled_rmse(cases,pred_R2,bestR2):.4f}")
# also pure partial-a (b=0): is the dip term even helping?
print("  pure partial-a (b=0, off=0):")
for a0 in [0, -0.02, -0.04, -0.05, -0.06, -0.08]:
    print(f"    a0={a0:+.2f}  rmse={pooled_rmse(cases, lambda c,t: sse_n_for(c,t[0],0,0), (a0,)):.4f}")

print("\n== fine grid R5 (kappa) on full 773 ==")
gridR5 = [(k,) for k in np.arange(0.0, 1.01, 0.05)]
bestR5 = min(gridR5, key=lambda t: pooled_rmse(cases, pred_R5, t))
print(f"  best R5 kappa={bestR5[0]:.2f}  rmse={pooled_rmse(cases,pred_R5,bestR5):.4f}")

print("\n== combined R2b (a0,lam,kappa) full 773 ==")
gridR2b = [(a0, lam, kap) for a0 in [0, -0.04, -0.05, -0.06]
           for lam in [0.93, 0.95, 0.97, 1.0] for kap in [0, 0.25, 0.4, 0.5, 0.6]]
bestR2b = min(gridR2b, key=lambda t: pooled_rmse(cases, pred_R2b, t))
print(f"  best R2b theta={bestR2b}  rmse={pooled_rmse(cases,pred_R2b,bestR2b):.4f}")

# ---- honest GroupKFold: choose theta on train folds, score on held fold ----
from collections import defaultdict
uniq_grp = np.unique([grp_all[cidx[c]] for c in cases])
rng = np.random.RandomState(0)
perm = rng.permutation(uniq_grp)
K = 5
folds = np.array_split(perm, K)
grp2fold = {}
for fi, gset in enumerate(folds):
    for g in gset:
        grp2fold[g] = fi
case_fold = {c: grp2fold[grp_all[cidx[c]]] for c in cases}

def oof_rmse(pred_fn, grid):
    """choose theta on other folds (by pooled rmse), score current fold; pool all folds."""
    tot = 0.0; n = 0
    for fi in range(K):
        train = [c for c in cases if case_fold[c] != fi]
        test = [c for c in cases if case_fold[c] == fi]
        if not test:
            continue
        theta = min(grid, key=lambda t: pooled_rmse(train, pred_fn, t))
        for c in test:
            sse, nn = pred_fn(c, theta)
            tot += sse; n += nn
    return np.sqrt(tot / n)

print("\n== HONEST GroupKFold OOF (theta selected on other folds) ==")
oof_pers = oof_rmse(lambda c, t: sse_n_for(c, 0, 0, 0), [(0,)])
print(f"  persistence OOF        = {oof_pers:.4f}")
oof_R2 = oof_rmse(pred_R2, gridR2)
print(f"  R2 (partial-a+dip)OOF  = {oof_R2:.4f}  gain={oof_pers-oof_R2:+.4f}")
oof_R5 = oof_rmse(pred_R5, gridR5)
print(f"  R5 (UK level res) OOF  = {oof_R5:.4f}  gain={oof_pers-oof_R5:+.4f}")
oof_R2b = oof_rmse(pred_R2b, gridR2b)
print(f"  R2b (combined)    OOF  = {oof_R2b:.4f}  gain={oof_pers-oof_R2b:+.4f}")
# pure partial-a OOF
oof_pa = oof_rmse(lambda c, t: sse_n_for(c, t[0], 0, 0), [(a0,) for a0 in [0,-0.02,-0.04,-0.05,-0.06,-0.08]])
print(f"  pure partial-a    OOF  = {oof_pa:.4f}  gain={oof_pers-oof_pa:+.4f}")

print("\nDONE")
