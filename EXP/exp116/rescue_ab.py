"""
exp116 rescue: (a,b)ドリフト法を operational に救済できるか全773 honest CV で探索。
eval真値でfitする oracle は禁止。近傍/pre-PS/方位/既知Z/PS点TVTのみ使用可。self除外。
persistence(15.9099)を超える operational 変種が一つでもあるか。

試す:
 R1: b shrinkage λ  pred = persistence + (1-λ)*b_localD_az*dN   (a=0)
 R2: a partial (-0.1..-0.3) + b shrink, a を近傍oracle収縮
 R3: persistence base + 近傍evalドリフト率を係数κで弱く加算
 R4: b robust(外れ値除去)pre-PS / 近傍
 R5: UK-like: 近傍井の PS点での真TVT残差(=型井系/大域トレンドからのオフセット)を IDW 内挿し
     persistence に加える。さらに近傍の eval一定TVTレベルを内挿。
 R6: 近傍井の「eval定数TVT - 自分PS TVT」を IDW で当てる(レベル補正)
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
    dtvt = true - tps
    # eval oracle a=0 best drift (for "near-zero drift" reference, not used in pred)
    b_a0 = float(np.sum(dN * dtvt) / np.sum(dN * dN))
    # eval-zone mean TVT (constant level), and PS TVT
    eval_mean_tvt = float(true.mean())
    # pre-PS robust b with a=-1 : use last 30% of known segment slope of (TVT+Z) vs MD
    kk = np.where(known)[0]
    zk, tk, mk = Z[kk], TVT[kk], md[kk]
    # residual signal r = TVT + Z  (since a=-1 means dTVT=-dZ -> TVT+Z const if pure)
    # robust b via Theil-Sen on (r vs MD) over known
    r_k = tk + zk
    # use tail (lateral) portion of known
    n_k = len(kk)
    tail = slice(max(0, int(n_k * 0.5)), n_k)
    mtail = mk[tail]; rtail = r_k[tail]
    if len(mtail) > 5 and (mtail.max() - mtail.min()) > 50:
        # Theil-Sen median slope
        idx = np.linspace(0, len(mtail) - 1, min(80, len(mtail))).astype(int)
        ms = mtail[idx]; rs = rtail[idx]
        slopes = []
        for ii in range(len(ms)):
            for jj in range(ii + 1, len(ms)):
                if ms[jj] != ms[ii]:
                    slopes.append((rs[jj] - rs[ii]) / (ms[jj] - ms[ii]))
        b_pre_robust = float(np.median(slopes)) if slopes else 0.0
    else:
        b_pre_robust = 0.0

    wells[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps, b_a0=b_a0,
                       eval_mean_tvt=eval_mean_tvt, b_pre_robust=b_pre_robust,
                       ps_md=float(md[ps]))

cases = list(wells.keys())
print(f"n wells scored = {len(cases)}")

tree = cKDTree(PSxy)
KNN = 12

# precompute local structural-dip vector D per ref index from neighbors (azimuth-aware)
def neighbors(i_ref, k=KNN):
    d, nb = tree.query(PSxy[i_ref], k=k + 1)
    keep = [(jj, dd) for jj, dd in zip(nb, d) if jj != i_ref]
    nb = np.array([jj for jj, dd in keep[:k]])
    dd = np.array([dd for jj, dd in keep[:k]])
    return nb, dd

def localD(i_ref, nb):
    D, *_ = np.linalg.lstsq(U_all[nb], B_struct[nb], rcond=None)
    return D

# global D
D_global = np.linalg.lstsq(U_all, B_struct, rcond=None)[0]

acc = {}
def add(name, err):
    s = acc.setdefault(name, [0.0, 0]); s[0] += float(np.sum(err**2)); s[1] += len(err)

# ---- pre-collect per-well neighbor info to avoid recompute in sweeps ----
NB, DD, LD, blocal = {}, {}, {}, {}
for case in cases:
    i = cidx[case]
    nb, dd = neighbors(i)
    NB[case] = nb; DD[case] = dd
    LD[case] = localD(i, nb)
    blocal[case] = float(LD[case] @ U_all[i])

# Build per-well RMSE contributors as function of (a,b scalars) cheaply:
# err = (tps + a*dZ + b*dN) - true ; sum of squares.
# For sweeps over scalar a,b we can precompute per-well sums.
SS = {}
for case in cases:
    w = wells[case]
    dZ, dN, true, tps = w["dZ"], w["dN"], w["true"], w["tps"]
    base = tps - true          # persistence error
    SS[case] = dict(base=base, dZ=dZ, dN=dN, n=len(true))

def score_ab_func(a_of, b_of):
    """a_of(case)->a, b_of(case)->b. returns pooled RMSE."""
    tot = 0.0; n = 0
    for case in cases:
        s = SS[case]
        a = a_of(case); b = b_of(case)
        err = s["base"] + a * s["dZ"] + b * s["dN"]
        tot += float(np.sum(err * err)); n += s["n"]
    return np.sqrt(tot / n)

PERS = score_ab_func(lambda c: 0.0, lambda c: 0.0)
print(f"[check] persistence = {PERS:.4f} (expect 15.9099)")

results = []
def rec(name, rmse):
    results.append((name, rmse))
    mark = "  <<BEATS" if rmse < PERS - 1e-6 else ""
    print(f"{name:42s} {rmse:9.4f}{mark}")

rec("persistence", PERS)

# ---------- R1: b shrinkage on a=0 (persistence + (1-λ) local dip drift) ----------
print("\n-- R1: a=0, b = (1-λ)*localD_az --")
best = (None, 1e9)
for lam in [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0]:
    rmse = score_ab_func(lambda c: 0.0, (lambda L: (lambda c: (1 - L) * blocal[c]))(lam))
    rec(f"R1_a0_localD_shrink_lam{lam}", rmse)
    if rmse < best[1]: best = (f"R1 lam{lam}", rmse)

# ---------- R2: a partial + b shrink ----------
print("\n-- R2: a=a0 (partial), b=(1-λ)*localD --")
for a0 in [0.0, -0.05, -0.1, -0.2, -0.3, -0.5]:
    for lam in [1.0, 0.99, 0.95]:
        rmse = score_ab_func((lambda A: (lambda c: A))(a0),
                             (lambda L: (lambda c: (1 - L) * blocal[c]))(lam))
        rec(f"R2_a{a0}_lam{lam}", rmse)

# ---------- R3: persistence + κ * neighbor eval drift rate (leak-free: neighbors' oracle b_a0) ----------
print("\n-- R3: a=0, b = κ * mean(neighbor b_a0) --")
nb_drift = {}
for case in cases:
    nb = NB[case]
    vals = [wells[cases_ref[j]]["b_a0"] for j in nb if cases_ref[j] in wells]
    nb_drift[case] = float(np.mean(vals)) if vals else 0.0
for kap in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
    rmse = score_ab_func(lambda c: 0.0, (lambda K: (lambda c: K * nb_drift[c]))(kap))
    rec(f"R3_a0_nbDrift_kappa{kap}", rmse)

# ---------- R4: a=-1 with robust pre-PS b, shrunk ----------
print("\n-- R4: a=-1, b=(1-λ)*b_pre_robust (Theil-Sen tail) --")
for lam in [1.0, 0.99, 0.95, 0.9, 0.5, 0.0]:
    rmse = score_ab_func(lambda c: -1.0, (lambda L: (lambda c: (1 - L) * wells[c]["b_pre_robust"]))(lam))
    rec(f"R4_am1_preRobust_lam{lam}", rmse)
# a partial with robust b
for a0 in [-0.1, -0.2, -0.3]:
    rmse = score_ab_func((lambda A: (lambda c: A))(a0), lambda c: 0.0)
    rec(f"R4_a{a0}_b0", rmse)

# ---------- R5: UK-like IDW of PS-anchored level residual ----------
# Define per-well "level" = eval_mean_tvt (constant TVT in eval zone).
# Operational target: predict eval level. base predictor = tps (persistence).
# residual_true = eval_mean_tvt - tps  (unknown for target). For neighbors it's known.
# IDW interpolate neighbor residuals -> add to tps.
print("\n-- R5: persistence + κ * IDW(neighbor (eval_mean - their tps)) --")
nb_levelres = {}
for case in cases:
    nb = NB[case]; dd = DD[case]
    vals, wts = [], []
    for j, dist in zip(nb, dd):
        cj = cases_ref[j]
        if cj in wells:
            vals.append(wells[cj]["eval_mean_tvt"] - wells[cj]["tps"])
            wts.append(1.0 / (dist + 1.0))
    if vals:
        vals = np.array(vals); wts = np.array(wts)
        nb_levelres[case] = float(np.sum(vals * wts) / np.sum(wts))
    else:
        nb_levelres[case] = 0.0
# This is a constant offset added to persistence (applied to all eval rows equally)
for kap in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
    tot = 0.0; n = 0
    for case in cases:
        s = SS[case]
        off = kap * nb_levelres[case]
        err = s["base"] + off  # base = tps-true ; pred=tps+off
        tot += float(np.sum(err * err)); n += s["n"]
    rmse = np.sqrt(tot / n)
    rec(f"R5_persistence+nbLevelRes_kappa{kap}", rmse)

# ---------- R6: predict eval level directly via IDW of neighbor eval levels (absolute, not residual) ----------
# pred_level = IDW(neighbor eval_mean_tvt). But TVT absolute differs by formation; better as residual above.
# Try: pred = (1-w)*tps + w*IDW(neighbor eval_mean_tvt)
print("\n-- R6: (1-w)*tps + w*IDW(neighbor eval_mean_tvt) --")
nb_levelabs = {}
for case in cases:
    nb = NB[case]; dd = DD[case]
    vals, wts = [], []
    for j, dist in zip(nb, dd):
        cj = cases_ref[j]
        if cj in wells:
            vals.append(wells[cj]["eval_mean_tvt"]); wts.append(1.0 / (dist + 1.0))
    if vals:
        vals = np.array(vals); wts = np.array(wts)
        nb_levelabs[case] = float(np.sum(vals * wts) / np.sum(wts))
    else:
        nb_levelabs[case] = np.nan
for w_ in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
    tot = 0.0; n = 0
    for case in cases:
        s = SS[case]; w = wells[case]
        pred_level = nb_levelabs[case]
        if np.isnan(pred_level):
            pred = w["tps"]
        else:
            pred = (1 - w_) * w["tps"] + w_ * pred_level
        err = pred - w["true"]
        tot += float(np.sum(err * err)); n += s["n"]
    rmse = np.sqrt(tot / n)
    rec(f"R6_blend_tps_nbLevel_w{w_}", rmse)

# ---------- summary ----------
results_sorted = sorted(results, key=lambda x: x[1])
print("\n=== TOP 12 (lowest RMSE) ===")
for name, rmse in results_sorted[:12]:
    g = PERS - rmse
    print(f"{name:42s} {rmse:9.4f}  gain={g:+.4f}")

best_name, best_rmse = results_sorted[0]
print(f"\nBEST = {best_name}  RMSE={best_rmse:.4f}  gain_vs_persistence={PERS-best_rmse:+.4f}")
pd.DataFrame(results, columns=["variant", "rmse"]).to_csv(os.path.join(OUT, "rescue_ab_results.csv"), index=False)
print("saved rescue_ab_results.csv")
