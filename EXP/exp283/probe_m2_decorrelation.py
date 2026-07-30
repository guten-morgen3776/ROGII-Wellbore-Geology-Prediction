"""exp283 事前観測: exp233 M2/M3 の per-row OOF を作り、4アームとの脱相関と
5アーム凸ブレンドでの上積み(上限値)を測る。exp281 の U-beam 検算と同型。"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP" / "exp233"))
import exp233_dualfield_ll_cv as E

t0 = time.time()
import glob, os
files = sorted(glob.glob(str(ROOT / "input" / "train" / "*__horizontal_well.csv")))
wells = [E.load_well(fp, i) for i, fp in enumerate(files)]
wids = [os.path.basename(fp).split("__")[0] for fp in files]
fx, fy, fwi, D_raw, D_sm = E.build_fields(wells)
SP = np.vstack([wd["sp"] for wd in wells])
TH = E.theta_loc_field(wells, SP)
print(f"[load+surf] {time.time()-t0:.1f}s", flush=True)

MODELS = ["M1", "M2", "M3"]
NCOL = {"M1": E.NBIN, "M2": E.NBIN + 2, "M3": 2 * E.NBIN + 2}
A_full = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
y_full = {m: np.zeros(NCOL[m]) for m in MODELS}
per = []
for wd in wells:
    A_w = {m: np.zeros((NCOL[m], NCOL[m])) for m in MODELS}
    y_w = {m: np.zeros(NCOL[m]) for m in MODELS}
    G_pred, dd_pred = {}, None
    mat = None
    for R in E.REGIMES:
        Dk = np.empty(E.K); Dr = np.empty(E.K); Ds = np.empty(E.K); dd = np.empty(E.K)
        for j in range(E.K):
            Dk[j], Dr[j], Ds[j], dd[j] = E.estimate_segment(
                fx, fy, fwi, D_raw, D_sm, wd["wi"], wd["mid"][j], R)
        for m in MODELS:
            G = E.design(wd, Dk, Dr, Ds, dd, TH[wd["wi"]], m)
            A_w[m] += G.T @ G; y_w[m] += G.T @ wd["R0"]
            if R == 0.0: G_pred[m] = G
        if R == 0.0:
            dd_pred = dd
            mat = (Dk, Dr, Ds, dd)
    for m in MODELS:
        A_full[m] += A_w[m]; y_full[m] += y_w[m]
    per.append(dict(wd=wd, A_w=A_w, y_w=y_w, G=G_pred, dd=dd_pred, mat=mat))
print(f"[fit] {time.time()-t0:.1f}s", flush=True)

pred = {m: [] for m in MODELS}
for rec in per:
    for m in MODELS:
        kap = E.solve_lin(A_full[m] - rec["A_w"][m], y_full[m] - rec["y_w"][m])
        pred[m].append(rec["G"][m] @ kap)
P = {m: np.concatenate(pred[m]).astype(np.float64) for m in MODELS}
OUT = Path(__file__).resolve().parent / "artifacts"
OUT.mkdir(exist_ok=True)
np.savez_compressed(OUT / "m2m3_oof.npz",
                    m1=P["M1"].astype(np.float32), m2=P["M2"].astype(np.float32), m3=P["M3"].astype(np.float32))

# ---- 突合 ----
import pyarrow.dataset as ds
tb = ds.dataset(str(ROOT/"EXP/exp242/artifacts/full/Xy.parquet"), format="parquet").to_table(columns=["well","target"])
well = tb.column("well").to_numpy(zero_copy_only=False).astype(str)
y = tb.column("target").to_numpy(zero_copy_only=False).astype(np.float64)
assert len(y) == len(P["M2"]), (len(y), len(P["M2"]))
own = np.concatenate([np.full(len(wd["R0"]), wids[wd["wi"]]) for wd in wells])
assert (own == well).all(), "well 順不一致"
print("[align] rows OK", len(y))

AN = ROOT/"EXP/exp276/artifacts/anchors"
arms = {k: np.load(AN/f"{k}_oof.npy").astype(np.float64) for k in
        ["full249","warp","hmm","sdf","exp249","exp265"]}
arms["M2"] = P["M2"]; arms["M3"] = P["M3"]; arms["M1"] = P["M1"]

rmse = lambda e: float(np.sqrt(np.mean(e**2)))
wser = pd.Series(well)
def levswing(p):
    d = pd.DataFrame({"w":well,"p":p,"t":y})
    m = d.groupby("w",sort=False)[["p","t"]].transform("mean")
    lev = rmse(m["p"].to_numpy()-m["t"].to_numpy())
    sw = rmse((p-m["p"].to_numpy())-(y-m["t"].to_numpy()))
    return lev, sw

print("\n=== standalone (773 pooled, drift) ===")
print(f"{'arm':10s} {'RMSE':>8s} {'level':>7s} {'swing':>7s}")
print(f"{'persist':10s} {rmse(y):8.4f}")
for k in ["full249","warp","hmm","sdf","exp249","exp265","M1","M2","M3"]:
    l,s = levswing(arms[k]); print(f"{k:10s} {rmse(arms[k]-y):8.4f} {l:7.3f} {s:7.3f}")

# 残差相関(生 / de-shrink 後 exp278方式)
print("\n=== residual corr vs M2  (raw / de-shrunk) ===")
def deshrink(e):
    a = float(np.dot(e, y)/np.dot(y, y))
    return e - a*y, a
E2, a2 = deshrink(arms["M2"]-y)
E3, a3 = deshrink(arms["M3"]-y)
for k in ["full249","warp","hmm","sdf","exp265"]:
    ek = arms[k]-y; rk,_ = deshrink(ek)
    print(f"  M2 x {k:8s} raw={np.corrcoef(arms['M2']-y, ek)[0,1]:+.3f}  deshrunk={np.corrcoef(E2, rk)[0,1]:+.3f}")
print("  M2 x M3  raw=%+.3f" % np.corrcoef(arms['M2']-y, arms['M3']-y)[0,1])
print("  a(shrink) M2=%.3f M3=%.3f" % (a2, a3))

# 5アーム凸ブレンド(exp265 の壁に M2 を足す・重み走査 = 楽観側上限)
print("\n=== exp265 anchor に M2/M3 を凸で足す(w 走査, 楽観上限) ===")
for name in ["M2","M3"]:
    best=(9e9,0)
    for w in np.arange(0,0.51,0.01):
        r = rmse((1-w)*arms["exp265"]+w*arms[name]-y)
        if r<best[0]: best=(r,w)
    print(f"  +{name}: best={best[0]:.4f} at w={best[1]:.2f}  (wall exp265={rmse(arms['exp265']-y):.4f}, Δ={best[0]-rmse(arms['exp265']-y):+.4f})")

# 5アーム SLSQP
from scipy.optimize import minimize
base = ["full249","warp","hmm","sdf"]
for extra in [[], ["M2"], ["M3"], ["M2","M3"]]:
    names = base+extra
    M = np.vstack([arms[k] for k in names])
    f = lambda w: rmse(w@M - y)
    n=len(names); w0=np.ones(n)/n
    r = minimize(f, w0, method="SLSQP",
                 constraints=[{"type":"eq","fun":lambda w: w.sum()-1}],
                 bounds=[(0,1)]*n, options={"maxiter":500,"ftol":1e-10})
    print(f"  {'+'.join(extra) or 'base4':12s} -> {r.fun:.4f}  w={np.round(r.x,3)}  ({names})")
print(f"[done] {time.time()-t0:.1f}s")
