"""
exp120: exp116 手法の a を「-0.6 を中心に近傍へ少しだけ寄せる」補正を試す。

exp116 確定: pred = TVT(PS) - c*(ΔZ - b*dN) = TVT(PS) + A·ΔZ + (c*b)·dN
  A = a_eff = -c = -0.6 (固定), b = 近傍K80 掘削方位 D·u, c=0.6 → honest 12.15。
a は近傍と弱い相関(corr≈0.28, OOS R²≈0)。ならば A を固定でなく
  A_i = a0 + λ·(近傍a信号_i − 平均)   (a0=-0.6 中心, λ=小)
として per-well に少し寄せると改善するか? λ=0 で 12.15 を再現。

近傍a信号 2種:
 (S1) ahat = a_free(自由joint fit)の近傍IDW平均  ← ユーザが見た corr0.28 の量そのもの
 (S2) ahat* = 「b項固定下での per-well 最適 A」の近傍IDW平均  ← 残差に整合した強い版
全773 honest pooled CV + nested GroupKFold で λ を過適合チェック。
参照: persistence 15.91 / exp116(λ=0) 12.15 / a=-1完璧b 7.59。
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
EXP116 = os.path.join(ROOT, "EXP", "exp116")
OUT = os.path.dirname(os.path.abspath(__file__))

ref = pd.read_csv(os.path.join(EXP116, "well_features.csv")).set_index("case")
grp_all = ref["grp"].to_dict()
A0, C, KB = -0.6, 0.6, 80   # 中心a, b収縮, b近傍数

# per-well eval + a_free + heel→toe u + ps
W = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in grp_all:
        continue
    df = pd.read_csv(f)
    md, X, Y, Z, TVT, TI = df.MD.values, df.X.values, df.Y.values, df.Z.values, df.TVT.values, df.TVT_input.values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; true = TVT[ev]; tps = TVT[ps]; dt = true - tps
    if np.sum(dN * dN) <= 0 or np.sum(dZ * dZ) <= 0:
        continue
    cf, *_ = np.linalg.lstsq(np.c_[dZ, dN], dt, rcond=None)
    b_am1 = float(np.sum(dN * (dt + dZ)) / np.sum(dN * dN))
    dx, dy = X[-1] - X[0], Y[-1] - Y[0]; nn = np.hypot(dx, dy)
    u = np.array([dx / nn, dy / nn]) if nn > 1e-9 else np.array([1.0, 0.0])
    W[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps, a_free=float(cf[0]),
                   b_am1=b_am1, ux=u[0], uy=u[1], psx=X[ps], psy=Y[ps], grp=grp_all[case])

cases = list(W); N = len(cases)
pos = np.array([[W[c]["psx"], W[c]["psy"]] for c in cases])
U = np.array([[W[c]["ux"], W[c]["uy"]] for c in cases])
b_am1 = np.array([W[c]["b_am1"] for c in cases])
a_free = np.array([W[c]["a_free"] for c in cases])
grp = np.array([W[c]["grp"] for c in cases])
tree = cKDTree(pos)
print(f"n wells = {N}")

# b_drill (近傍K80 掘削方位, LOO)
b_drill = np.empty(N)
for i in range(N):
    _, idx = tree.query(pos[i], k=KB + 1); idx = np.array([j for j in idx if j != i][:KB])
    dd = np.hypot(*(pos[idx] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
    Uw = U[idx] * np.sqrt(w)[:, None]
    D, *_ = np.linalg.lstsq(Uw, b_am1[idx] * np.sqrt(w), rcond=None)
    b_drill[i] = D @ U[i]

# 残差整合の per-well 最適A: A* = argmin_A ||A·ΔZ - (true - tps - C*b_drill*dN)||
Astar = np.empty(N)
for i, c in enumerate(cases):
    w = W[c]; resid = w["true"] - w["tps"] - C * b_drill[i] * w["dN"]
    Astar[i] = np.sum(w["dZ"] * resid) / np.sum(w["dZ"] * w["dZ"])


def idw_loo(vals, K):
    vp = np.empty(N)
    for i in range(N):
        _, idx = tree.query(pos[i], k=K + 1); idx = np.array([j for j in idx if j != i][:K])
        dd = np.hypot(*(pos[idx] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
        vp[i] = np.sum(w * vals[idx])
    return vp


def pooled(A_arr, idxs=None):
    sse = 0.0; n = 0
    rng = range(N) if idxs is None else idxs
    for i in rng:
        w = W[cases[i]]
        pred = w["tps"] + A_arr[i] * w["dZ"] + C * b_drill[i] * w["dN"]
        e = pred - w["true"]; sse += float(np.sum(e * e)); n += len(e)
    return np.sqrt(sse / n), n


print(f"\nbaseline λ=0 (A=-0.6 固定) = {pooled(np.full(N, A0))[0]:.4f}  (期待 12.15)")
print(f"oracle A* (b項固定下の per-well 最適A, 既知) = {pooled(Astar)[0]:.4f}  (=この b の下での a の天井)")
print(f"oracle a_free (自由a, 既知) ≈ exp116 ORC_free 5.34 相当\n")

lams = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
for sig_name, sig in [("S1: a_free 近傍IDW", a_free), ("S2: A* 近傍IDW", Astar)]:
    print(f"=== {sig_name}  (corr(真, 近傍信号)) ===")
    for Ka in [8, 30, 80]:
        ahat = idw_loo(sig, Ka)
        target = a_free if sig_name.startswith("S1") else Astar
        cc = np.corrcoef(target, ahat)[0, 1]
        cen = ahat.mean()
        best = (1e9, None)
        line = []
        for lam in lams:
            A = A0 + lam * (ahat - cen)
            r, _ = pooled(A)
            if r < best[0]:
                best = (r, lam)
            line.append(f"λ{lam}={r:.3f}")
        print(f"  Ka={Ka:2d} corr={cc:+.3f}: best={best[0]:.4f}@λ{best[1]}  | " + " ".join(line[:6]))
    print()

# 最良設定で nested GroupKFold(grp) — 過適合チェック (S2/Ka80)
ahat = idw_loo(Astar, 80); cen = ahat.mean()
gkf = GroupKFold(5); idx_all = np.arange(N)
oof_sse = oof_n = 0; picks = []
for tr, te in gkf.split(idx_all, groups=grp):
    best = (1e9, None)
    for lam in lams:
        r, _ = pooled(A0 + lam * (ahat - cen), idxs=tr)
        if r < best[0]:
            best = (r, lam)
    picks.append(best[1])
    s, nn = pooled(A0 + best[1] * (ahat - cen), idxs=te)
    oof_sse += s * s * nn; oof_n += nn
print(f"nested GroupKFold (S2 Ka80): OOF={np.sqrt(oof_sse/oof_n):.4f}  picks={picks}")
print(f"\n[まとめ] persistence 15.91 / exp116 λ=0 12.15 / A* oracle {pooled(Astar)[0]:.2f}")
