"""
exp116 続き(確定版): exp029流の近傍 + 掘削方位 b + 収縮で TVT 予測の honest CV。

ユーザ設計に忠実:
 - 各 train 井の最適 b は既知(full TVT) → 対象井のは近傍から推定(リーク無, 対象自身は不使用)。
 - b は掘削方位(azimuth, 既知)で投影: 近傍の b_am1 から dip ベクトル D を解き b=D·u_self。
 - a は予測不能(OOS R²<0)なので固定/収縮: pred=tps - c*(dZ - b*dN)  (a_eff=-c, b_eff=c*b)。
 - 近傍 level 残差(=近傍の eval 平均 TVT ドリフト)の IDW も併用可(=面側 level の弱kriging)。

honest pooled CV(773, LOO 近傍=対象自身除く全井; テストでは全 train 井が近傍候補で現実的)。
hyperparam(K,c,kap)は GroupKFold(grp) nested で過適合チェック。
b ソース: b_am1(近傍 eval最適=正当に既知) vs b_pre(近傍 pre-PS dip=超保守) を比較。
参照: persistence 15.9099 / UK(exp029) 10.6414。
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))

ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
az = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az), np.cos(az)]
PSxy = ref[["ps_x", "ps_y"]].values
cidx = {c: i for i, c in enumerate(ref.index.to_numpy())}
grp_all = ref["grp"].values

# ---- per-well 収集 ----
W = {}
for f in sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv"))):
    case = os.path.basename(f).split("__")[0]
    if case not in cidx:
        continue
    df = pd.read_csv(f)
    md, Z, TVT, TI = df["MD"].values, df["Z"].values, df["TVT"].values, df["TVT_input"].values
    known = ~np.isnan(TI); ev = ~known
    if ev.sum() == 0 or known.sum() < 20:
        continue
    ps = np.where(known)[0][-1]
    dZ = Z[ev] - Z[ps]; dN = md[ev] - md[ps]; true = TVT[ev]; tps = TVT[ps]
    dtvt = true - tps
    b_am1 = float(np.sum(dN * (dtvt + dZ)) / np.sum(dN * dN))     # 近傍として既知(リーク無)
    lev = float(np.mean(true) - tps)                              # 近傍 level 残差(既知)
    kk = np.where(known)[0]
    dti = np.diff(TI[kk]); dzk = np.diff(Z[kk]); dmk = np.diff(md[kk])
    lat = (dmk > 0) & (np.abs(dzk / np.where(dmk == 0, 1, dmk)) < 0.10)
    b_pre = float(np.sum(dti[lat] + dzk[lat]) / np.sum(dmk[lat])) if lat.sum() > 20 else 0.0
    W[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps, b_am1=b_am1, b_pre=b_pre, lev=lev)

cases = list(W.keys())
N = len(cases)
pos = PSxy[[cidx[c] for c in cases]]
U = U_all[[cidx[c] for c in cases]]
grp = grp_all[[cidx[c] for c in cases]]
b_am1 = np.array([W[c]["b_am1"] for c in cases])
b_pre = np.array([W[c]["b_pre"] for c in cases])
lev = np.array([W[c]["lev"] for c in cases])
tree = cKDTree(pos)
print(f"n wells = {N}")


def neighbor_idx(i, K):
    d, nn = tree.query(pos[i], k=K + 1)
    return np.array([j for j in nn if j != i][:K]), None


def estimate(K, bsrc):
    """各井 LOO: 近傍K(対象除く)から b_drill(掘削方位投影) と lev_idw を推定。"""
    bvals = b_am1 if bsrc == "b_am1" else b_pre
    b_drill = np.empty(N); lev_idw = np.empty(N)
    for i in range(N):
        nb, _ = neighbor_idx(i, K)
        d = np.hypot(*(pos[nb] - pos[i]).T)
        w = 1.0 / np.maximum(d, 1.0) ** 2; w /= w.sum()
        Uw = U[nb] * np.sqrt(w)[:, None]; bw = bvals[nb] * np.sqrt(w)
        D, *_ = np.linalg.lstsq(Uw, bw, rcond=None)
        b_drill[i] = D @ U[i]
        lev_idw[i] = np.sum(w * lev[nb])
    return b_drill, lev_idw


def pooled_rmse(c, kap, b_drill, lev_idw, idxs=None):
    sse = 0.0; n = 0
    rng = range(N) if idxs is None else idxs
    for i in rng:
        w = W[cases[i]]
        pred = w["tps"] - c * (w["dZ"] - b_drill[i] * w["dN"]) + kap * lev_idw[i]
        e = pred - w["true"]; sse += np.sum(e * e); n += len(e)
    return np.sqrt(sse / n), n

# persistence 検算
pers, _ = pooled_rmse(0.0, 0.0, np.zeros(N), np.zeros(N))
print(f"persistence = {pers:.4f} (期待 15.9099)")

# ---- グリッド(LOO 近傍, pooled) ----
Ks = [16, 30, 50, 80]
cs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
kaps = [0.0, 0.3, 0.5, 0.7, 1.0]
cache = {}
print("\n=== pooled RMSE グリッド (b=近傍eval最適 b_am1) ===")
best = (1e9, None)
for K in Ks:
    bd, lv = estimate(K, "b_am1"); cache[("b_am1", K)] = (bd, lv)
    for c in cs:
        for kap in kaps:
            r, _ = pooled_rmse(c, kap, bd, lv)
            if r < best[0]:
                best = (r, (K, c, kap))
print(f" 最良(in-CV) = {best[0]:.4f}  @ K={best[1][0]} c={best[1][1]} kap={best[1][2]}")
# 代表点
for K in Ks:
    bd, lv = cache[("b_am1", K)]
    r_drill, _ = pooled_rmse(0.2, 0.0, bd, lv)         # 収縮のみ(b掘削方位)
    r_comb, _ = pooled_rmse(best[1][1], 0.5, bd, lv)
    print(f"  K={K:2d}: shrink0.2 b掘削方位={r_drill:.4f}   +levIDW(kap0.5)={r_comb:.4f}")

# b_pre(超保守 leak-free)比較
bdp, lvp = estimate(16, "b_pre")
rp, _ = pooled_rmse(0.15, 0.5, bdp, lvp)
print(f"\n b=近傍pre-PS dip(超保守) K16 c0.15 kap0.5 = {rp:.4f}  (b_am1版より弱い想定)")

# ---- nested GroupKFold(grp): drift-only(kap=0) と combined を分離 ----
gkf = GroupKFold(n_splits=5)
idx_all = np.arange(N)
estK = {K: cache[("b_am1", K)] for K in Ks}

def nested(kapset, label):
    oof_sse = 0.0; oof_n = 0; picks = []
    for tr, te in gkf.split(idx_all, groups=grp):
        bestcfg = (1e9, None)
        for K in Ks:
            bd, lv = estK[K]
            for c in cs:
                for kap in kapset:
                    r, _ = pooled_rmse(c, kap, bd, lv, idxs=tr)
                    if r < bestcfg[0]:
                        bestcfg = (r, (K, c, kap))
        K, c, kap = bestcfg[1]; picks.append((K, c, kap))
        bd, lv = estK[K]
        s, nn = pooled_rmse(c, kap, bd, lv, idxs=te)
        oof_sse += s * s * nn; oof_n += nn
    oof = np.sqrt(oof_sse / oof_n)
    print(f" {label}: nested OOF = {oof:.4f} (+{pers-oof:.2f})  picks={picks}")
    return oof

print("\n=== nested GroupKFold(grp,5) ===")
print("  注: GroupKFold は同フィールド近傍を丸ごと除くため level項に不当に厳しい(test では同フィールドtrain井が存在=LOOが現実的)")
oof_drift = nested([0.0], "drift-only(掘削方位b+収縮, フィールド跨ぎ汎化)")
oof_comb = nested(kaps, "combined(+level残差IDW)")

# drift-only LOO 最良(c は global scalar 1個=楽観小)
best_drift = (1e9, None)
for K in Ks:
    bd, lv = cache[("b_am1", K)]
    for c in cs:
        r, _ = pooled_rmse(c, 0.0, bd, lv)
        if r < best_drift[0]:
            best_drift = (r, (K, c))

print("\n=== まとめ(honest pooled CV, 773) ===")
print(f" persistence                       15.9099")
print(f" drift-only(本命) LOO最良          {best_drift[0]:.4f} (+{pers-best_drift[0]:.2f})  K={best_drift[1][0]} c={best_drift[1][1]}")
print(f" drift-only nested OOF(汎化確定)    {oof_drift:.4f} (+{pers-oof_drift:.2f})  ← ユーザ手法の確定値")
print(f" +level残差IDW LOO最良             {best[0]:.4f} (+{pers-best[0]:.2f})  (=弱kriging, UK領域)")
print(f" UK(exp029 面推定)                 10.6414")
print(f" blend(既存最良)                    8.26")
