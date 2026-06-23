"""
exp116 続き(ユーザ再設計): exp029流の近傍選択で各井の最適(a,b)を空間内挿して TVT 予測。

要点(ユーザ指示):
 - 近傍に絞る(同フィールド grp 内の K 近傍, 距離重み)。広域平均では空間類似が無意味。
 - 各 train 井の最適(a,b)は既知(full TVT) → 対象井のは近傍の既知(a,b)から内挿(リーク無)。
 - b は掘削方位(azimuth, PS前で既知=リーク無)を使える: 近傍の dip ベクトル D を解いて b=D·u_self。

予測式: TVT_pred(MD)=TVT(PS)+a*(Z(MD)-Z(PS))+b*(MD-MD_PS)。全773 honest pooled CV。
test 列は MD,X,Y,Z,GR,TVT_input のみ(マーカー無) → 自分のdipは pre-PS の TVT_input+Z からのみ leak-free。
参照: persistence 15.9099 / UK(exp029 K=4) 10.6414 / a=-1 oracle-b 天井 7.59。
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
OUT = os.path.dirname(os.path.abspath(__file__))

ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
GRP = ref["grp"].to_dict()
az_rad = np.radians(ref["azimuth"].values)
U_all = np.c_[np.sin(az_rad), np.cos(az_rad)]
PSxy = ref[["ps_x", "ps_y"]].values
cref = ref.index.to_numpy(); cidx = {c: i for i, c in enumerate(cref)}
grp_arr = ref["grp"].values

# ---------- Pass1: per-well eval配列 + 既知(a,b) ----------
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
    # 既知の最適: free(a,b), a=-1のbest b(=b_am1=地層dip率)
    cf, *_ = np.linalg.lstsq(np.c_[dZ, dN], dtvt, rcond=None)
    b_am1 = float(np.sum(dN * (dtvt + dZ)) / np.sum(dN * dN))
    # leak-free 自分pre-PS dip = mean(dTVT_input+dZ) (横引き部) — test再現可
    kk = np.where(known)[0]
    dti = np.diff(TI[kk]); dzk = np.diff(Z[kk]); dmk = np.diff(md[kk])
    lat = (dmk > 0) & (np.abs(dzk / np.where(dmk == 0, 1, dmk)) < 0.10)
    b_pre = float(np.sum(dti[lat] + dzk[lat]) / np.sum(dmk[lat])) if lat.sum() > 20 else (
        float(np.sum(dti + dzk) / np.sum(dmk)) if np.sum(dmk) > 0 else 0.0)
    W[case] = dict(dZ=dZ, dN=dN, true=true, tps=tps,
                   orc_a=float(cf[0]), orc_b=float(cf[1]), b_am1=b_am1, b_pre=b_pre)

cases = list(W.keys())
orc_a = np.array([W[c]["orc_a"] for c in cases])
orc_b = np.array([W[c]["orc_b"] for c in cases])
b_am1 = np.array([W[c]["b_am1"] for c in cases])
b_pre = np.array([W[c]["b_pre"] for c in cases])
cpos = PSxy[[cidx[c] for c in cases]]
cu = U_all[[cidx[c] for c in cases]]
cgrp = grp_arr[[cidx[c] for c in cases]]
tree = cKDTree(cpos)
print(f"n wells = {len(cases)}")


def neighbors(it, K, same_group=True):
    """対象 it(cases index) の近傍 K(自分除く)。same_group なら同grp優先,不足分は最近傍で補う。"""
    if same_group:
        same = np.where((cgrp == cgrp[it]))[0]
        same = same[same != it]
        if len(same) >= K:
            d = np.hypot(*(cpos[same] - cpos[it]).T)
            order = same[np.argsort(d)][:K]
            return order
        # 不足: 同grp全部 + 最近傍で補完
        need = K - len(same)
        dist, nn = tree.query(cpos[it], k=min(len(cases), K + 30))
        extra = [j for j in nn if j != it and j not in set(same)][:need]
        return np.array(list(same) + extra)
    else:
        dist, nn = tree.query(cpos[it], k=K + 1)
        return np.array([j for j in nn if j != it][:K])


def idw(it, nb):
    d = np.hypot(*(cpos[nb] - cpos[it]).T)
    w = 1.0 / np.maximum(d, 1.0) ** 2
    return w / w.sum()


def dipvec(nb, w, bvals):
    """重み付き b_j = D·u_j を解く(掘削方位)。"""
    Uw = cu[nb] * np.sqrt(w)[:, None]
    bw = bvals[nb] * np.sqrt(w)
    D, *_ = np.linalg.lstsq(Uw, bw, rcond=None)
    return D


acc = {}
def add(name, err): s = acc.setdefault(name, [0.0, 0]); s[0] += float(np.sum(err**2)); s[1] += len(err)

pred_ab = {}   # OOS で内挿した (a,b) を貯めて coherence 測定
for K in [4, 8]:
    for sg in [True, False]:
        tag = f"K{K}_{'grp' if sg else 'all'}"
        a_hat_idw = np.full(len(cases), np.nan); b_hat_idw = np.full(len(cases), np.nan)
        b_hat_drill = np.full(len(cases), np.nan); a_hat = np.full(len(cases), np.nan)
        for ci, case in enumerate(cases):
            it = cidx[case]
            nb_global = neighbors(it, K, sg)
            # nb_global は cases index と一致(cposはcases順) → そのまま使える
            nb = nb_global
            w = idw(it, nb)
            a_i = float(np.sum(w * orc_a[nb])); b_i = float(np.sum(w * orc_b[nb]))
            b_amidw = float(np.sum(w * b_am1[nb]))
            D = dipvec(nb, w, b_am1)
            b_drill = float(D @ cu[ci])
            a_hat[ci] = a_i; a_hat_idw[ci] = a_i; b_hat_idw[ci] = b_amidw; b_hat_drill[ci] = b_drill
            dZ, dN, true, tps = W[case]["dZ"], W[case]["dN"], W[case]["true"], W[case]["tps"]
            def P(a, b): return (tps + a * dZ + b * dN) - true
            # 変種
            add(f"{tag}_ab_idw", P(a_i, b_i))                 # 最適(a,b)をIDW内挿
            add(f"{tag}_am1_bidw", P(-1.0, b_amidw))          # a=-1, b=近傍b_am1のIDW
            add(f"{tag}_am1_bdrill", P(-1.0, b_drill))        # a=-1, b=掘削方位投影(本命)
            add(f"{tag}_aidw_bdrill", P(a_i, b_drill))        # a内挿 + b方位
            # shrinkage(deviation補正): pred=tps - c*(dZ - b*dN)
            for c in [0.1, 0.2]:
                add(f"{tag}_shrink{c}_bdrill", (tps - c * (dZ - b_drill * dN)) - true)
        if K == 4 and sg:
            pred_ab["a_idw"] = a_hat_idw.copy(); pred_ab["b_amidw"] = b_hat_idw.copy()
            pred_ab["b_drill"] = b_hat_drill.copy()

# persistence
for case in cases:
    dZ, dN, true, tps = W[case]["dZ"], W[case]["dN"], W[case]["true"], W[case]["tps"]
    add("persistence", (tps + 0 * dZ) - true)

res = {k: np.sqrt(v[0] / v[1]) for k, v in acc.items()}
print(f"\n{'variant':26s} {'RMSE':>9s}")
print(f"{'persistence':26s} {res['persistence']:9.4f}")
for tag in ["K4_grp", "K8_grp", "K4_all", "K8_all"]:
    for suf in ["ab_idw", "am1_bidw", "am1_bdrill", "aidw_bdrill", "shrink0.1_bdrill", "shrink0.2_bdrill"]:
        k = f"{tag}_{suf}"
        if k in res:
            mk = " <<beats persist" if res[k] < 15.9099 else ""
            print(f"{k:26s} {res[k]:9.4f}{mk}")

# ---------- 診断: 近傍内挿した(a,b)は真の最適(a,b)を当てるか(OOS) ----------
def r2(true, pred):
    m = np.isfinite(true) & np.isfinite(pred)
    ss = np.sum((true[m] - pred[m]) ** 2); st = np.sum((true[m] - true[m].mean()) ** 2)
    return 1 - ss / st
print("\n=== OOS で近傍内挿が真の最適(a,b)を当てる精度 (K4_grp) ===")
print(f" a: corr(orc_a, IDW近傍a)={np.corrcoef(orc_a, pred_ab['a_idw'])[0,1]:.3f}  OOS R²={r2(orc_a, pred_ab['a_idw']):.3f}")
print(f" b_am1: corr(b_am1, IDW近傍)={np.corrcoef(b_am1, pred_ab['b_amidw'])[0,1]:.3f}  OOS R²={r2(b_am1, pred_ab['b_amidw']):.3f}")
print(f" b_am1: corr(b_am1, 掘削方位D·u)={np.corrcoef(b_am1, pred_ab['b_drill'])[0,1]:.3f}  OOS R²={r2(b_am1, pred_ab['b_drill']):.3f}")
print(f" b_am1 std={b_am1.std():.4f}  → b誤差 0.005×N(最大~6500)=±32ft のレバー腕")

pd.DataFrame([{"variant": k, "rmse": res[k]} for k in res]).sort_values("rmse").to_csv(
    os.path.join(OUT, "neighbor_ab_results.csv"), index=False)
print("\nsaved neighbor_ab_results.csv")
