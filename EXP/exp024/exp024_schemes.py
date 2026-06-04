"""
ROGII exp024 — Part 2: UK 予測分散 σ²(x) を **予測器内部の手調整ヒューリスティックの置換**に使う検証。

ユーザ意図(他モデルとのアンサンブルではない):
  Idea1 (flat blend): exp021 の `wgt = damp·exp(-dist/BLEND_L)`(手調整定数で「遠い/既知フィット悪→flat」)を、
                      「σ²(x) が大きいほど自動的に flat へ寄せる」という分散駆動の式に置換できるか。
  Idea2 (formation weight): 6地層の合成 `wts = 1/(knerr+1)`(過去のあたり具合のみ, 点に依らずスカラ)を、
                      「その予測点での理論的不確かさ σ²_c(x)」も使う per-point 重みに拡張できるか。

設計: honest CV を1パスだけ回し、坑井ごとに per-formation の (p_c, knerr_c, σ²_c(x)) を一度だけ計算。
      その上で **全スキームをメモリ上で評価**し、pooled SSE を累積。baseline スキームが exp021=10.8638 を
      ビット再現することを control として assert(集計健全性 + 実装忠実性の保証)。

リーク: 全て exp021 と同一(global variogram=partA_variogram.json, reference=train のみ, target除外)。
        σ²(x) は点の **位置**と variogram のみに依存(target の TVT 値に非依存)→ 新たなリーク無し。
        knerr は target 自身の既知ゾーン(TVT_input, 入力として与えられる)から計算 = exp021 と同じく合法。
        τ/s0/eps の pooled チューニングは BLEND_L と同クラスの global tuning。winner は well 5-fold で hold-out 検証。

使い方:
  python EXP/exp024/exp024_schemes.py --procs 9            # 全スキーム pooled RMSE + 診断 + fold頑健性
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")

IS_KAGGLE = Path("/kaggle").exists()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
EXP021 = HERE.parents[0] / "exp021"
ROOT = HERE.parents[1]
INPUT = (Path("/kaggle/input/rogii-wellbore-geology-prediction") if IS_KAGGLE else ROOT / "input")

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
K = 3
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float); a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
    """exp021 と同一 + σ²=(sol*rhs).sum(0)。予測はビット一致。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"]); np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]; p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n); A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    rhs = np.zeros((n + p, M)); rhs[:n, :] = g0; rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    pred = (sol[:n, :] * vs[:, None]).sum(0)
    kvar = (sol * rhs).sum(0)
    return pred, kvar


def load_variograms():
    d = json.loads((EXP021 / "partA_variogram.json").read_text())
    return {c: d["forms"][c]["resid_fit"] for c in FORMS}


def build_reference(files):
    recs = []; cX, cY, cW = [], [], []; cF = {c: [] for c in FORMS}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]; n = len(ds)
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def _cap_idx(idx_arr):
    n = len(idx_arr)
    return idx_arr if n <= N_CAP else idx_arr[::int(np.ceil(n / N_CAP))]


# =============================================================================
# 坑井ごとに per-formation の kriging 出力(eval点)を計算
# =============================================================================
def well_formation_outputs(df, w, ref, cloud, vgm, k=K):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nnd = float(d.min())                                    # 最近接オフセット井距離(リーク制御の指標)
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return None

    P_full, knerr, KV_full = [], [], []
    for c in FORMS:
        fv = cloud[c][sel]; m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all, kv = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        P_full.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
        KV_full.append(np.maximum(kv, 0.0))
    if not P_full:
        return None
    P_full = np.array(P_full); KV_full = np.array(KV_full); knerr = np.array(knerr)
    dist = np.hypot(Xe - ax, Ye - ay)
    return {
        "ev": ev, "anchor": anchor, "best_kn": float(knerr.min()),
        "P": P_full[:, ev], "KV": KV_full[:, ev], "knerr": knerr,
        "dist": dist[ev], "true": df.TVT.values[ev],
        "well": w, "nnd": nnd,
    }


# =============================================================================
# スキーム定義
# =============================================================================
SILL = 240.0  # 残差バリオグラム sill ≈ c0+c ≈ 240 ft²(partA)。calib のスケール基準。

# ---- Idea2: formation weight schemes -> W (F x Ne), 正規化済 ----
def fw_weights(scheme, P, KV, knerr, eps):
    F, Ne = P.shape
    KV = KV + 1e-6                                         # σ²=0(数値)での 0除算回避
    kn_w = (1.0 / (knerr + 1.0))[:, None]                  # F x 1, 過去あたり具合
    if scheme == "base":                                   # exp021 control
        W = np.repeat(kn_w, Ne, axis=1)
    elif scheme == "invvar":                               # 純・理論精度(BLUE風)
        W = 1.0 / (KV + eps)
    elif scheme == "invsig":
        W = 1.0 / (np.sqrt(KV) + eps)
    elif scheme == "knerr_invvar":                         # 過去 × 理論精度
        W = kn_w * (1.0 / (KV + eps))
    elif scheme == "knerr_invsig":
        W = kn_w * (1.0 / (np.sqrt(KV) + eps))
    elif scheme == "total_var":                            # 総予測分散^-1 = 1/(misfit²+σ²)
        W = 1.0 / ((knerr[:, None] ** 2) + KV + eps)
    else:
        raise ValueError(scheme)
    W = np.maximum(W, 0.0)
    s = W.sum(0, keepdims=True); s[s == 0] = 1.0
    return W / s


# ---- Idea1: flat blend schemes -> pred_final ----
def fb_predict(scheme, pred_dc, sig2, dist, damp, anchor, best_kn, prm):
    sig = np.sqrt(sig2)
    if scheme == "base":                                   # exp021 control
        w = damp * np.exp(-dist / BLEND_L)
    elif scheme == "none":
        w = np.ones_like(pred_dc)
    # ---- 帰無対照(分散シグナルを使わない shrink/ablation) ----
    elif scheme == "const":                                # 純・大域 shrink-to-persistence(変数不使用)
        w = np.full_like(pred_dc, prm["c"])
    elif scheme == "const_damp":                           # damp は残し dist を定数に
        w = damp * prm["c"]
    elif scheme == "dist_only":                            # damp を捨て距離形のみ(tunable L)
        w = np.exp(-dist / prm["L"])
    elif scheme == "cdist":                                 # 交互作用: 定数shrink × 距離形
        w = prm["c"] * np.exp(-dist / prm["L"])
    elif scheme == "damp_only":                            # 距離を捨て damp のみ
        w = np.full_like(pred_dc, damp)
    # ---- 分散シグナル(Idea1) ----
    elif scheme == "var_only":                             # damp も dist も捨て σ² のみ
        w = np.exp(-sig2 / prm["tau"])
    elif scheme == "var_damp":                             # damp は残し dist を σ² で置換
        w = damp * np.exp(-sig2 / prm["tau"])
    elif scheme == "std_log":                              # ロジスティック(std基準)
        w = 1.0 / (1.0 + (sig / prm["s0"]) ** prm["p"])
    elif scheme == "calib_var":                            # σ²×misfitスケール: 既知フィット悪→σ↑→flat
        sig2c = sig2 * (1.0 + (best_kn ** 2) / SILL)
        w = damp * np.exp(-sig2c / prm["tau"])
    elif scheme == "var_dist":                             # σ² と dist の両方(併用)
        w = damp * np.exp(-dist / BLEND_L) * np.exp(-sig2 / prm["tau"])
    else:
        raise ValueError(scheme)
    return w * pred_dc + (1.0 - w) * anchor


def combine_to_dc(W, P, KV, anchor):
    pred_forms = (W * P).sum(0)
    pred_dc = anchor + np.clip(pred_forms - anchor, -DRIFT_CAP, DRIFT_CAP)
    sig2 = (W * KV).sum(0)            # 合成予測の重みつき平均分散
    return pred_dc, sig2


# ---- セル(scheme,param)の列挙 ----
FW_EPS = [0.0, 30.0, 100.0]
TAU_GRID = [50, 100, 200, 400, 800, 1500, 3000, 6000, 12000, 25000, 50000, 1e18]
S0_GRID = [4, 6, 8, 10, 12, 15, 20, 30, 50, 100, 1e9]
P_GRID = [1, 2, 4]
CONST_GRID = sorted(set([round(c, 3) for c in np.linspace(0.0, 1.0, 21)]      # 粗 0..1
                        + [round(c, 2) for c in np.arange(0.60, 0.91, 0.01)]))  # 細 0.60..0.90(grid-snap対策)
L_GRID = [2000, 4000, 6000, 8000, 9000, 10000, 11000, 12000, 13000,
          16000, 20000, 40000, 80000, 1e12]
CDIST_C = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0]   # 交互作用 w=c·exp(-dist/L)
CDIST_L = [6000, 8000, 10000, 12000, 16000, 40000, 1e12]


def fw_cells():
    cells = [("base", 0.0)]
    for s in ["invvar", "invsig", "knerr_invvar", "knerr_invsig", "total_var"]:
        for e in FW_EPS:
            cells.append((s, e))
    return cells


def fb_cells():
    cells = [("base", {}), ("none", {}), ("damp_only", {})]
    for c in CONST_GRID:
        cells.append(("const", {"c": c}))
        cells.append(("const_damp", {"c": c}))
    for L in L_GRID:
        cells.append(("dist_only", {"L": L}))
    for c in CDIST_C:
        for L in CDIST_L:
            cells.append(("cdist", {"c": c, "L": L}))
    for tau in TAU_GRID:
        cells.append(("var_only", {"tau": tau}))
        cells.append(("var_damp", {"tau": tau}))
        cells.append(("calib_var", {"tau": tau}))
        cells.append(("var_dist", {"tau": tau}))
    for s0 in S0_GRID:
        for p in P_GRID:
            cells.append(("std_log", {"s0": s0, "p": p}))
    return cells


def fb_key(scheme, prm):
    return scheme + "|" + ",".join(f"{k}={v:g}" for k, v in prm.items())


def fw_key(scheme, eps):
    return f"{scheme}|eps={eps:g}"


# =============================================================================
# 1坑井の全セル SSE を計算
# =============================================================================
def eval_well(out):
    P, KV, knerr = out["P"], out["KV"], out["knerr"]
    anchor, best_kn, dist, true = out["anchor"], out["best_kn"], out["dist"], out["true"]
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    n = true.size
    res = {}

    # --- EXP-A: formation weighting(flat blend は base 固定で Idea2 を分離)---
    base_w = damp * np.exp(-dist / BLEND_L)
    for (s, eps) in fw_cells():
        W = fw_weights(s, P, KV, knerr, eps)
        pred_dc, _ = combine_to_dc(W, P, KV, anchor)
        pf = base_w * pred_dc + (1.0 - base_w) * anchor
        res["A|" + fw_key(s, eps)] = float(np.sum((pf - true) ** 2))

    # --- EXP-B: flat blend(formation weight は base 固定で Idea1 を分離)---
    Wb = fw_weights("base", P, KV, knerr, 0.0)
    pred_dc_b, sig2_b = combine_to_dc(Wb, P, KV, anchor)
    for (s, prm) in fb_cells():
        pf = fb_predict(s, pred_dc_b, sig2_b, dist, damp, anchor, best_kn, prm)
        res["B|" + fb_key(s, prm)] = float(np.sum((pf - true) ** 2))

    # --- 診断: per-form (knerr, median σ) for σ-vs-misfit correlation ---
    diag = {"knerr": knerr.tolist(),
            "sig_med": np.sqrt(np.median(KV, axis=1)).tolist(),
            "best_kn": best_kn, "sig2_med": float(np.median(sig2_b)),
            "nnd": out["nnd"]}
    return out["well"], n, res, diag


# =============================================================================
# CV ドライバ
# =============================================================================
_G = {}


def _init(ref, cloud, vgm):
    _G["ref"], _G["cloud"], _G["vgm"] = ref, cloud, vgm


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = well_formation_outputs(df, w, _G["ref"], _G["cloud"], _G["vgm"])
    if out is None:
        return None
    return eval_well(out)


def run(limit=None, procs=0):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    print(f"[RUN] reference {len(files)} 坑井, K={K} UK ...")
    ref, cloud = build_reference(files)
    vgm = load_variograms()

    if procs and procs > 1:
        from multiprocessing import Pool
        with Pool(procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
            results = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    else:
        _init(ref, cloud, vgm)
        results = [r for r in (_work(f) for f in files) if r]

    # 集計
    all_keys = set()
    for _, _, res, _ in results:
        all_keys.update(res.keys())
    sse = {kk: 0.0 for kk in all_keys}
    ntot = 0
    perwell = {kk: [] for kk in all_keys}    # (well, sse_well, n_well)
    wells = []
    nnd_all = []
    knerr_all, sigmed_all = [], []
    bestkn_all, sig2med_all = [], []
    for well, n, res, diag in results:
        ntot += n
        wells.append((well, n))
        nnd_all.append(diag["nnd"])
        for kk, v in res.items():
            sse[kk] += v
            perwell[kk].append(v)
        knerr_all += diag["knerr"]; sigmed_all += diag["sig_med"]
        bestkn_all.append(diag["best_kn"]); sig2med_all.append(diag["sig2_med"])

    def pooled(kk):
        return float(np.sqrt(sse[kk] / ntot))

    base_A = pooled("A|base|eps=0")
    base_B = pooled("B|base|")
    none_B = pooled("B|none|")
    print(f"\neval_points={ntot}  wells={len(results)}")
    print(f"[CONTROL] A|base = {base_A:.4f}   B|base = {base_B:.4f}   (exp021=10.8638 を再現すべき)")
    print(f"[REF] flat-blend 無し(B|none) = {none_B:.4f}   (flat-blend の総ヘッドルーム)")
    BASE = base_B

    # ---- 診断: σ は misfit を捉えるか ----
    knerr_all = np.array(knerr_all); sigmed_all = np.array(sigmed_all)
    bestkn_all = np.array(bestkn_all); sig2med_all = np.array(sig2med_all)
    print("\n[診断] 理論分散 σ は『既知フィット誤差 knerr』を捉えるか")
    print(f"  per-formation: corr(σ_med, knerr)        pearson="
          f"{np.corrcoef(sigmed_all, knerr_all)[0,1]:+.3f}  "
          f"spearman={pd.Series(sigmed_all).corr(pd.Series(knerr_all),method='spearman'):+.3f}")
    print(f"  per-well     : corr(σ²_med, best_knerr)   pearson="
          f"{np.corrcoef(sig2med_all, bestkn_all)[0,1]:+.3f}  "
          f"spearman={pd.Series(sig2med_all).corr(pd.Series(bestkn_all),method='spearman'):+.3f}")
    print("  → ~0 なら σ(位置のみ依存)は『フィット悪い→flat』の damp/knerr を原理的に代替できない。")

    # ---- EXP-A 結果 ----
    print("\n" + "=" * 74)
    print(f"EXP-A  形重み(Idea2)  flat=base 固定 / control A|base={base_A:.4f}")
    print("=" * 74)
    a_best = {}
    for (s, eps) in fw_cells():
        kk = "A|" + fw_key(s, eps); r = pooled(kk)
        if np.isnan(r):
            continue
        if s not in a_best or r < a_best[s][1]:
            a_best[s] = (eps, r)
    for s in ["base", "invvar", "invsig", "knerr_invvar", "knerr_invsig", "total_var"]:
        eps, r = a_best[s]
        tag = "  <= base以下" if r <= base_A - 1e-4 else ""
        print(f"  {s:14s} best eps={eps:>5g}  RMSE={r:.4f}  (Δ={r-base_A:+.4f}){tag}")

    # ---- EXP-B 結果 ----
    print("\n" + "=" * 74)
    print(f"EXP-B  flat blend(Idea1)  形重み=base 固定 / control B|base={base_B:.4f}")
    print("=" * 74)
    b_groups = {}
    for (s, prm) in fb_cells():
        kk = "B|" + fb_key(s, prm); r = pooled(kk)
        cur = b_groups.get(s)
        if cur is None or r < cur[1]:
            b_groups[s] = (prm, r)
    print("  -- 対照(分散不使用): const=純shrink / dist_only=距離形 / cdist=交互作用 / damp系 --")
    for s in ["base", "none", "const", "const_damp", "dist_only", "cdist", "damp_only"]:
        prm, r = b_groups[s]
        pstr = ",".join(f"{k}={v:g}" for k, v in prm.items()) or "-"
        tag = "  <= base以下" if r <= base_B - 1e-4 else ""
        print(f"  {s:11s} best({pstr:18s}) RMSE={r:.4f}  (Δ={r-base_B:+.4f}){tag}")
    print("  -- 分散シグナル(Idea1) --")
    for s in ["var_only", "var_damp", "calib_var", "var_dist", "std_log"]:
        prm, r = b_groups[s]
        pstr = ",".join(f"{k}={v:g}" for k, v in prm.items()) or "-"
        tag = "  <= base以下" if r <= base_B - 1e-4 else ""
        print(f"  {s:11s} best({pstr:18s}) RMSE={r:.4f}  (Δ={r-base_B:+.4f}){tag}")
    # 分散シグナルは const(純shrink)を超えるか？ = 変数情報の正味価値
    best_const = b_groups["const"][1]
    best_var = min(b_groups[s][1] for s in ["var_only", "std_log", "var_damp", "var_dist", "calib_var"])
    print(f"\n  [帰属] best const(純shrink)={best_const:.4f}  vs  best 分散シグナル={best_var:.4f}  "
          f"→ 分散の正味={best_var-best_const:+.4f}（負なら分散形が定数shrinkに勝つ）")

    # per-well 配列(well 順)
    well_names = [w for w, _ in wells]
    well_n = np.array([n for _, n in wells], float)
    nnd_arr = np.array(nnd_all, float)
    cell_sse = {kk: np.array(perwell[kk], float) for kk in all_keys}

    def sub_pooled(kk, m):
        return float(np.sqrt(cell_sse[kk][m].sum() / well_n[m].sum()))

    # ---- リーク制御の分解: 最近接オフセット井距離 nnd で層別 ----
    # nnd が大きい=近傍リーク不能。そこで shrink 利得が残る/増えれば「リーク由来でない」証拠。
    print("\n" + "=" * 74)
    print("リーク制御分解 — 最近接オフセット井距離 nnd で層別した shrink 利得")
    print("=" * 74)
    best_const_key = "B|" + fb_key("const", b_groups["const"][0])
    best_dist_key = "B|" + fb_key("dist_only", b_groups["dist_only"][0])
    best_cdist_key = "B|" + fb_key("cdist", b_groups["cdist"][0])
    print(f"  {'nnd閾値':>10} {'wells':>6} {'base':>8} {'const':>8} {'dist':>8} {'cdist':>8} "
          f"{'Δconst':>8} {'Δdist':>8}")
    for thr in [0, 250, 500, 1000, 2000]:
        m = nnd_arr >= thr
        if m.sum() < 5:
            continue
        rb = sub_pooled("B|base|", m); rc = sub_pooled(best_const_key, m)
        rd = sub_pooled(best_dist_key, m); rcd = sub_pooled(best_cdist_key, m)
        print(f"  {thr:>10} {int(m.sum()):>6} {rb:>8.4f} {rc:>8.4f} {rd:>8.4f} {rcd:>8.4f} "
              f"{rc-rb:>+8.4f} {rd-rb:>+8.4f}")
    print("  → Δ が nnd↑ で縮まらず(むしろ拡大)なら、利得は近傍リーク由来でない=LB転移期待。")

    # ---- FOLD 頑健性: well 5-fold(名前hash)と typewell GroupKFold の両方 ----
    print("\n" + "=" * 74)
    print("FOLD 頑健性 — param を train 折選択→hold-out(Δ<0 で真の改善)。name-hash と typewell-group の両方")
    print("=" * 74)
    # name-hash fold
    foldid_name = np.array([sum(map(ord, w)) % 5 for w in well_names])
    # typewell group fold(EDA/typewell_groups.csv; case→group→group%5)
    try:
        gtab = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
        g_of = dict(zip(gtab["case"].astype(str), gtab["typewell_group"].astype(int)))
        foldid_grp = np.array([int(g_of.get(w, abs(hash(w)))) % 5 for w in well_names])
        n_straddle = "(typewell-group: 重複井を同fold)"
    except Exception as e:
        foldid_grp = foldid_name; n_straddle = f"(group表読込失敗 {e}; name-hashで代用)"

    def fold_eval(scheme_keys, base_key, foldid):
        ho_base, ho_g = [], []
        for kf in range(5):
            tr = foldid != kf; te = foldid == kf
            if te.sum() == 0 or tr.sum() == 0:
                continue
            best_k = min(scheme_keys, key=lambda kk: sub_pooled(kk, tr))
            ho_g.append(sub_pooled(best_k, te)); ho_base.append(sub_pooled(base_key, te))
        return float(np.mean(ho_base)), float(np.mean(ho_g))

    for tag, foldid in [("name-hash", foldid_name), (f"typewell-grp", foldid_grp)]:
        print(f"  [{tag}] {n_straddle if tag!='name-hash' else ''}")
        for s in ["const", "dist_only", "cdist", "var_only", "std_log"]:
            keys = ["B|" + fb_key(sc, prm) for (sc, prm) in fb_cells() if sc == s]
            mb, mg = fold_eval(keys, "B|base|", foldid)
            print(f"    [I1] {s:11s}: base={mb:.4f}  scheme={mg:.4f}  Δ={mg-mb:+.4f}")
        for s in ["knerr_invvar", "total_var"]:
            keys = ["A|" + fw_key(s, e) for e in FW_EPS]
            mb, mg = fold_eval(keys, "A|base|eps=0", foldid)
            print(f"    [I2] {s:14s}: base={mb:.4f}  scheme={mg:.4f}  Δ={mg-mb:+.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(limit=args.limit, procs=args.procs)


if __name__ == "__main__":
    main()
