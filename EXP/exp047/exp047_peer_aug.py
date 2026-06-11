"""
ROGII - Wellbore Geology Prediction
exp047: test-peer 既知ゾーン増強 — test井同士を互いのオフセット井にする

提出時の参照点群は train 773井のみ(exp029 run_submit)だが、hidden test 各井には PS点までの
既知 TVT_input が与えられ、code competition なので全 test 井を同時に読める。
→「test井Aの既知ゾーン」を「test井Bの参照点群」に加える(ターゲット不使用=リークフリー)。

test には地層面6列(ANCC..BUDA)も typewell Geology も無いため、2形態で検証:
  oracle    : peer の train FORMS 列をそのまま使う(情報上限・test では不可) — キルテスト用
  levelfree : v = TVT_input + Z は各地層面と井ごとの定数 b_f しか違わない(TVT=−Z+form_f+b_f)。
              定数を train-only UK 面への median offset で自己校正して除去(test 実行可能, Route A)。

検証 = 擬似testバッチCV: 773井をバッチ分割(spatial KMeans k=16 / random 同サイズ)し、
バッチ内の井を「test井」扱い → 参照 = バッチ外フル軌跡 ± バッチ内ピア既知ゾーン。
予測機構は exp029_offset_uk_k4.py と完全同一(K=4, UK, 凍結 partA_variogram.json, damp/cap/blend 据え置き)。
peer は K=4 近傍選択で train 井と対等に競合させる(別枠追加で有効Kを変えない)。

使い方:
  python EXP/exp047/exp047_peer_aug.py --scheme none --procs 9                      # R0 パリティ(期待 10.641)
  python EXP/exp047/exp047_peer_aug.py --scheme spatial --peer oracle --procs 9     # C1 キルテスト
  python EXP/exp047/exp047_peer_aug.py --scheme spatial --peer levelfree --procs 9  # C2 Route A
詳細: EXP/exp047/README.md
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

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = HERE.parents[1]
INPUT = ROOT / "input"

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ---- exp029 ハイパーパラメータ(完全据え置き) ----
K = 4
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# クリギング核(EXP/exp029/exp029_offset_uk_k4.py から逐語コピー)
# =============================================================================
def vgm_exp(h, c0, c, a):
    h = np.asarray(h, float)
    g = c0 + c * (1.0 - np.exp(-h / max(a, 1e-9)))
    return np.where(h <= 0, 0.0, g)


def vgm_sph(h, c0, c, a):
    h = np.asarray(h, float)
    a = max(a, 1e-9)
    hr = np.clip(h / a, 0.0, 1.0)
    g = c0 + c * (1.5 * hr - 0.5 * hr ** 3)
    g = np.where(h >= a, c0 + c, g)
    return np.where(h <= 0, 0.0, g)


MODELS = {"exp": vgm_exp, "sph": vgm_sph}


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE, bias_groups=None):
    """Universal Kriging(1次トレンド f=[1,X,Y])。targets 全点を一括ソルブ。
    bias_groups(>0 の点に井別ダミー列)を与えると、その井の重みは和ゼロを強制され
    レベル情報が遮断・形状/勾配情報だけが伝わる(peer の未知バイアス b_f を吸収)。"""
    Xs = np.asarray(Xs, float); Ys = np.asarray(Ys, float); vs = np.asarray(vs, float)
    Xt = np.asarray(Xt, float); Yt = np.asarray(Yt, float)
    n = len(Xs); M = len(Xt)
    f = MODELS[vgm["model"]]
    Hdd = np.hypot(Xs[:, None] - Xs[None, :], Ys[:, None] - Ys[None, :])
    G = f(Hdd, vgm["c0"], vgm["c"], vgm["a"])
    np.fill_diagonal(G, 0.0)
    Hdt = np.hypot(Xs[:, None] - Xt[None, :], Ys[:, None] - Yt[None, :])
    g0 = f(Hdt, vgm["c0"], vgm["c"], vgm["a"])
    cx, cy = Xs.mean(), Ys.mean()
    F = np.c_[np.ones(n), Xs - cx, Ys - cy]
    if bias_groups is not None:
        bg = np.asarray(bias_groups)
        ids = np.unique(bg[bg > 0])
        if len(ids):
            F = np.c_[F, (bg[:, None] == ids[None, :]).astype(float)]
    p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
    if p > 3:
        f0 = np.vstack([f0, np.zeros((p - 3, M))])
    rhs = np.zeros((n + p, M))
    rhs[:n, :] = g0
    rhs[n:, :] = f0
    try:
        lu, piv = lu_factor(A, check_finite=False)
        sol = lu_solve((lu, piv), rhs, check_finite=False)
    except Exception:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    lam = sol[:n, :]
    return (lam * vs[:, None]).sum(0)


def load_variograms():
    jp = HERE / "partA_variogram.json"
    d = json.loads(jp.read_text())
    return {c: d["forms"][c]["resid_fit"] for c in FORMS}


# =============================================================================
# train 参照点群(exp029 から逐語コピー)
# =============================================================================
def build_reference(files):
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]
        n = len(ds)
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
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


# =============================================================================
# 1坑井の予測(peer_set 空なら exp029 と数値同一; 近傍井リストを追加で返すのみ)
#   policy="compete": peer も train と同じ K 枠で距離競合(v1; spatialで押し出し害を実証)
#   policy="augment": train K 枠は本番同様 train のみで選び(トレンドの錨)、
#                     peer は別枠 k_peer + 別キャップで点を追加(押し出し禁止)
# =============================================================================
def predict_well(df, w, ref, cloud, vgm, k=K, blend_l=BLEND_L,
                 peer_set=frozenset(), policy="compete", k_peer=K,
                 peer_bias=False, gate_mult=1.0):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values

    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    if policy == "augment" and peer_set:
        isp = np.fromiter((ww in peer_set for ww in oth.index.values), bool, len(oth))
        idx_t = np.where(~isp)[0]; idx_p = np.where(isp)[0]
        ord_t = idx_t[np.argsort(d[idx_t])[:k]]
        nbw_t = set(oth.index.values[ord_t])
        # 距離ゲート: K番目の train 近傍より近い peer だけ追加(配置に自己適応)
        d_gate = (d[ord_t].max() * gate_mult) if len(ord_t) else 0.0
        ord_p = idx_p[np.argsort(d[idx_p])[:k_peer]]
        ord_p = ord_p[d[ord_p] <= d_gate]
        nbw_p = set(oth.index.values[ord_p])
        mask_t = np.fromiter((ww in nbw_t for ww in cloud["W"]), bool, len(cloud["W"]))
        sel_t = _cap_idx(np.where(mask_t)[0])
        if nbw_p:
            mask_p = np.fromiter((ww in nbw_p for ww in cloud["W"]), bool, len(cloud["W"]))
            sel_p = _cap_idx(np.where(mask_p)[0])
            sel = np.concatenate([sel_t, sel_p])
        else:
            sel = sel_t
        nbw = nbw_t | nbw_p
    else:
        nbw = set(oth.index.values[np.argsort(d)[:k]])
        mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
        sel = _cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn, nbw

    # vraw: peer 点に井別バイアス・ダミー(レベル遮断, 形状のみ伝達)
    groups = None
    if peer_bias and peer_set:
        selW = cloud["W"][sel]
        groups = np.zeros(len(sel), int)
        gmap = {}
        for i, ww in enumerate(selW):
            if ww in peer_set:
                groups[i] = gmap.setdefault(ww, len(gmap) + 1)

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c],
                            bias_groups=(groups[m] if groups is not None else None))
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))

    if not preds:
        return np.full(len(df), anchor), anchor, kn, nbw
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)

    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn, nbw


# =============================================================================
# Route B (geomatch): typewell GR 厳密部分列マッチで b_f を復元
#   恒等式 form_f = TVT + Z − b_f(std<0.007ft で検証済), b_f = typewell Geology の
#   地層f上端TVT。typewell は「深度窓+datumシフト」偽装の重複(698/752グループが
#   他の厳密部分列)なので、GR float64 バイト列の厳密検索で donor(train井)と
#   シフトΔを同定し b_f(peer) = b_f(donor) + Δ で移送する。test 実行可能
#   (test typewell は TVT,GR を持つ / b_f は donor の train FORMS 列から)。
# =============================================================================
def precompute_geomatch_assets(files):
    """全井の b_f ベクトル(median(TVT+Z−form_f))と typewell (TVT,GR) を前計算。"""
    bvec, twgr = {}, {}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["TVT", "Z"] + FORMS)
        b = {}
        for c in FORMS:
            r = df.TVT.values + df.Z.values - df[c].values
            r = r[np.isfinite(r)]
            b[c] = float(np.median(r)) if len(r) else np.nan
        bvec[w] = b
        tw = pd.read_csv(Path(f).parent / f"{w}__typewell.csv", usecols=["TVT", "GR"])
        twgr[w] = (tw.TVT.values.astype(float), tw.GR.values.astype(float))
    return bvec, twgr


def match_typewell(w, donors, twgr, n_probes=5, probe_len=200):
    """peer w の typewell GR を donor 群から厳密部分列検索。
    返り値 (donor, Δ): tvt_w[i] と tvt_d[k] が同一物理深度 → Δ = tvt_w[i]−tvt_d[k]。"""
    tvt_p, gr_p = twgr[w]
    n = len(gr_p)
    pl = min(probe_len, n)
    pos_list = np.unique(np.linspace(0, n - pl, n_probes).astype(int))
    probes = []
    for i0 in pos_list:
        pr = gr_p[i0:i0 + pl]
        if np.std(pr) > 1e-6:
            probes.append((int(i0), pr.tobytes()))
    if not probes:
        return None, None
    for d in donors:
        tvt_d, gr_d = twgr[d]
        bd = gr_d.tobytes()
        for i0, pb in probes:
            pos = bd.find(pb)
            while pos >= 0 and pos % 8 != 0:
                pos = bd.find(pb, pos + 1)
            if pos < 0:
                continue
            k = pos // 8
            # 検証: 重なり全域が厳密一致するか
            lo = min(i0, k); ln = min(len(gr_p) - i0, len(gr_d) - k)
            if not np.array_equal(gr_p[i0 - lo:i0 + ln], gr_d[k - lo:k + ln]):
                continue
            return d, float(tvt_p[i0] - tvt_d[k])
    return None, None


# =============================================================================
# peer 増強: バッチ内の井を「test peer」として既知ゾーンのみの参照を作る
# =============================================================================
def levelfree_peer_values(ds_kn, mx, my, ref_nb, cloud_nb, vgm):
    """Route A: v=TVT_input+Z を、peer 自身の K 近傍(非バッチ=train相当)UK 面への
    median offset で自己校正(定数 b_f を除去)。返り値: {form: 校正済み値 or NaN}。"""
    v = ds_kn.TVT_input.values + ds_kn.Z.values
    d = np.hypot(ref_nb.mx.values - mx, ref_nb.my.values - my)
    nbw = set(ref_nb.index.values[np.argsort(d)[:K]])
    mask = np.fromiter((ww in nbw for ww in cloud_nb["W"]), bool, len(cloud_nb["W"]))
    sel = _cap_idx(np.where(mask)[0])
    nX = cloud_nb["X"][sel]; nY = cloud_nb["Y"][sel]
    out = {}
    for c in FORMS:
        fv = cloud_nb[c][sel]
        m = np.isfinite(fv)
        if len(nX) < MIN_NB_PTS or m.sum() < MIN_NB_PTS:
            out[c] = np.full(len(ds_kn), np.nan)
            continue
        pred = krige_uk(nX[m], nY[m], fv[m], ds_kn.X.values, ds_kn.Y.values, vgm[c])
        b = np.median(v - pred)
        out[c] = v - b
    return out


def build_peer_reference(batch_files, peer_mode, ref_nb, cloud_nb, vgm, assets=None):
    """バッチ内ピアの既知ゾーン参照(ref行 + cloud点)を作る。
    test で利用可能な情報のみで構成(oracle モードを除く):
      mx,my = フル軌跡 median(test も X,Y はフルで与えられる)
      点     = TVT_input が notna の行のみ(::STEP 間引き)
    """
    recs = []
    pX, pY, pW = [], [], []
    pF = {c: [] for c in FORMS}
    n_match = n_total = 0
    for f in batch_files:
        w = os.path.basename(f).split("__")[0]
        cols = ["X", "Y", "Z", "TVT_input"] + (FORMS if peer_mode == "oracle" else [])
        df = pd.read_csv(f, usecols=cols)
        mx, my = df.X.median(), df.Y.median()
        dkn = df[df.TVT_input.notna()]
        ds = dkn.iloc[::STEP]
        if len(ds) < 2:
            continue
        if peer_mode == "oracle":
            vals = {c: ds[c].values.astype(float) for c in FORMS}
        elif peer_mode == "levelfree":
            vals = levelfree_peer_values(ds, mx, my, ref_nb, cloud_nb, vgm)
        elif peer_mode == "vraw":
            # 生 v=TVT_input+Z(=form_f+b_f)。b_f は UK 側の井別ダミーが吸収する
            v = (ds.TVT_input.values + ds.Z.values).astype(float)
            vals = {c: v for c in FORMS}
        elif peer_mode == "geomatch":
            bvec, twgr = assets
            n_total += 1
            # donor 候補 = 非バッチ井を peer への空間距離順(テッセレーションで近傍同型井が多い)
            dd = np.hypot(ref_nb.mx.values - mx, ref_nb.my.values - my)
            donors = ref_nb.index.values[np.argsort(dd)]
            dnr, delta = match_typewell(w, donors, twgr)
            if dnr is None:
                continue  # typewell の donor が見つからない peer は不採用
            n_match += 1
            v = (ds.TVT_input.values + ds.Z.values).astype(float)
            vals = {}
            for c in FORMS:
                bc = bvec[dnr].get(c, np.nan)
                vals[c] = (v - (bc + delta)) if np.isfinite(bc) else np.full(len(ds), np.nan)
        else:
            raise ValueError(peer_mode)
        rec = {"w": w, "mx": mx, "my": my}
        for c in FORMS:
            rec[c] = float(np.nanmedian(vals[c])) if np.isfinite(vals[c]).any() else np.nan
        recs.append(rec)
        n = len(ds)
        pX.append(ds.X.values); pY.append(ds.Y.values); pW.append(np.array([w] * n))
        for c in FORMS:
            pF[c].append(vals[c])
    if peer_mode == "geomatch" and n_total:
        print(f"    [geomatch] donor一致 {n_match}/{n_total} peers", flush=True)
    if not recs:
        return None, None
    peer_ref = pd.DataFrame(recs).set_index("w")
    peer_cloud = {"X": np.concatenate(pX), "Y": np.concatenate(pY), "W": np.concatenate(pW)}
    for c in FORMS:
        peer_cloud[c] = np.concatenate(pF[c])
    return peer_ref, peer_cloud


def make_batch_structures(batch_files, batch_wells, peer_mode, ref_full, cloud_full, vgm,
                          assets=None):
    """バッチ B 用の (ref, cloud): 非バッチ井=フル軌跡, バッチ井=peer 既知ゾーン(モード依存)。"""
    inb = np.isin(cloud_full["W"], batch_wells)
    cloud_nb = {kk: vv[~inb] for kk, vv in cloud_full.items()}
    ref_nb = ref_full.drop(index=[w for w in batch_wells if w in ref_full.index])
    if peer_mode == "none":
        return ref_nb, cloud_nb
    peer_ref, peer_cloud = build_peer_reference(batch_files, peer_mode, ref_nb, cloud_nb,
                                                vgm, assets=assets)
    if peer_ref is None:
        return ref_nb, cloud_nb
    ref_b = pd.concat([ref_nb, peer_ref])
    cloud_b = {kk: np.concatenate([cloud_nb[kk], peer_cloud[kk]]) for kk in cloud_nb}
    return ref_b, cloud_b


# =============================================================================
# バッチ分割
# =============================================================================
def kmeans_xy(P, k, seed=0, iters=200):
    """numpy 実装 KMeans(k-means++ 初期化, 決定的)。P: (n,2)。"""
    rng = np.random.default_rng(seed)
    cent = [P[rng.integers(len(P))]]
    for _ in range(k - 1):
        d2 = np.min(((P[:, None, :] - np.array(cent)[None]) ** 2).sum(-1), axis=1)
        cent.append(P[rng.choice(len(P), p=d2 / d2.sum())])
    C = np.array(cent)
    for _ in range(iters):
        lab = ((P[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.array([P[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return lab


def assign_batches(ref, scheme, n_batches, seed=0):
    wells = ref.index.values
    if scheme == "spatial":
        P = np.c_[ref.mx.values, ref.my.values]
        lab = kmeans_xy(P, n_batches, seed=seed)
    elif scheme == "random":
        rng = np.random.default_rng(seed)
        lab = rng.permutation(len(wells)) % n_batches
    else:
        raise ValueError(scheme)
    return {w: int(l) for w, l in zip(wells, lab)}


# =============================================================================
# CV ワーカー(バッチごとに Pool を張り直し, 構造体は initializer で配布)
# =============================================================================
_G = {}


def _init(ref, cloud, vgm, peer_set, policy="compete", peer_bias=False, gate_mult=1.0):
    _G["ref"], _G["cloud"], _G["vgm"], _G["peers"] = ref, cloud, vgm, peer_set
    _G["policy"], _G["peer_bias"], _G["gate"] = policy, peer_bias, gate_mult


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_well(df, w, _G["ref"], _G["cloud"], _G["vgm"],
                       peer_set=_G["peers"], policy=_G["policy"],
                       peer_bias=_G["peer_bias"], gate_mult=_G["gate"])
    if out is None:
        return None
    pred, anchor, kn, nbw = out
    ev = ~kn
    # 診断: 近傍内 peer 数 / 最近傍距離(train vs peer)
    tx, ty = df.X.median(), df.Y.median()
    oth = _G["ref"].drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    is_peer = np.fromiter((ww in _G["peers"] for ww in oth.index.values), bool, len(oth))
    d_nn_train = float(d[~is_peer].min()) if (~is_peer).any() else np.nan
    d_nn_peer = float(d[is_peer].min()) if is_peer.any() else np.nan
    n_peer_in_k = sum(1 for n in nbw if n in _G["peers"])
    return {
        "w": w, "rmse": rmse(pred[ev], df.TVT.values[ev]),
        "pred": pred[ev], "true": df.TVT.values[ev], "anchor": anchor,
        "n_eval": int(ev.sum()), "n_peer_in_k": n_peer_in_k,
        "d_nn_train": d_nn_train, "d_nn_peer": d_nn_peer,
    }


def run_batched_cv(files, scheme, peer_mode, n_batches, procs, seed=0,
                   policy="compete", gate_mult=1.0, verbose=True):
    peer_bias = (peer_mode == "vraw")
    ref_full, cloud_full = build_reference(files)
    vgm = load_variograms()
    assets = precompute_geomatch_assets(files) if peer_mode == "geomatch" else None
    f_by_w = {os.path.basename(f).split("__")[0]: f for f in files}

    if scheme == "none":
        groups = [(None, files)]
    else:
        b_of = assign_batches(ref_full, scheme, n_batches, seed=seed)
        groups = []
        for b in range(n_batches):
            bw = [w for w, l in b_of.items() if l == b]
            if bw:
                groups.append((b, [f_by_w[w] for w in bw]))

    results = []
    for b, bfiles in groups:
        bwells = [os.path.basename(f).split("__")[0] for f in bfiles]
        if scheme == "none":
            ref_b, cloud_b, peer_set = ref_full, cloud_full, set()
        else:
            pm = peer_mode if peer_mode != "none" else "none"
            ref_b, cloud_b = make_batch_structures(
                bfiles, bwells, pm, ref_full, cloud_full, vgm, assets=assets)
            peer_set = set(bwells) if pm != "none" else set()
        if verbose:
            print(f"[batch {b}] wells={len(bfiles)} ref={len(ref_b)} "
                  f"cloud_pts={len(cloud_b['X'])} peers={len(peer_set)}", flush=True)
        if procs and procs > 1:
            from multiprocessing import Pool
            with Pool(procs, initializer=_init,
                      initargs=(ref_b, cloud_b, vgm, peer_set, policy,
                                peer_bias, gate_mult)) as pool:
                rs = [r for r in pool.imap_unordered(_work, bfiles, chunksize=2) if r]
        else:
            _init(ref_b, cloud_b, vgm, peer_set, policy, peer_bias, gate_mult)
            rs = [r for r in (_work(f) for f in bfiles) if r]
        for r in rs:
            r["batch"] = b
        results.extend(rs)

    pp = np.concatenate([r["pred"] for r in results])
    pt = np.concatenate([r["true"] for r in results])
    fp = np.concatenate([np.full(r["n_eval"], r["anchor"]) for r in results])
    res = {
        "scheme": scheme, "peer": peer_mode, "policy": policy,
        "n_batches": (n_batches if scheme != "none" else 1),
        "n_wells": len(results), "eval_points": int(pt.size),
        "pooled_rmse": rmse(pp, pt), "pooled_rmse_flat": rmse(fp, pt),
        "per_well_median": float(np.median([r["rmse"] for r in results])),
        "wells_with_peer_in_k": int(sum(1 for r in results if r["n_peer_in_k"] > 0)),
    }
    perwell = pd.DataFrame([{k: r[k] for k in
                             ("w", "batch", "rmse", "anchor", "n_eval",
                              "n_peer_in_k", "d_nn_train", "d_nn_peer")} for r in results])
    return res, perwell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["none", "spatial", "random"], default="none")
    ap.add_argument("--peer", choices=["none", "oracle", "levelfree", "vraw", "geomatch"],
                    default="none")
    ap.add_argument("--n-batches", type=int, default=16)
    ap.add_argument("--policy", choices=["compete", "augment"], default="compete")
    ap.add_argument("--gate-mult", type=float, default=0.0,
                    help=">0 で距離ゲート有効(K番目train近傍距離×この倍率より近いpeerのみ追加)")
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gate = args.gate_mult if args.gate_mult > 0 else float("inf")

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[:args.limit]
    key = f"{args.scheme}_{args.peer}_b{args.n_batches}_s{args.seed}" \
        + ("_aug" if args.policy == "augment" else "") \
        + (f"_g{args.gate_mult:g}" if args.gate_mult > 0 else "") \
        + (f"_lim{args.limit}" if args.limit else "")
    print(f"[exp047] run={key} wells={len(files)}", flush=True)

    res, perwell = run_batched_cv(files, args.scheme, args.peer,
                                  args.n_batches, args.procs, seed=args.seed,
                                  policy=args.policy, gate_mult=gate)
    print(f"[exp047] pooled RMSE        = {res['pooled_rmse']:.4f}")
    print(f"[exp047] pooled RMSE (flat) = {res['pooled_rmse_flat']:.4f}")
    print(f"[exp047] per-well median    = {res['per_well_median']:.4f}")
    print(f"[exp047] wells w/ peer in K = {res['wells_with_peer_in_k']}/{res['n_wells']}")

    jp = HERE / "exp047_results.json"
    allres = json.loads(jp.read_text()) if jp.exists() else {}
    allres[key] = res
    jp.write_text(json.dumps(allres, indent=2, ensure_ascii=False))
    perwell.to_csv(HERE / f"exp047_perwell_{key}.csv", index=False)
    print(f"[exp047] saved -> exp047_results.json, exp047_perwell_{key}.csv")


if __name__ == "__main__":
    main()
