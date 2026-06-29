"""
ROGII - Wellbore Geology Prediction
exp161 — offset-UK の「上限確認」: exp117(group-aware 近傍 augment)+ exp047(test-peer 既知ゾーン増強)を合体

依頼(ユーザ): 現状の offset-UK(クリギング)系の上限を確認したい。CV/LB で最良は exp117
(距離K=4近傍 + 同 typewell-group 最近傍を1本『追加』)。さらに exp047 で test の PS 以前の既知点を
参照に足すと LB が向上する(geomatch + augment + 距離ゲート)。両者は exp029 から分岐した兄弟で
**加法的に組合せ可能**(exp117/exp047 README/メモ)。これを合体し honest CV と提出 NB を作る。

ベース = exp029_offset_uk_k4.py(K=4 UK, 凍結 partA_variogram.json, damp/cap/blend 据え置き)。
追加レバー(独立に on/off 可能, 既定はデプロイ形):
  [group]  : 距離K=4 train 近傍に「同 typewell-group の最近傍 train を n_aug 本『追加』」(exp117 augment)。
             距離選択は不変の錨、追加のみ。同group最近傍が既に top-K 内なら追加ゼロ(=exp029)。
  [peer]   : バッチ内の井を「test peer」として PS まで既知ゾーンの点を別枠で『追加』(exp047)。
             geomatch(typewell GR 厳密部分列で donor の b_f 復元)+ 距離ゲート(K番目train近傍×gate_mult)。
             oracle(train FORMS 直読)は情報上限(test不可)= 上限確認用。

CV(CLAUDE.md 鉄則: 採否は必ず全773フル):
  scheme=none    : 全773 LOO(peer 無し)。group の honest CV を測る最も信頼できる物差し。
                    検算 parity: group=0 → 10.6414(exp029) / flat 15.9099 / group=1 → 10.6217(exp117)。
  scheme=spatial : KMeans k16 で「test が train 疎域にクラスタ」シナリオ。peer の利得を測る(exp047 と同型)。
  scheme=random  : 同サイズランダムで「test が train に散在」シナリオ。peer の無害性確認。
  ※ exp047 の教訓: spatial CV は変分×peer 相互作用の信頼できる物差しでない(CV≫LB)。peer の採否は
    最終的に LB(exp161 提出 NB)で確認する。本ハーネスは「上限の見積もり」と「group の honest CV」用。

実装は exp047_peer_aug.py(バッチCV + geomatch)に exp117 の group augment を加えたもの。
group augment は train 候補(非peer)に限定して追加し、peer ゲートとは直交。

使い方:
  PY=EXP/exp008/.venv/bin/python
  $PY EXP/exp161/exp161_combined.py --matrix --procs 8        # 全 config 一括(parity 含む)→ matrix_results.csv
  $PY EXP/exp161/exp161_combined.py --scheme none --group 0 --peer none --procs 8   # 単発(parity 10.6414)
詳細: EXP/exp161/README.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = HERE.parents[1]
INPUT = ROOT / "input"
EXP029 = ROOT / "EXP" / "exp029"

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ---- exp029 ハイパーパラメータ(完全据え置き) ----
K = 4
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6
# ---- exp117 group augment ----
N_AUG = 1          # 同group最近傍を何本追加するか(exp117 最良 = augment_k4_a1)
# ---- exp047 peer augment(deploy形) ----
GATE_MULT = 0.5    # 距離ゲート(K番目 train 近傍距離 × この倍率より近い peer のみ採用)
K_PEER = 4         # peer の最大採用井数(ゲート前の距離順)


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# =============================================================================
# クリギング核(exp029 から逐語コピー)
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


def krige_uk(Xs, Ys, vs, Xt, Yt, vgm, ridge=RIDGE):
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
    p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n] = G + ridge * np.eye(n)
    A[:n, n:] = F; A[n:, :n] = F.T
    f0 = np.c_[np.ones(M), Xt - cx, Yt - cy].T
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
    if not jp.exists():
        jp = EXP029 / "partA_variogram.json"
    d = json.loads(jp.read_text())
    return {c: d["forms"][c]["resid_fit"] for c in FORMS}


def load_groups():
    g = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    return {k: int(v) for k, v in g.to_dict().items()}


# =============================================================================
# train 参照点群(exp029 から逐語コピー)
# =============================================================================
def build_reference(files, grp_map=None):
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
    if grp_map is not None:
        ref["grp"] = ref.index.map(lambda w: grp_map.get(w, -1))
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
# 1坑井の予測 — exp029 機構 + group augment(exp117)+ peer augment(exp047)
#   peer_set 空 & use_group=False → exp029 と数値同一
#   peer_set 空 & use_group=True  → exp117 augment_k4_a{n_aug} と数値同一
# =============================================================================
def predict_well(df, w, ref, cloud, vgm, k=K, blend_l=BLEND_L,
                 peer_set=frozenset(), gate_mult=GATE_MULT, k_peer=K_PEER,
                 use_group=False, tg=-1, n_aug=N_AUG):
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
    names = oth.index.values
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)

    # ---- train / peer 分割 ----
    if peer_set:
        isp = np.fromiter((ww in peer_set for ww in names), bool, len(names))
    else:
        isp = np.zeros(len(names), bool)
    idx_t = np.where(~isp)[0]
    idx_p = np.where(isp)[0]

    # ---- train 近傍選択: 距離K=4(不変の錨) + 同group最近傍 n_aug 本『追加』(exp117) ----
    ord_t = idx_t[np.argsort(d[idx_t])[:k]]
    nbw_t_list = list(ord_t)
    n_grp_added = 0
    if use_group and tg is not None and tg >= 0 and len(idx_t):
        same_t = idx_t[oth.grp.values[idx_t] == tg]          # 同group の train 候補
        same_t = same_t[np.argsort(d[same_t])]               # 距離順
        for ix in same_t[:n_aug]:                            # exp117 と同一: 最近傍 n_aug 本のみ検討
            if int(ix) not in nbw_t_list:
                nbw_t_list.append(int(ix))
                n_grp_added += 1
    nbw_t = set(names[nbw_t_list])

    # ---- peer 近傍選択: 別枠 + 距離ゲート(exp047 augment 政策) ----
    diag = {"n_peer_gated": 0, "n_grp_added": n_grp_added,
            "d_nn_train": np.nan, "d_nn_peer": np.nan}
    nbw_p = set()
    if len(idx_p):
        d_gate = (d[ord_t].max() * gate_mult) if len(ord_t) else 0.0
        ord_p = idx_p[np.argsort(d[idx_p])[:k_peer]]
        ord_p = ord_p[d[ord_p] <= d_gate]
        nbw_p = set(names[ord_p])
        diag["n_peer_gated"] = len(nbw_p)
        diag["d_nn_train"] = float(d[idx_t].min()) if len(idx_t) else np.nan
        diag["d_nn_peer"] = float(d[idx_p].min()) if len(idx_p) else np.nan

    # ---- 点群選択(train 錨 + peer は別キャップで追加) ----
    mask_t = np.fromiter((ww in nbw_t for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask_t)[0])
    if nbw_p:
        mask_p = np.fromiter((ww in nbw_p for ww in cloud["W"]), bool, len(cloud["W"]))
        sel = np.concatenate([sel, _cap_idx(np.where(mask_p)[0])])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn, diag

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))

    if not preds:
        return np.full(len(df), anchor), anchor, kn, diag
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
    return pred, anchor, kn, diag


# =============================================================================
# geomatch(exp047 から逐語コピー)— typewell GR 厳密部分列で donor の b_f 復元
# =============================================================================
def precompute_geomatch_assets(files):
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
    for dn in donors:
        tvt_d, gr_d = twgr[dn]
        bd = gr_d.tobytes()
        for i0, pb in probes:
            pos = bd.find(pb)
            while pos >= 0 and pos % 8 != 0:
                pos = bd.find(pb, pos + 1)
            if pos < 0:
                continue
            k = pos // 8
            lo = min(i0, k); ln = min(len(gr_p) - i0, len(gr_d) - k)
            if not np.array_equal(gr_p[i0 - lo:i0 + ln], gr_d[k - lo:k + ln]):
                continue
            return dn, float(tvt_p[i0] - tvt_d[k])
    return None, None


# =============================================================================
# peer 参照(バッチ内の井を test peer 扱い)— exp047 から(geomatch / oracle)
# =============================================================================
def build_peer_reference(batch_files, peer_mode, ref_nb, assets=None):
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
        elif peer_mode == "geomatch":
            bvec, twgr = assets
            n_total += 1
            dd = np.hypot(ref_nb.mx.values - mx, ref_nb.my.values - my)
            donors = ref_nb.index.values[np.argsort(dd)]
            dnr, delta = match_typewell(w, donors, twgr)
            if dnr is None:
                continue
            n_match += 1
            v = (ds.TVT_input.values + ds.Z.values).astype(float)
            vals = {}
            for c in FORMS:
                bc = bvec[dnr].get(c, np.nan)
                vals[c] = (v - (bc + delta)) if np.isfinite(bc) else np.full(len(ds), np.nan)
        else:
            raise ValueError(peer_mode)
        rec = {"w": w, "mx": mx, "my": my, "grp": -1}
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


def make_batch_structures(batch_files, batch_wells, peer_mode, ref_full, cloud_full,
                          assets=None):
    inb = np.isin(cloud_full["W"], batch_wells)
    cloud_nb = {kk: vv[~inb] for kk, vv in cloud_full.items()}
    ref_nb = ref_full.drop(index=[w for w in batch_wells if w in ref_full.index])
    if peer_mode == "none":
        return ref_nb, cloud_nb
    peer_ref, peer_cloud = build_peer_reference(batch_files, peer_mode, ref_nb, assets=assets)
    if peer_ref is None:
        return ref_nb, cloud_nb
    ref_b = pd.concat([ref_nb, peer_ref])
    cloud_b = {kk: np.concatenate([cloud_nb[kk], peer_cloud[kk]]) for kk in cloud_nb}
    return ref_b, cloud_b


# =============================================================================
# バッチ分割(exp047 から逐語コピー)
# =============================================================================
def kmeans_xy(P, k, seed=0, iters=200):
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
# CV ワーカー
# =============================================================================
_G = {}


def _init(ref, cloud, vgm, peer_set, grp_map, use_group, gate_mult):
    _G["ref"], _G["cloud"], _G["vgm"], _G["peers"] = ref, cloud, vgm, peer_set
    _G["grp_map"], _G["use_group"], _G["gate"] = grp_map, use_group, gate_mult


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    tg = _G["grp_map"].get(w, -1)
    out = predict_well(df, w, _G["ref"], _G["cloud"], _G["vgm"],
                       peer_set=_G["peers"], gate_mult=_G["gate"],
                       use_group=_G["use_group"], tg=tg)
    if out is None:
        return None
    pred, anchor, kn, diag = out
    ev = ~kn
    return {"w": w, "rmse": rmse(pred[ev], df.TVT.values[ev]),
            "pred": pred[ev], "true": df.TVT.values[ev], "anchor": anchor,
            "n_eval": int(ev.sum()), **diag}


def run_cv(files, scheme, peer_mode, use_group, n_batches, procs, seed=0,
           gate_mult=GATE_MULT, grp_map=None, ref_full=None, cloud_full=None,
           vgm=None, assets=None, verbose=True):
    if grp_map is None:
        grp_map = load_groups()
    if ref_full is None:
        ref_full, cloud_full = build_reference(files, grp_map=grp_map)
    if vgm is None:
        vgm = load_variograms()
    if peer_mode == "geomatch" and assets is None:
        assets = precompute_geomatch_assets(files)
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
            ref_b, cloud_b, peer_set = ref_full, cloud_full, frozenset()
        else:
            ref_b, cloud_b = make_batch_structures(
                bfiles, bwells, peer_mode, ref_full, cloud_full, assets=assets)
            peer_set = frozenset(bwells) if peer_mode != "none" else frozenset()
        if verbose:
            print(f"  [batch {b}] wells={len(bfiles)} ref={len(ref_b)} "
                  f"cloud_pts={len(cloud_b['X'])} peers={len(peer_set)}", flush=True)
        if procs and procs > 1:
            from multiprocessing import Pool
            with Pool(procs, initializer=_init,
                      initargs=(ref_b, cloud_b, vgm, peer_set, grp_map,
                                use_group, gate_mult)) as pool:
                rs = [r for r in pool.imap_unordered(_work, bfiles, chunksize=2) if r]
        else:
            _init(ref_b, cloud_b, vgm, peer_set, grp_map, use_group, gate_mult)
            rs = [r for r in (_work(f) for f in bfiles) if r]
        for r in rs:
            r["batch"] = b
        results.extend(rs)

    pp = np.concatenate([r["pred"] for r in results])
    pt = np.concatenate([r["true"] for r in results])
    fp = np.concatenate([np.full(r["n_eval"], r["anchor"]) for r in results])
    res = {
        "scheme": scheme, "peer": peer_mode, "group": int(use_group),
        "n_wells": len(results), "eval_points": int(pt.size),
        "pooled": rmse(pp, pt), "flat": rmse(fp, pt),
        "per_well_median": float(np.median([r["rmse"] for r in results])),
        "wells_with_peer": int(sum(1 for r in results if r["n_peer_gated"] > 0)),
        "wells_with_grp_aug": int(sum(1 for r in results if r["n_grp_added"] > 0)),
    }
    perwell = pd.DataFrame([{kk: r[kk] for kk in
                             ("w", "batch", "rmse", "anchor", "n_eval",
                              "n_peer_gated", "n_grp_added", "d_nn_train", "d_nn_peer")}
                            for r in results])
    return res, perwell


# =============================================================================
# main
# =============================================================================
def _matrix_configs():
    """上限確認のための config 群。
    none(全773 LOO)で group の honest CV(parity 含む)、spatial/random で peer を測る。"""
    cfgs = []
    # --- parity / group の honest CV(全773 LOO) ---
    cfgs.append(dict(scheme="none", peer="none", group=0))     # = exp029 10.6414
    cfgs.append(dict(scheme="none", peer="none", group=1))     # = exp117 10.6217
    # --- spatial(クラスタ): peer の利得を測る ---
    for grp in (0, 1):
        cfgs.append(dict(scheme="spatial", peer="none", group=grp))      # C0
        cfgs.append(dict(scheme="spatial", peer="geomatch", group=grp))  # deploy peer
        cfgs.append(dict(scheme="spatial", peer="oracle", group=grp))    # 情報上限
    # --- random(散在): peer の無害性確認 ---
    for grp in (0, 1):
        cfgs.append(dict(scheme="random", peer="none", group=grp))
        cfgs.append(dict(scheme="random", peer="geomatch", group=grp))
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", action="store_true", help="全 config を一括実行")
    ap.add_argument("--scheme", choices=["none", "spatial", "random"], default="none")
    ap.add_argument("--peer", choices=["none", "geomatch", "oracle"], default="none")
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--n-batches", type=int, default=16)
    ap.add_argument("--gate-mult", type=float, default=GATE_MULT)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "matrix_results.csv"))
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if args.limit:
        files = files[:args.limit]
    print(f"[exp161] wells={len(files)}", flush=True)

    # 共有資産は一度だけ構築(matrix の高速化)
    grp_map = load_groups()
    ref_full, cloud_full = build_reference(files, grp_map=grp_map)
    vgm = load_variograms()
    n_ungrp = int((ref_full.grp == -1).sum())
    print(f"[BUILD] groups={ref_full.grp.nunique()} ungrouped={n_ungrp}  vgm=loaded", flush=True)
    assets = precompute_geomatch_assets(files)  # geomatch 用(none/oracle では未使用)

    configs = _matrix_configs() if args.matrix else [
        dict(scheme=args.scheme, peer=args.peer, group=args.group)]

    rows = []
    for i, cfg in enumerate(configs):
        t0 = time.time()
        res, perwell = run_cv(
            files, cfg["scheme"], cfg["peer"], bool(cfg["group"]),
            args.n_batches, args.procs, seed=args.seed, gate_mult=args.gate_mult,
            grp_map=grp_map, ref_full=ref_full, cloud_full=cloud_full,
            vgm=vgm, assets=(assets if cfg["peer"] == "geomatch" else None),
            verbose=(not args.matrix))
        dt = time.time() - t0
        rows.append({**res, "sec": round(dt, 1)})
        tag = f"{cfg['scheme']}/peer={cfg['peer']}/grp={cfg['group']}"
        print(f"[{i+1}/{len(configs)}] {tag:34s} pooled={res['pooled']:.4f}  "
              f"flat={res['flat']:.4f}  peerW={res['wells_with_peer']}  "
              f"grpW={res['wells_with_grp_aug']}  ({dt:.0f}s)", flush=True)
        perwell.to_csv(HERE / f"perwell_{cfg['scheme']}_{cfg['peer']}_g{cfg['group']}.csv",
                       index=False)
        pd.DataFrame(rows).to_csv(args.out, index=False)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print("\n=== summary ===", flush=True)
    print(out[["scheme", "peer", "group", "pooled", "flat",
               "wells_with_peer", "wells_with_grp_aug"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


if __name__ == "__main__":
    main()
