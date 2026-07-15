"""exp238: exp233 の M2(公開NB v2 幾何アーム, 局所線形+√pos+gate+committee, honest CV 9.3354)を
土台に、**純幾何 drift-integrator の改善案**を同一 honest ハーネスで素早く試すための
パラメトライズド・エンジン。

exp233 の設計を忠実に保ちつつ、以下のノブを config で切替えられるようにした:

  [field 側 = ドリフト場 D̂ の推定]  ※重い(場の再計算)。field_cfg でキャッシュ
    - kernel   : 'iso' | 'aniso'(THETA0 方向に回転し along-dip/along-strike で別帯域)
    - h        : ガウス帯域(iso)。aniso は (h_dip, h_strike)
    - ll_k     : 局所線形ドナー数
    - ll_alpha : slope ridge
    - robust   : None | huber(IRLS で外れドナー down-weight)
    - order    : 'linear' | 'quad'(局所2次で遠ドナーの曲率バイアス除去)

  [design 側 = κ 回帰の列]  ※軽い(同一 field で瞬時)。design_cfg
    - gate     : 'hard'(|proj|<t→flat) | 'soft'(なだらかな信頼度重み)
    - shrink   : √pos 収縮列のリスト(['sqrtpos'] / ['pos'] / ['sqrtpos','sqrtpos_far'] ...)
    - kbins    : 距離ビン境界 or 'smooth'(連続 κ(d))

honest CV の作法は exp233 と同一(ドナー場・ANCC面は対象井除外、κ は nested-LOO)。
baseline(field=iso/500, design=M2)で M2=9.3354 / persistence=15.9099 を厳密再現することを確認済。

使い方: exp238_run.py から import して config を渡す。
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = str(ROOT / "input")
OUTDIR = Path(__file__).resolve().parent
CACHE = OUTDIR / "cache"
CACHE.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 固定ハイパラ(exp233と同一)
THETA0 = 118.4
K = 16
GATE = 0.35
FIELD_MIN_PROJ = 0.3
ROT_MAX = 60.0
H_SURF = 1500.0
FUSED_LAM = 10.0
KNN_K = 15
KBINS_DEFAULT = [0.0, 750.0, 1500.0, 2500.0, 4000.0, 1e18]
REGIMES = [0.0, 1500.0]


# =============================================================================
#  well loading (exp233 と同一)
# =============================================================================
def load_well(fp, wi):
    w = pd.read_csv(fp, usecols=["X", "Y", "Z", "TVT", "TVT_input", "ANCC"])
    X, Y, Z = w["X"].to_numpy(), w["Y"].to_numpy(), w["Z"].to_numpy()
    ti, tvt = w["TVT_input"].to_numpy(), w["TVT"].to_numpy()
    s = int(np.where(np.isfinite(ti))[0].max())
    ndz = -np.diff(Z)[s:]
    n = len(ndz)

    edges = np.linspace(0, n, K + 1)
    segid = np.clip(np.searchsorted(edges[1:], np.arange(1, n + 1.0), side="left"), 0, K - 1)
    mid = np.empty((K, 2))
    proj = np.empty(K)
    azr = np.empty(K)
    for j in range(K):
        f0 = s + 1 + int(edges[j])
        f1 = min(s + 1 + max(int(edges[j + 1]) - 1, int(edges[j])), len(X) - 1)
        azr[j] = np.arctan2(Y[f1] - Y[f0], X[f1] - X[f0])
        mid[j] = ((X[f0] + X[f1]) / 2, (Y[f0] + Y[f1]) / 2)
        proj[j] = np.cos(azr[j] - np.radians(THETA0))

    U = np.cumsum(ndz)
    R0 = tvt[s + 1:] - tvt[s]
    t = np.arange(1, n + 1.0)
    phi = np.column_stack([np.clip(t - edges[j], 0, edges[j + 1] - edges[j]) for j in range(K)])

    c_raw = np.linalg.lstsq(phi, R0 - U, rcond=None)[0]
    D1 = np.diff(np.eye(K), axis=0)
    A = phi.T @ phi
    A_s = A + FUSED_LAM * np.mean(np.diag(A)) * (D1.T @ D1)
    c_sm = np.linalg.solve(A_s, phi.T @ (R0 - U))

    st = max(len(w) // 120, 1)
    sp = np.column_stack([X[::st], Y[::st], w["ANCC"].to_numpy()[::st],
                          np.full(len(X[::st]), wi, dtype=float)])
    sp = sp[np.isfinite(sp[:, 2])]

    assert np.isfinite(R0).all() and np.isfinite(c_raw).all() and np.isfinite(c_sm).all()
    return dict(wi=wi, s=s, n=n, ndz=ndz, U=U, R0=R0, segid=segid, mid=mid, proj=proj, azr=azr,
                c_raw=c_raw, c_sm=c_sm, anchor=ti[s], sp=sp,
                pos=np.sqrt((segid + 0.5) / K), pos_lin=(segid + 0.5) / K)


def build_fields(wells):
    rows, D_raw, D_sm = [], [], []
    for wd in wells:
        for j in range(K):
            if abs(wd["proj"][j]) > FIELD_MIN_PROJ:
                rows.append((wd["mid"][j, 0], wd["mid"][j, 1], wd["wi"]))
                D_raw.append(wd["c_raw"][j] / wd["proj"][j])
                D_sm.append(wd["c_sm"][j] / wd["proj"][j])
    P = np.array(rows)
    return P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(), np.array(D_raw), np.array(D_sm)


# =============================================================================
#  field estimation (parametrized) — 重い部分。field_cfg でキャッシュ
# =============================================================================
def _rot_uv(dx, dy, theta_deg):
    """回転: u=along-dip(THETA0 方向), v=along-strike(直交)。"""
    th = np.radians(theta_deg)
    c, s = np.cos(th), np.sin(th)
    u = c * dx + s * dy
    v = -s * dx + c * dy
    return u, v


def estimate_segment(fx, fy, fwi, D_raw, D_sm, own_wi, mid_j, R, fcfg):
    """1セグメント: kernel-mean D̂ / local-linear D̂(raw, sm) / donor dist。
    ドナーは対象井除外(leak-free)、buffered regime では euclid 距離 >= R のみ。"""
    kernel = fcfg.get("kernel", "iso")
    ll_k = fcfg.get("ll_k", 50)
    ll_alpha = fcfg.get("ll_alpha", 1.0)
    robust = fcfg.get("robust", None)
    order = fcfg.get("order", "linear")

    m = fwi != own_wi
    xs, ys = fx[m], fy[m]
    dr, ds = D_raw[m], D_sm[m]
    dxg = xs - mid_j[0]
    dyg = ys - mid_j[1]
    d2e = dxg ** 2 + dyg ** 2                       # euclid(binning/regime 用)
    if R > 0:
        keep = d2e >= R * R
        xs, ys, dr, ds, dxg, dyg, d2e = xs[keep], ys[keep], dr[keep], ds[keep], dxg[keep], dyg[keep], d2e[keep]

    # --- 選択・重みに使う距離(iso=euclid / aniso=回転メトリック) ---
    if kernel == "aniso":
        h_dip, h_str = fcfg.get("h_dip", 400.0), fcfg.get("h_strike", 900.0)
        u, v = _rot_uv(dxg, dyg, THETA0)
        d2m = (u / h_dip) ** 2 + (v / h_str) ** 2   # マハラノビス²(帯域込み)
        wfun = lambda idx: np.exp(np.maximum(-0.5 * d2m[idx], -700))
    else:
        h = fcfg.get("h", 500.0)
        d2m = d2e / (h * h)
        wfun = lambda idx: np.exp(np.maximum(-0.5 * d2m[idx], -700))

    order_idx = np.argsort(d2m)[:ll_k]
    de = np.sqrt(d2e[order_idx])                    # 選択ドナーの euclid 距離(昇順に近い)
    dd = float(np.median(np.sort(de)[:KNN_K]))      # donor dist = 15 最近傍 euclid の中央値

    # (a) kernel-mean(k=15, euclid 最近傍) … M1 / committee 用
    e_ord = np.argsort(d2e)[:KNN_K]
    if kernel == "aniso":
        w15 = np.exp(np.maximum(-0.5 * d2m[e_ord], -700))
    else:
        w15 = np.exp(np.maximum(-0.5 * d2m[e_ord], -700))
    Dh_knn = float(np.sum(w15 * dr[e_ord]) / np.sum(w15))

    # (b) local-linear(あるいは quad) ridge(k=ll_k) … raw / smoothed 2場
    w = wfun(order_idx)
    dx = dxg[order_idx] / 1000.0
    dy = dyg[order_idx] / 1000.0
    if order == "quad":
        Xd = np.column_stack([np.ones(len(order_idx)), dx, dy, dx * dx, dy * dy, dx * dy])
        pen = np.array([0.0, ll_alpha, ll_alpha, ll_alpha, ll_alpha, ll_alpha])
    else:
        Xd = np.column_stack([np.ones(len(order_idx)), dx, dy])
        pen = np.array([0.0, ll_alpha, ll_alpha])
    yy = np.column_stack([dr[order_idx], ds[order_idx]])

    def wls(wv):
        XtW = Xd * wv[:, None]
        A = XtW.T @ Xd + np.sum(wv) * np.diag(pen)
        B = XtW.T @ yy
        return np.linalg.solve(A, B)

    sol = wls(w)
    if robust == "huber":
        for _ in range(fcfg.get("robust_iter", 2)):
            resid = (Xd @ sol) - yy                 # (k,2)
            r = resid[:, 0]                         # raw 場の残差で重み付け
            sca = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            c = fcfg.get("huber_c", 1.5) * sca
            wr = np.where(np.abs(r) <= c, 1.0, c / (np.abs(r) + 1e-12))
            sol = wls(w * wr)

    return Dh_knn, float(sol[0, 0]), float(sol[0, 1]), dd


def compute_fields(wells, fcfg):
    """全井・全 regime の場推定。field_cfg でキャッシュ(重い部分)。"""
    key = hashlib.md5(json.dumps(fcfg, sort_keys=True).encode()).hexdigest()[:12]
    fp = CACHE / f"field_{key}.pkl"
    if fp.exists():
        with open(fp, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    fx, fy, fwi, D_raw, D_sm = build_fields(wells)
    print(f"[field {fcfg}] points={len(fx)}  computing...")
    FE = []
    for wd in wells:
        rec = {}
        for R in REGIMES:
            knn = np.empty(K); lr = np.empty(K); ls = np.empty(K); dd = np.empty(K)
            for j in range(K):
                knn[j], lr[j], ls[j], dd[j] = estimate_segment(
                    fx, fy, fwi, D_raw, D_sm, wd["wi"], wd["mid"][j], R, fcfg)
            rec[R] = dict(knn=knn, lr=lr, ls=ls, dd=dd)
        FE.append(rec)
        if (wd["wi"] + 1) % 200 == 0:
            print(f"    [{wd['wi']+1}/{len(wells)}] {time.time()-t0:.1f}s")
    with open(fp, "wb") as f:
        pickle.dump(FE, f)
    print(f"[field {key}] done {time.time()-t0:.1f}s -> cached")
    return FE


def theta_loc_field(wells, SP):
    key = "theta_loc"
    fp = CACHE / f"{key}.pkl"
    if fp.exists():
        with open(fp, "rb") as f:
            return pickle.load(f)
    Xc = np.column_stack([np.ones(len(SP)), SP[:, 0] - SP[:, 0].mean(), SP[:, 1] - SP[:, 1].mean()])
    gb = np.linalg.lstsq(Xc, SP[:, 2], rcond=None)[0]
    th_global = np.arctan2(gb[2], gb[1])
    TH = {}
    rad2 = (4 * H_SURF) ** 2
    for wd in wells:
        th = np.empty(K)
        other = SP[:, 3] != wd["wi"]
        sx, sy, sz = SP[other, 0], SP[other, 1], SP[other, 2]
        for j in range(K):
            d2 = (sx - wd["mid"][j, 0]) ** 2 + (sy - wd["mid"][j, 1]) ** 2
            mm = d2 < rad2
            if mm.sum() < 30:
                th[j] = th_global
                continue
            w = np.exp(-d2[mm] / (2 * H_SURF * H_SURF))
            x = sx[mm] - wd["mid"][j, 0]; y = sy[mm] - wd["mid"][j, 1]; z = sz[mm]
            A = np.array([[np.sum(w), np.sum(w * x), np.sum(w * y)],
                          [np.sum(w * x), np.sum(w * x * x), np.sum(w * x * y)],
                          [np.sum(w * y), np.sum(w * x * y), np.sum(w * y * y)]])
            r = np.array([np.sum(w * z), np.sum(w * x * z), np.sum(w * y * z)])
            b = np.linalg.solve(A, r)
            th[j] = np.arctan2(b[2], b[1])
        TH[wd["wi"]] = th
    with open(fp, "wb") as f:
        pickle.dump(TH, f)
    return TH


# =============================================================================
#  design matrices (parametrized) — 軽い部分
# =============================================================================
def gate_weight(proj, dcfg):
    """flat 側の重み w_g in [0,1]。1=完全 flat(near-strike), 0=完全 drift。"""
    gtype = dcfg.get("gate", "hard")
    ap = np.abs(proj)
    if gtype == "hard":
        return (ap < dcfg.get("gate_thresh", GATE)).astype(float)
    # soft: |proj| が t-w..t+w で 1→0 に線形。t 未満は 1、t+2w 以上は 0
    t = dcfg.get("gate_thresh", GATE)
    width = dcfg.get("gate_width", 0.15)
    return np.clip((t + width - ap) / (2 * width), 0.0, 1.0)


def shrink_columns(g, wd, dd_seg, dcfg):
    """収縮列を返す(cumsum 済み)。"""
    cols = []
    for name in dcfg.get("shrink", ["sqrtpos"]):
        if name == "sqrtpos":
            cols.append(np.cumsum(g * wd["pos"]))
        elif name == "pos":
            cols.append(np.cumsum(g * wd["pos_lin"]))
        elif name == "sqrtpos2":
            cols.append(np.cumsum(g * wd["pos"] ** 2))
        elif name == "sqrtpos_far":
            # √pos × (ドナー遠い ほど強い): far = clip((dd-1000)/2000,0,1)
            far = np.clip((dd_seg - 1000.0) / 2000.0, 0.0, 1.0)
            cols.append(np.cumsum(g * wd["pos"] * far))
        else:
            raise ValueError(name)
    return cols


def kappa_columns(g, dd_seg, dcfg):
    """ドリフト列を距離で分割。bins or smooth basis。"""
    mode = dcfg.get("kbins", KBINS_DEFAULT)
    if mode == "smooth":
        # 連続 κ(d): [1, exp(-d/L1), exp(-d/L2)] の平滑基底(3列)
        L1, L2 = dcfg.get("smoothL", (600.0, 2000.0))
        b1 = np.exp(-dd_seg / L1)
        b2 = np.exp(-dd_seg / L2)
        return [np.cumsum(g), np.cumsum(g * b1), np.cumsum(g * b2)]
    edges = mode
    nbin = len(edges) - 1
    binid = np.digitize(dd_seg, edges[1:-1])
    return [np.cumsum(np.where(binid == b, g, 0.0)) for b in range(nbin)]


def build_design(wd, FE_R, TH_w, dcfg, model):
    """G(列行列)を作る。FE_R = その井の R=0 の場推定。"""
    si = wd["segid"]
    ndz = wd["ndz"]
    proj = wd["proj"]
    knn, lr, ls, dd = FE_R["knn"], FE_R["lr"], FE_R["ls"], FE_R["dd"]
    dd_seg = dd[si]

    wg_seg = gate_weight(proj, dcfg)                # per-seg flat 重み
    wg = wg_seg[si]                                  # per-row

    if model == "M1":
        ch = knn * proj
        g = (1.0 - wg) * (ndz + ch[si])
        return np.column_stack(kappa_columns(g, dd_seg, dcfg))

    # committee 列(gate 発火 かつ 回転<60deg のセグメント)
    rot = np.degrees(np.abs(np.arctan2(np.sin(TH_w - np.radians(THETA0)),
                                       np.cos(TH_w - np.radians(THETA0)))))
    ch_com = knn * np.cos(wd["azr"] - TH_w)
    fired = (wg_seg > 0.5) & (rot < ROT_MAX)        # hard: gated & rot<60
    col_com = np.cumsum(np.where(fired[si], ndz + ch_com[si], 0.0))

    if model == "M2":
        ch = lr * proj
        g = (1.0 - wg) * (ndz + ch[si])
        cols = kappa_columns(g, dd_seg, dcfg)
        if dcfg.get("add_knn", False):
            # kernel-mean(M1) channel も距離ビン別に併給 → 近ドナーで knn, 遠で local-linear を κ が選ぶ
            gk = (1.0 - wg) * (ndz + (knn * proj)[si])
            cols += kappa_columns(gk, dd_seg, dcfg)
        cols += shrink_columns(g, wd, dd_seg, dcfg)
        cols.append(col_com)
        return np.column_stack(cols)

    if model == "M3":
        gr = (1.0 - wg) * (ndz + (lr * proj)[si])
        gs = (1.0 - wg) * (ndz + (ls * proj)[si])
        cols = kappa_columns(gr, dd_seg, dcfg) + kappa_columns(gs, dd_seg, dcfg)
        cols += shrink_columns(0.5 * (gr + gs), wd, dd_seg, dcfg)
        cols.append(col_com)
        return np.column_stack(cols)

    raise ValueError(model)


def solve_lin(A, y):
    try:
        return np.linalg.solve(A, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, y, rcond=None)[0]


# =============================================================================
#  honest CV (nested-LOO kappa) — design_cfg を渡して評価
# =============================================================================
def honest_cv(wells, FE, TH, wids, dcfg, models=("M1", "M2", "M3"), return_perwell=False):
    # 列数はダミー1井で確定
    ncol = {}
    for m in models:
        G0 = build_design(wells[0], FE[0][0.0], TH[wells[0]["wi"]], dcfg, m)
        ncol[m] = G0.shape[1]

    A_full = {m: np.zeros((ncol[m], ncol[m])) for m in models}
    y_full = {m: np.zeros(ncol[m]) for m in models}
    per = []
    for wd in wells:
        A_w = {m: np.zeros((ncol[m], ncol[m])) for m in models}
        y_w = {m: np.zeros(ncol[m]) for m in models}
        G_pred = {}
        for R in REGIMES:
            FE_R = FE[wd["wi"]][R]
            for m in models:
                G = build_design(wd, FE_R, TH[wd["wi"]], dcfg, m)
                A_w[m] += G.T @ G
                y_w[m] += G.T @ wd["R0"]
                if R == 0.0:
                    G_pred[m] = G
        for m in models:
            A_full[m] += A_w[m]
            y_full[m] += y_w[m]
        per.append(dict(wd=wd, A_w=A_w, y_w=y_w, G=G_pred, dd=FE[wd["wi"]][0.0]["dd"]))

    kap_glob = {m: solve_lin(A_full[m], y_full[m]) for m in models}

    errs = {m: [] for m in models}
    err_p = []
    rows = []
    for rec in per:
        wd = rec["wd"]
        e_row = {}
        for m in models:
            kap = solve_lin(A_full[m] - rec["A_w"][m], y_full[m] - rec["y_w"][m])
            e = rec["G"][m] @ kap - wd["R0"]
            errs[m].append(e)
            e_row[m] = float(np.sqrt(np.mean(e ** 2)))
        ep = -wd["R0"]
        err_p.append(ep)
        rows.append((wids[wd["wi"]], *[e_row[m] for m in models],
                     float(np.sqrt(np.mean(ep ** 2))), float(np.median(rec["dd"])),
                     int((np.abs(wd["proj"]) < GATE).sum())))

    rmse = lambda e: float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
    r = {m: rmse(errs[m]) for m in models}
    r["persist"] = rmse(err_p)
    out = dict(rmse=r, kappa=kap_glob)
    if return_perwell:
        df = pd.DataFrame(rows, columns=["well", *[f"rmse_{m}" for m in models],
                                         "rmse_persist", "median_donor_dist", "n_gated_seg"])
        out["per_well"] = df
        out["errs"] = errs
        out["err_p"] = err_p
    return out


# =============================================================================
#  data loading helper (キャッシュ)
# =============================================================================
def load_all():
    fp = CACHE / "wells.pkl"
    if fp.exists():
        with open(fp, "rb") as f:
            return pickle.load(f)
    files = sorted(glob.glob(os.path.join(DATA, "train", "*__horizontal_well.csv")))
    wells = [load_well(fp2, i) for i, fp2 in enumerate(files)]
    wids = [os.path.basename(fp2).split("__")[0] for fp2 in files]
    SP = np.vstack([wd["sp"] for wd in wells])
    with open(fp, "wb") as f:
        pickle.dump((wells, wids, SP), f)
    return wells, wids, SP
