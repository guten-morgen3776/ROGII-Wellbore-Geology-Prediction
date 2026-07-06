"""
exp189 共通ライブラリ — exp188/oracle_uk.py から検証済みコアを転記(数値不変)
+ 共分散形UK(hetero-nugget 重み付け用; γ形と数学的等価, τ=0 で一致検証可能)。

exp188 で検証済み: 双対解法は元 krige_uk と max|Δ|=3e-11 ft、base dist_k4=10.6414 厳密再現。
"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "input"
EXP029 = ROOT / "EXP" / "exp029"

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200
RIDGE = 1e-6
HOR_THRESH = 85.0     # incl>=85° = 水平(exp174 と同一)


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


def load_variograms():
    jp = EXP029 / "partA_variogram.json"
    assert jp.exists(), f"variogram json が無い: {jp}"
    d = json.loads(jp.read_text())
    return {c: d["forms"][c]["resid_fit"] for c in FORMS}


def build_reference(files):
    recs = []; cX, cY = [], []; cF = {c: [] for c in FORMS}
    blocks = {}; pos = 0
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]; n = len(ds)
        blocks[w] = (pos, pos + n); pos += n
        cX.append(ds.X.values.astype(float)); cY.append(ds.Y.values.astype(float))
        for c in FORMS:
            cF[c].append(ds[c].values.astype(float))
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud, blocks


def cap_idx(idx_arr):
    n = len(idx_arr)
    return idx_arr if n <= N_CAP else idx_arr[::int(np.ceil(n / N_CAP))]


def load_groups():
    g = pd.read_csv(ROOT / "EDA" / "typewell_groups.csv")
    g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"]
    return g.to_dict()


def incl_deg(df):
    """exp174 build_aug_feats.incl_deg と厳密同一。~0°=垂直, ~90°=水平。"""
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))


def wells_to_sel(nms, blocks):
    if not len(nms):
        return np.empty(0, int)
    rr = sorted(blocks[nm] for nm in nms)
    idxs = np.concatenate([np.arange(s, e) for s, e in rr])
    return cap_idx(idxs)


def forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm):
    """γ形UK(双対解法, exp188 検証済み)。戻り: (forms, B(m×n_all)) with B = -Z + form_all。
    anchored 予測は p = anchor + B - B[aidx](exp188 と同一算術)。"""
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    Hdd = np.hypot(nX[:, None] - nX[None, :], nY[:, None] - nY[None, :])
    Hdt = np.hypot(nX[:, None] - Xe[None, :], nY[:, None] - Ye[None, :])
    fs, Bs = [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        nm_ = int(mm.sum())
        if nm_ < MIN_NB_PTS:
            continue
        if nm_ == len(sel):
            Hs, Ht, Xs, Ys = Hdd, Hdt, nX, nY
        else:
            Hs = Hdd[np.ix_(mm, mm)]; Ht = Hdt[mm]; Xs = nX[mm]; Ys = nY[mm]
        v = fv[mm]
        prm = vgm[c]; f = MODELS[prm["model"]]
        G = f(Hs, prm["c0"], prm["c"], prm["a"]); np.fill_diagonal(G, 0.0)
        cx, cy = Xs.mean(), Ys.mean()
        F = np.c_[np.ones(nm_), Xs - cx, Ys - cy]; p_ = F.shape[1]
        A = np.zeros((nm_ + p_, nm_ + p_))
        A[:nm_, :nm_] = G + RIDGE * np.eye(nm_); A[:nm_, nm_:] = F; A[nm_:, :nm_] = F.T
        b = np.concatenate([v, np.zeros(p_)])
        try:
            lu, piv = lu_factor(A, check_finite=False)
            z = lu_solve((lu, piv), b, check_finite=False)
        except Exception:
            z, *_ = np.linalg.lstsq(A, b, rcond=None)
        g0 = f(Ht, prm["c0"], prm["c"], prm["a"])
        f0 = np.vstack([np.ones(len(Xe)), Xe - cx, Ye - cy])
        form_all = z[:nm_] @ g0 + z[nm_:] @ f0
        fs.append(c); Bs.append(-Ze + form_all)
    if not fs:
        return None
    return fs, np.array(Bs)


def cov_forms_predict_base(sel, Xe, Ye, Ze, cloud, vgm, tau):
    """共分散形UK + 制御点ごとの追加 nugget τ_i(hetero 重み付け)。
    C_ij=(c0+c)−γ(h_ij), C_ii=(c0+c)+τ_i²。τ=0 でγ形と等価(ones∈drift のため定数シフト不変)。"""
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    Hdd = np.hypot(nX[:, None] - nX[None, :], nY[:, None] - nY[None, :])
    Hdt = np.hypot(nX[:, None] - Xe[None, :], nY[:, None] - Ye[None, :])
    fs, Bs = [], []
    for c in FORMS:
        fv = cloud[c][sel]; mm = np.isfinite(fv)
        nm_ = int(mm.sum())
        if nm_ < MIN_NB_PTS:
            continue
        if nm_ == len(sel):
            Hs, Ht, Xs, Ys, tt = Hdd, Hdt, nX, nY, tau
        else:
            Hs = Hdd[np.ix_(mm, mm)]; Ht = Hdt[mm]
            Xs = nX[mm]; Ys = nY[mm]; tt = tau[mm]
        v = fv[mm]
        prm = vgm[c]; f = MODELS[prm["model"]]
        sill = prm["c0"] + prm["c"]
        G = f(Hs, prm["c0"], prm["c"], prm["a"]); np.fill_diagonal(G, 0.0)
        C = sill - G
        C[np.diag_indices(nm_)] = sill + tt ** 2
        cx, cy = Xs.mean(), Ys.mean()
        F = np.c_[np.ones(nm_), Xs - cx, Ys - cy]; p_ = F.shape[1]
        A = np.zeros((nm_ + p_, nm_ + p_))
        A[:nm_, :nm_] = C + RIDGE * np.eye(nm_); A[:nm_, nm_:] = F; A[nm_:, :nm_] = F.T
        b = np.concatenate([v, np.zeros(p_)])
        try:
            lu, piv = lu_factor(A, check_finite=False)
            z = lu_solve((lu, piv), b, check_finite=False)
        except Exception:
            z, *_ = np.linalg.lstsq(A, b, rcond=None)
        c0v = sill - f(Ht, prm["c0"], prm["c"], prm["a"])
        f0 = np.vstack([np.ones(len(Xe)), Xe - cx, Ye - cy])
        form_all = z[:nm_] @ c0v + z[nm_:] @ f0
        fs.append(c); Bs.append(-Ze + form_all)
    if not fs:
        return None
    return fs, np.array(Bs)


def assemble(P, ks, dist_wgt, anchor):
    """ハーネス最終組立(knerr重み→drift cap→damp blend)。P(m×rows), dist_wgt(rows)。"""
    ks = np.asarray(ks, float)
    wts = 1.0 / (ks + 1.0); wts = wts / wts.sum()
    pred = (P * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    damp = float(np.clip(1.0 - (ks.min() - 3.0) / 20.0, 0.2, 1.0))
    wgt = damp * dist_wgt
    return wgt * pred + (1.0 - wgt) * anchor


def assemble_raw(P, ks, anchor):
    """damp 無し版(knerr重み→drift cap のみ)。arm 間の判別力を保ったスコアリング用。
    damp 後 final は PS から遠い行が全 arm 共通の anchor に潰れ判別力が消えるため。"""
    ks = np.asarray(ks, float)
    wts = 1.0 / (ks + 1.0); wts = wts / wts.sum()
    pred = (P * wts[:, None]).sum(0)
    return anchor + np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)


def anchored_final(Bs, aidx, anchor, kn, TVTin, dist_wgt):
    """per-form base 群 → anchored 予測 → knerr(全kn行, ハーネス準拠) → assemble。
    戻り: (final(rows), knerr(m,), P(m×rows))"""
    P = anchor + Bs - Bs[:, aidx][:, None]
    ks = np.array([rmse(P[j][kn], TVTin[kn]) for j in range(len(P))])
    return assemble(P, ks, dist_wgt, anchor), ks, P
