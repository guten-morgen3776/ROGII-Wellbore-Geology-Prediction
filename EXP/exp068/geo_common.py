"""
exp068 共通: 地層ラベル(formation)を考慮した GR の説明力検証のための共通関数。

地層ラベル: 水平坑井の地層トップ列(ANCC..BUDA, subsea 深度)から、ビット subsea 高度 Z が
どの地層区間にいるかを各点で決める(=その点の岩相ラベル, train のみ既知)。
運用では target のトップ列は無いので、近傍井のトップを XY 内挿して target Z と比較する。

ドメイン知識: EXP/exp068/gr_geology_domain_knowledge.md(地層別 GR 特性・U異常・微分の有効性)。
"""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp066"))
import loader  # noqa

FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]   # shallow→deep (subsea desc)


def formation_label(w):
    """各点のビットがいる地層 index(0=ANCC..5=BUDA)。トップ列(subsea)と Z から決める。"""
    n = len(w["md"]); Z = w["Z"]; above = np.zeros(n, int)
    for f in FORMS:
        if f in w["forms"]:
            t = w["forms"][f]; ok = np.isfinite(t)
            above[ok] += (t[ok] >= Z[ok]).astype(int)
    return np.clip(above - 1, 0, len(FORMS) - 1)


def smooth_gr(w, sig=7.0):
    gr = w["gr"].astype(float); ok = np.isfinite(gr).astype(float); g = np.where(np.isfinite(gr), gr, 0.0)
    rad = int(4 * sig); x = np.arange(-rad, rad + 1); k = np.exp(-0.5 * (x / sig) ** 2)
    num = np.convolve(g * ok, k, "same"); den = np.convolve(ok, k, "same")
    return np.where(den > 1e-6, num / den, np.nan)


def neighbor_top_cloud(wells, stride=5):
    """近傍トップ内挿用の点群 (X,Y, 6トップ, wid)。"""
    Xc, Yc, TOP, Wd = [], [], [], []
    for wi, w in enumerate(wells):
        any_top = None
        for f in FORMS:
            if f in w["forms"]:
                any_top = w["forms"][f]; break
        if any_top is None:
            continue
        ok = np.isfinite(w["X"]) & np.isfinite(any_top)
        idx = np.where(ok)[0][::stride]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx])
        TOP.append(np.c_[[w["forms"][f][idx] if f in w["forms"] else np.full(len(idx), np.nan) for f in FORMS]].T)
        Wd.append(np.full(len(idx), wi))
    return (np.concatenate(Xc), np.concatenate(Yc), np.concatenate(TOP), np.concatenate(Wd))


def neighbor_formation_label(wi, w, idx, cloud, cent_tree, cent, KW=24, sp_bw=600.0):
    """近傍井のトップを target の (X,Y) に内挿し、target Z と比較して地層ラベルを推定。
       返り値: predlab(len idx), reldepth_top(=Z−内挿EGFDLトップ など), valid mask。"""
    Xc, Yc, TOP, Wd = cloud
    _, ii = cent_tree.query(cent[wi], k=min(KW + 60, len(cent)))
    nbrs = [j for j in np.atleast_1d(ii) if j != wi][:KW]
    sel = np.isin(Wd, np.array(nbrs))
    nx, ny, nt = Xc[sel], Yc[sel], TOP[sel]
    if len(nx) < 30:
        return None
    tl = cKDTree(np.c_[nx, ny]); mm = min(30, len(nx))
    qd, qj = tl.query(np.c_[w["X"][idx], w["Y"][idx]], k=mm)
    ws = np.exp(-0.5 * (qd / sp_bw) ** 2)[:, :, None]
    nts = nt[qj]
    num = np.nansum(ws * np.where(np.isfinite(nts), nts, 0.0), 1)
    den = np.nansum(ws * np.isfinite(nts), 1) + 1e-9
    topi = num / den                      # 内挿トップ (len idx, 6)
    Z = w["Z"][idx]
    above = np.sum(topi >= Z[:, None], axis=1)
    predlab = np.clip(above - 1, 0, len(FORMS) - 1)
    # 各地層トップからの相対深度(構造由来; EGFDL を主に)
    reldepth = Z[:, None] - topi          # (len idx, 6)  正=トップより深い
    return predlab, topi, reldepth
