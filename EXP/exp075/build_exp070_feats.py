"""
exp075 — exp070 の特徴(GR/幾何/近傍幾何/地層ラベル)を **stride=1・全評価点・npz点順** で再計算し、
exp072 の 195特徴 parquet(= exp034 npz 点順)と列結合できるように整列・キャッシュする。

exp070 の `predict_hgb.build()` は EVAL_STRIDE=10 で間引いていたため点集合が異なる。本ビルダーは:
  - wells を **npz(exp034)の well 出現順** に並べ替え、各 well の **全評価点(eval_mask, MD順)** で特徴計算
    (exp070 の `idx = where(ev & finite(s))[::10]` → 本ビルダー `idx = where(ev)`; GR は loader 補間済で finite)
  - 各行に well と target(=tvt−last_ti)を付与し、**npz target と max|Δ| で整列検証**(exp059 と同流儀)
  - 出力 exp070_feats.npz(29特徴 + well + target_chk, npz点順)

特徴(exp070 と同一; 出典 exp050/066/067/068/069):
  GR(12): sgr, gr_wnorm, tw_anom, dgr{8,16,32,64,128}, absdgr{16,32,64,128}
  幾何共有(5): dz, along, strike, md_from_ps, geom_drift_global
  近傍幾何 opt(5): geom_drift_o, nbr_dist_o, nbr_rstd_o, reld_EGFDL_o, reld_EGFDU_o
  近傍幾何 cons(5): geom_drift_c, nbr_dist_c, nbr_rstd_c, reld_EGFDL_c, reld_EGFDU_c
  地層(2): lab_nbr, gr_formnorm
"""
import os, sys, time, math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp068")); import geo_common as G
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp066")); import loader
FORMS = G.FORMS
CACHE = os.path.join(HERE, "exp070_feats.npz")

EXP070_FEATS = ["sgr", "gr_wnorm", "tw_anom", "dgr8", "dgr16", "dgr32", "dgr64", "dgr128",
                "absdgr16", "absdgr32", "absdgr64", "absdgr128",
                "dz", "along", "strike", "md_from_ps", "geom_drift_global",
                "geom_drift_o", "nbr_dist_o", "nbr_rstd_o", "reld_EGFDL_o", "reld_EGFDU_o",
                "geom_drift_c", "nbr_dist_c", "nbr_rstd_c", "reld_EGFDL_c", "reld_EGFDU_c",
                "lab_nbr", "gr_formnorm"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def global_dip(wells):
    X = np.array([w["evX"] for w in wells]); Y = np.array([w["evY"] for w in wells])
    R = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(R)
    A = np.c_[X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean(), np.ones(ok.sum())]
    cf, *_ = np.linalg.lstsq(A, R[ok], rcond=None)
    mag = math.hypot(cf[0], cf[1]); return mag, np.array([cf[0], cf[1]]) / mag


def tw_gr_at(w, tvt):
    return np.interp(tvt, w["tw_grid"], w["tw_gr"], left=np.nan, right=np.nan)


def build(wells, well_order):
    """exp070 と同一の特徴を全評価点で計算。well_order(sid 配列, npz順)に従い行を生成。"""
    dmag, dhat = global_dip(wells)
    sid2w = {w["sid"]: w for w in wells}
    # 全井点群(exp070 と同一; stride 4)
    Xc, Yc, Rc, TOP, Wd, Gp = [], [], [], [], [], []
    wlist = [sid2w[s] for s in well_order]
    for wi, w in enumerate(wlist):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"]); idx = np.where(ok)[0][::4]
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx])
        TOP.append(np.c_[[w["forms"][f][idx] if f in w["forms"] else np.full(len(idx), np.nan) for f in FORMS]].T)
        Wd.append(np.full(len(idx), wi, np.int32)); Gp.append(np.full(len(idx), w["group"], np.int32))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); TOP = np.concatenate(TOP)
    Wd = np.concatenate(Wd); Gp = np.concatenate(Gp)
    cent = np.array([[w["evX"], w["evY"]] for w in wlist]); ct = cKDTree(cent)
    # 地層別 GR ロバスト統計(層内正規化用)
    by = {fi: [] for fi in range(len(FORMS))}
    for w in wlist:
        lab = G.formation_label(w); s = G.smooth_gr(w); ok = np.isfinite(s)
        for fi in range(len(FORMS)):
            mm = ok & (lab == fi)
            if mm.sum():
                by[fi].append(s[mm])
    fmed = {fi: (np.median(np.concatenate(v)) if v else 80.0) for fi, v in by.items()}
    fiqr = {fi: (max(1.0, np.subtract(*np.percentile(np.concatenate(v), [75, 25]))) if v else 30.0) for fi, v in by.items()}

    def nbr_geo(wi, w, idx, exclude_group):
        _, ii = ct.query(cent[wi], k=min(24 + 90, len(wlist)))
        nbrs = []
        for j in np.atleast_1d(ii):
            if j == wi:
                continue
            if exclude_group and wlist[j]["group"] == w["group"] and w["group"] >= 0:
                continue
            nbrs.append(j)
            if len(nbrs) >= 24:
                break
        sel = np.isin(Wd, np.array(nbrs, np.int32))
        nx, ny, nr, nt = Xc[sel], Yc[sel], Rc[sel], TOP[sel]
        xps, yps, zps = w["ps_X"], w["ps_Y"], w["ps_Z"]
        din = np.hypot(nx - xps, ny - yps); rin = din <= 4000.0
        if rin.sum() >= 30:
            nx, ny, nr, nt = nx[rin], ny[rin], nr[rin], nt[rin]
        xp = w["X"][idx]; yp = w["Y"][idx]; zp = w["Z"][idx]; dz = zp - zps
        n = len(idx)
        if len(nx) < 30:
            return dict(geom_drift=np.zeros(n), nbr_dist=np.full(n, 4000.0), nbr_rstd=np.full(n, np.nan),
                        reld_EGFDL=np.zeros(n), reld_EGFDU=np.zeros(n), lab_nbr=G.formation_label(w)[idx].astype(float))
        tl = cKDTree(np.c_[nx, ny]); mm = min(40, len(nx))
        qd, qj = tl.query(np.c_[xp, yp], k=mm); qd = np.atleast_2d(qd); qj = np.atleast_2d(qj)
        ws = np.exp(-0.5 * (qd / 600.0) ** 2)
        Rq = np.sum(ws * nr[qj], 1) / (np.sum(ws, 1) + 1e-9)
        rstd = np.std(nr[qj], axis=1)
        pd0, pj0 = tl.query([xps, yps], k=mm); ws0 = np.exp(-0.5 * (pd0 / 600.0) ** 2)
        Rps = np.sum(ws0 * nr[pj0]) / (np.sum(ws0) + 1e-9)
        conf = np.exp(-0.5 * (qd[:, 0] / 1200.0) ** 2)
        geom_drift = conf * np.clip((Rq - Rps) - dz, -60.0, 60.0)
        nts = nt[qj]
        num = np.nansum(ws[:, :, None] * np.where(np.isfinite(nts), nts, 0.0), 1)
        den = np.nansum(ws[:, :, None] * np.isfinite(nts), 1) + 1e-9
        topi = num / den
        nts0 = nt[pj0]; num0 = np.nansum(ws0[:, None] * np.where(np.isfinite(nts0), nts0, 0.0), 0)
        den0 = np.nansum(ws0[:, None] * np.isfinite(nts0), 0) + 1e-9; topps = num0 / den0
        reld = (zp[:, None] - topi) - (zps - topps)
        above = np.sum(topi >= zp[:, None], axis=1); lab_nbr = np.clip(above - 1, 0, len(FORMS) - 1).astype(float)
        return dict(geom_drift=geom_drift, nbr_dist=qd[:, 0], nbr_rstd=rstd,
                    reld_EGFDL=reld[:, FORMS.index("EGFDL")], reld_EGFDU=reld[:, FORMS.index("EGFDU")], lab_nbr=lab_nbr)

    cols = {k: [] for k in EXP070_FEATS}
    wcol = []; tchk = []
    t0 = time.time()
    for wi, w in enumerate(wlist):
        s = G.smooth_gr(w); n = len(w["md"]); ev = w["eval_mask"]
        idx = np.where(ev)[0]                          # ★全評価点(間引き無し)
        last_ti = w["last_ti"]; xps, yps, zps = w["ps_X"], w["ps_Y"], w["ps_Z"]
        zp = w["Z"][idx]; dz = zp - zps
        dxy = np.c_[w["X"][idx] - xps, w["Y"][idx] - yps]
        along = dxy @ dhat; strike = dxy @ np.array([-dhat[1], dhat[0]])

        def dG(W, ab=False):
            a = np.full(n, np.nan)
            if n > W:
                a[W:] = s[W:] - s[:-W]
            return np.abs(a[idx]) if ab else a[idx]
        wmed = np.nanmedian(s[ev]); wiqr = max(1.0, np.subtract(*np.nanpercentile(s[ev], [75, 25])))
        path = last_ti + zps - zp
        tw_anom = s[idx] - tw_gr_at(w, path)
        go = nbr_geo(wi, w, idx, exclude_group=False)
        gc = nbr_geo(wi, w, idx, exclude_group=True)
        labo = go["lab_nbr"].astype(int)
        gr_formnorm = (s[idx] - np.array([fmed[l] for l in labo])) / np.array([fiqr[l] for l in labo])

        vals = dict(
            sgr=s[idx], gr_wnorm=(s[idx] - wmed) / wiqr, tw_anom=tw_anom,
            dgr8=dG(8), dgr16=dG(16), dgr32=dG(32), dgr64=dG(64), dgr128=dG(128),
            absdgr16=dG(16, True), absdgr32=dG(32, True), absdgr64=dG(64, True), absdgr128=dG(128, True),
            dz=dz, along=along, strike=strike, md_from_ps=w["md"][idx] - w["md"][np.where(ev)[0][0]],
            geom_drift_global=np.clip(dmag * along - dz, -60, 60),
            geom_drift_o=go["geom_drift"], nbr_dist_o=go["nbr_dist"], nbr_rstd_o=go["nbr_rstd"],
            reld_EGFDL_o=go["reld_EGFDL"], reld_EGFDU_o=go["reld_EGFDU"],
            geom_drift_c=gc["geom_drift"], nbr_dist_c=gc["nbr_dist"], nbr_rstd_c=gc["nbr_rstd"],
            reld_EGFDL_c=gc["reld_EGFDL"], reld_EGFDU_c=gc["reld_EGFDU"],
            lab_nbr=go["lab_nbr"], gr_formnorm=gr_formnorm,
        )
        for k in EXP070_FEATS:
            cols[k].append(np.asarray(vals[k], np.float32))
        wcol.append(np.array([w["sid"]] * len(idx)))
        tchk.append((w["tvt"][idx] - last_ti).astype(np.float64))
        if (wi + 1) % 150 == 0:
            log(f"  build {wi+1}/{len(wlist)} ({time.time()-t0:.0f}s)")
    out = {k: np.concatenate(cols[k]) for k in EXP070_FEATS}
    out["well"] = np.concatenate(wcol)
    out["target_chk"] = np.concatenate(tchk)
    return out


def main():
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    nwell = d["well"].astype(str); ntgt = d["target"].astype(float)
    # npz の well 出現順
    seen = set(); well_order = []
    for w in nwell:
        if w not in seen:
            seen.add(w); well_order.append(w)
    log(f"npz points={len(nwell):,} wells={len(well_order)}")
    wells = loader.load_cached()
    log(f"loader wells={len(wells)}")
    out = build(wells, well_order)
    # 整列検証(exp059 流儀)
    assert len(out["well"]) == len(nwell), f"row mismatch {len(out['well'])} vs {len(nwell)}"
    assert np.array_equal(out["well"], nwell), "well order mismatch!"
    dd = np.abs(out["target_chk"] - ntgt)
    log(f"ALIGN CHECK: rows={len(nwell):,} well-order-identical=True  target max|Δ|={dd.max():.5f} mean={dd.mean():.6f}")
    if dd.max() > 0.05:
        raise SystemExit("ALIGNMENT FAILED (target Δ too large)")
    # NaN を中央値で埋め(HGB は NaN 可だが安全側; importance/相関の安定化)
    nan_report = {}
    for k in EXP070_FEATS:
        v = out[k]; nf = ~np.isfinite(v)
        if nf.any():
            nan_report[k] = float(nf.mean())
            med = np.nanmedian(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.0
            v[nf] = med; out[k] = v
    log(f"NaN-filled features: {nan_report}")
    np.savez_compressed(CACHE, **{k: out[k] for k in EXP070_FEATS}, well=out["well"])
    log(f"saved {CACHE}  ({len(EXP070_FEATS)} feats, {len(nwell):,} rows aligned to npz)")


if __name__ == "__main__":
    main()
