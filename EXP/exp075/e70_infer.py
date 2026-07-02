"""
exp075 — exp070 特徴の self-contained 推論ビルダー(提出NB に embed する版)。
build_exp070_feats.py(=exp070 の build を全点 npz整列で再計算)の数式を verbatim 移植し、
EXP/ ツリーや exp066 loader に依存せず、CSV パスだけから動くようにしたもの。

使い方:
  cloud = load_wells_e70(train_paths, is_train=True)      # 近傍クラウド=train井(tops→Rsurf)
  qwells = load_wells_e70(test_paths,  is_train=False)    # query=test井(TVT/tops無し)
  df = build_e70(qwells, cloud)                            # -> DataFrame(well, id, e70_<feat>...)

注意:
  - test井は formation tops/TVT/typewell_group が無い → Rsurf=NaN(geom_drift は近傍 train の Rsurf を使うので可),
    group=-1 → cons(_c)は除外なし(=opt相当)。build_exp070_feats(train)では同group除外していた train/test 差。
  - id = f"{wid}_{eval行のrow index}" で build_well(公開NB)と一致 → 列結合は id でマージ。
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree

FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
TW_STEP = 0.5
TW_SMOOTH = 7
E70_FEATS = ["sgr", "gr_wnorm", "tw_anom", "dgr8", "dgr16", "dgr32", "dgr64", "dgr128",
             "absdgr16", "absdgr32", "absdgr64", "absdgr128",
             "dz", "along", "strike", "md_from_ps", "geom_drift_global",
             "geom_drift_o", "nbr_dist_o", "nbr_rstd_o", "reld_EGFDL_o", "reld_EGFDU_o",
             "geom_drift_c", "nbr_dist_c", "nbr_rstd_c", "reld_EGFDL_c", "reld_EGFDU_c",
             "lab_nbr", "gr_formnorm"]


def _smooth_roll(x, w):
    if w <= 1:
        return np.asarray(x, float)
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).mean().values


def load_well_e70(hw_path, tw_path, is_train, group=-1):
    """exp066 loader.load_well を移植。train=tops/TVTあり, test=無し。"""
    hw_path, tw_path = Path(hw_path), Path(tw_path)
    if not (hw_path.exists() and tw_path.exists()):
        return None
    h = pd.read_csv(hw_path); t = pd.read_csv(tw_path)
    if "TVT_input" not in h.columns:
        return None
    if h["GR"].notna().sum() < 100:  # test は緩め(train loader は300)
        if is_train and h["GR"].notna().sum() < 300:
            return None
    md = h["MD"].values.astype(float); X = h["X"].values.astype(float)
    Y = h["Y"].values.astype(float); Z = h["Z"].values.astype(float)
    tvt = h["TVT"].values.astype(float) if "TVT" in h.columns else np.full(len(h), np.nan)
    forms = {f: h[f].values.astype(float) for f in FORMATIONS if f in h.columns}
    gr = pd.Series(h["GR"].values.astype(float)).interpolate(limit_direction="both").values
    ti = h["TVT_input"].values.astype(float)
    ps_mask = np.isfinite(ti); eval_mask = ~ps_mask
    if eval_mask.sum() < 1 or ps_mask.sum() < 1:
        return None
    td = t.dropna(subset=["TVT", "GR"]).drop_duplicates("TVT").sort_values("TVT")
    if len(td) < 3:
        return None
    tvt_t = td["TVT"].values; gr_t = td["GR"].values
    grid = np.arange(tvt_t.min(), tvt_t.max(), TW_STEP)
    gr_grid = np.interp(grid, tvt_t, gr_t)
    gr_grid_s = _smooth_roll(gr_grid, TW_SMOOTH)
    last_ti = float(ti[ps_mask][-1])
    ps_X = float(X[ps_mask][-1]); ps_Y = float(Y[ps_mask][-1]); ps_Z = float(Z[ps_mask][-1])
    sid = hw_path.stem.replace("__horizontal_well", "")
    return dict(sid=sid, group=int(group), md=md, X=X, Y=Y, Z=Z, tvt=tvt, gr=gr, forms=forms,
                ps_mask=ps_mask, eval_mask=eval_mask, last_ti=last_ti,
                ps_X=ps_X, ps_Y=ps_Y, ps_Z=ps_Z,
                evX=float(np.nanmean(X[eval_mask])), evY=float(np.nanmean(Y[eval_mask])),
                tw_grid=grid, tw_gr=gr_grid_s)


def attach_rsurf(wells, gmean=None):
    """de-mean 合成構造面 Rsurf=Z-h。gmean(各地層 global 平均)は train から計算して渡す(test build 時は train の gmean)。"""
    if gmean is None:
        sums = {f: 0.0 for f in FORMATIONS}; cnts = {f: 0 for f in FORMATIONS}
        for w in wells:
            for f, arr in w["forms"].items():
                ok = np.isfinite(arr); sums[f] += arr[ok].sum(); cnts[f] += int(ok.sum())
        gmean = {f: (sums[f] / cnts[f]) if cnts[f] else 0.0 for f in FORMATIONS}
    for w in wells:
        n = len(w["md"]); acc = np.zeros(n); cnt = np.zeros(n)
        for f, arr in w["forms"].items():
            ok = np.isfinite(arr); acc[ok] += (arr[ok] - gmean[f]); cnt[ok] += 1
        w["Rsurf"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return gmean


def load_wells_e70(hw_paths, is_train, group_map=None):
    wells = []
    for p in hw_paths:
        p = Path(p); sid = p.stem.replace("__horizontal_well", "")
        tw = p.parent / f"{sid}__typewell.csv"
        g = (group_map.get(sid, -1) if group_map else -1)
        w = load_well_e70(p, tw, is_train, group=g)
        if w is not None:
            wells.append(w)
    return wells


def smooth_gr(w, sig=7.0):
    gr = w["gr"].astype(float); ok = np.isfinite(gr).astype(float)
    g = np.where(np.isfinite(gr), gr, 0.0)
    rad = int(4 * sig); x = np.arange(-rad, rad + 1); k = np.exp(-0.5 * (x / sig) ** 2)
    num = np.convolve(g * ok, k, "same"); den = np.convolve(ok, k, "same")
    return np.where(den > 1e-6, num / den, np.nan)


def formation_label(w):
    n = len(w["md"]); Z = w["Z"]; above = np.zeros(n, int)
    for f in FORMATIONS:
        if f in w["forms"]:
            t = w["forms"][f]; ok = np.isfinite(t); above[ok] += (t[ok] >= Z[ok]).astype(int)
    return np.clip(above - 1, 0, len(FORMATIONS) - 1)


def global_dip(wells):
    import math
    X = np.array([w["evX"] for w in wells]); Y = np.array([w["evY"] for w in wells])
    R = np.array([np.nanmedian(w["Rsurf"]) for w in wells])
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(R)
    A = np.c_[X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean(), np.ones(ok.sum())]
    cf, *_ = np.linalg.lstsq(A, R[ok], rcond=None)
    mag = math.hypot(cf[0], cf[1]); return mag, np.array([cf[0], cf[1]]) / mag


def tw_gr_at(w, tvt):
    return np.interp(tvt, w["tw_grid"], w["tw_gr"], left=np.nan, right=np.nan)


def build_e70(query_wells, cloud_wells):
    """cloud_wells(近傍クラウド=train)から query_wells(test or train)の exp070特徴を計算。
    build_exp070_feats.build の数式を verbatim 移植(cloud は stride4, k=24近傍, 4000ft窓 等同一)。"""
    gmean = attach_rsurf(cloud_wells)
    attach_rsurf(query_wells, gmean=gmean)   # query井(test)は forms無し→Rsurf=NaN(使われない)
    dmag, dhat = global_dip(cloud_wells)
    # 全クラウド点群(stride4)
    Xc, Yc, Rc, TOP, Wd, Gp = [], [], [], [], [], []
    for wi, w in enumerate(cloud_wells):
        ok = np.isfinite(w["X"]) & np.isfinite(w["Rsurf"]); idx = np.where(ok)[0][::4]
        if len(idx) == 0:
            continue
        Xc.append(w["X"][idx]); Yc.append(w["Y"][idx]); Rc.append(w["Rsurf"][idx])
        TOP.append(np.c_[[w["forms"][f][idx] if f in w["forms"] else np.full(len(idx), np.nan) for f in FORMATIONS]].T)
        Wd.append(np.full(len(idx), wi, np.int32)); Gp.append(np.full(len(idx), w["group"], np.int32))
    Xc = np.concatenate(Xc); Yc = np.concatenate(Yc); Rc = np.concatenate(Rc); TOP = np.concatenate(TOP)
    Wd = np.concatenate(Wd)
    cloud_cent = np.array([[w["evX"], w["evY"]] for w in cloud_wells]); ct = cKDTree(cloud_cent)
    # 地層別 GR ロバスト統計(cloud=train から)
    by = {fi: [] for fi in range(len(FORMATIONS))}
    for w in cloud_wells:
        lab = formation_label(w); s = smooth_gr(w); ok = np.isfinite(s)
        for fi in range(len(FORMATIONS)):
            mm = ok & (lab == fi)
            if mm.sum():
                by[fi].append(s[mm])
    fmed = {fi: (np.median(np.concatenate(v)) if v else 80.0) for fi, v in by.items()}
    fiqr = {fi: (max(1.0, np.subtract(*np.percentile(np.concatenate(v), [75, 25]))) if v else 30.0) for fi, v in by.items()}
    cloud_sids = [w["sid"] for w in cloud_wells]

    def nbr_geo(qw, idx, exclude_group):
        qcent = np.array([qw["evX"], qw["evY"]])
        _, ii = ct.query(qcent, k=min(24 + 90, len(cloud_wells)))
        nbrs = []
        for j in np.atleast_1d(ii):
            if cloud_sids[j] == qw["sid"]:        # 自己除外(train を query にした検証時のみ効く)
                continue
            if exclude_group and cloud_wells[j]["group"] == qw["group"] and qw["group"] >= 0:
                continue
            nbrs.append(j)
            if len(nbrs) >= 24:
                break
        sel = np.isin(Wd, np.array(nbrs, np.int32))
        nx, ny, nr, nt = Xc[sel], Yc[sel], Rc[sel], TOP[sel]
        xps, yps, zps = qw["ps_X"], qw["ps_Y"], qw["ps_Z"]
        din = np.hypot(nx - xps, ny - yps); rin = din <= 4000.0
        if rin.sum() >= 30:
            nx, ny, nr, nt = nx[rin], ny[rin], nr[rin], nt[rin]
        xp = qw["X"][idx]; yp = qw["Y"][idx]; zp = qw["Z"][idx]; dz = zp - zps
        n = len(idx)
        if len(nx) < 30:
            return dict(geom_drift=np.zeros(n), nbr_dist=np.full(n, 4000.0), nbr_rstd=np.full(n, np.nan),
                        reld_EGFDL=np.zeros(n), reld_EGFDU=np.zeros(n), lab_nbr=formation_label(qw)[idx].astype(float))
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
        above = np.sum(topi >= zp[:, None], axis=1); lab_nbr = np.clip(above - 1, 0, len(FORMATIONS) - 1).astype(float)
        return dict(geom_drift=geom_drift, nbr_dist=qd[:, 0], nbr_rstd=rstd,
                    reld_EGFDL=reld[:, FORMATIONS.index("EGFDL")], reld_EGFDU=reld[:, FORMATIONS.index("EGFDU")], lab_nbr=lab_nbr)

    out_rows = []
    for qw in query_wells:
        s = smooth_gr(qw); n = len(qw["md"]); ev = qw["eval_mask"]
        idx = np.where(ev)[0]
        if len(idx) == 0:
            continue
        last_ti = qw["last_ti"]; xps, yps, zps = qw["ps_X"], qw["ps_Y"], qw["ps_Z"]
        zp = qw["Z"][idx]; dz = zp - zps
        dxy = np.c_[qw["X"][idx] - xps, qw["Y"][idx] - yps]
        along = dxy @ dhat; strike = dxy @ np.array([-dhat[1], dhat[0]])

        def dG(W, ab=False):
            a = np.full(n, np.nan)
            if n > W:
                a[W:] = s[W:] - s[:-W]
            return np.abs(a[idx]) if ab else a[idx]
        wmed = np.nanmedian(s[ev]); wiqr = max(1.0, np.subtract(*np.nanpercentile(s[ev], [75, 25])))
        path = last_ti + zps - zp
        tw_anom = s[idx] - tw_gr_at(qw, path)
        go = nbr_geo(qw, idx, exclude_group=False)
        gc = nbr_geo(qw, idx, exclude_group=True)
        labo = go["lab_nbr"].astype(int)
        gr_formnorm = (s[idx] - np.array([fmed[l] for l in labo])) / np.array([fiqr[l] for l in labo])
        md_from_ps = qw["md"][idx] - qw["md"][np.where(ev)[0][0]]
        vals = dict(
            sgr=s[idx], gr_wnorm=(s[idx] - wmed) / wiqr, tw_anom=tw_anom,
            dgr8=dG(8), dgr16=dG(16), dgr32=dG(32), dgr64=dG(64), dgr128=dG(128),
            absdgr16=dG(16, True), absdgr32=dG(32, True), absdgr64=dG(64, True), absdgr128=dG(128, True),
            dz=dz, along=along, strike=strike, md_from_ps=md_from_ps,
            geom_drift_global=np.clip(dmag * along - dz, -60, 60),
            geom_drift_o=go["geom_drift"], nbr_dist_o=go["nbr_dist"], nbr_rstd_o=go["nbr_rstd"],
            reld_EGFDL_o=go["reld_EGFDL"], reld_EGFDU_o=go["reld_EGFDU"],
            geom_drift_c=gc["geom_drift"], nbr_dist_c=gc["nbr_dist"], nbr_rstd_c=gc["nbr_rstd"],
            reld_EGFDL_c=gc["reld_EGFDL"], reld_EGFDU_c=gc["reld_EGFDU"],
            lab_nbr=go["lab_nbr"], gr_formnorm=gr_formnorm,
        )
        df = pd.DataFrame({"e70_" + k: np.asarray(v, np.float32) for k, v in vals.items()})
        df.insert(0, "well", qw["sid"])
        df.insert(1, "id", [f"{qw['sid']}_{i}" for i in idx])
        out_rows.append(df)
    res = pd.concat(out_rows, ignore_index=True)
    # NaN を中央値で埋め(build_exp070_feats と同様; tw_anom 等)
    for c in [c for c in res.columns if c.startswith("e70_")]:
        v = res[c].to_numpy(copy=True); nf = ~np.isfinite(v)   # copy: pandas>=3 CoW で .values は read-only
        if nf.any():
            med = np.nanmedian(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.0
            v[nf] = med; res[c] = v
    return res
