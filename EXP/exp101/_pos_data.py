"""
exp101 共有ローダ — GR と pos(=TVT+Z) の関係解析のためのデータ準備。

exp050 の load_well を踏襲しつつ、pos / Z / 評価ゾーンマスク / persistence-TVT を追加。
self-contained・生 CSV 直読み・全 773 井。重い計算はせずに配列を返すだけ。

forward model:  GR_h(MD) = GR_tw( TVT(MD) ) = GR_tw( pos(MD) - Z(MD) )
  ⇒ 地質(typewell GR)は **TVT で索引**される(pos ではない)。
  ⇒ chain rule:  dGR/dMD = GR_tw'(TVT) * dTVT/dMD = GR_tw'(TVT) * (dpos/dMD - dZ/dMD)
"""
import os
import glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(ROOT, "input", "train")

FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
TW_STEP = 0.5    # typewell 再標本化 TVT 刻み [ft]
TW_SMOOTH = 7    # typewell GR 平滑 [0.5ft 単位] ≒ 3.5ft


def _smooth(x, w):
    if w <= 1:
        return np.asarray(x, float)
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).mean().values


def load_well(sid):
    """1 井を読み、GR↔pos 解析に必要な配列を返す。"""
    hp = os.path.join(DATA_DIR, f"{sid}__horizontal_well.csv")
    tp = os.path.join(DATA_DIR, f"{sid}__typewell.csv")
    if not (os.path.exists(hp) and os.path.exists(tp)):
        return None
    h = pd.read_csv(hp)
    t = pd.read_csv(tp)
    if h["GR"].notna().sum() < 300:
        return None

    # ── typewell: 一様 TVT グリッド → GR(TVT), 感度 GR'(TVT) ──
    td = t.dropna(subset=["TVT", "GR"]).drop_duplicates("TVT").sort_values("TVT")
    if len(td) < 30:
        return None
    tvt_t = td["TVT"].values
    gr_t = td["GR"].values
    grid = np.arange(tvt_t.min(), tvt_t.max(), TW_STEP)
    gr_grid = np.interp(grid, tvt_t, gr_t)
    gr_grid_s = _smooth(gr_grid, TW_SMOOTH)
    slope_grid = np.gradient(gr_grid_s, grid)        # GR'(TVT)

    tops = {}
    if "Geology" in t.columns:
        g = t.dropna(subset=["TVT"]).copy()
        for f in FORMATIONS:
            rows = g[g["Geology"].astype(str).str.strip() == f]
            if len(rows):
                tops[f] = float(rows["TVT"].iloc[0])

    # ── horizontal well ──
    md = h["MD"].values.astype(float)
    X = h["X"].values.astype(float)
    Y = h["Y"].values.astype(float)
    Z = h["Z"].values.astype(float)
    tvt = h["TVT"].values.astype(float)
    gr_raw = h["GR"].values.astype(float)
    grpresent = np.isfinite(gr_raw)
    gr = pd.Series(gr_raw).interpolate(limit_direction="both").values
    tin = h["TVT_input"].values.astype(float) if "TVT_input" in h.columns else np.full_like(md, np.nan)
    ev = np.isnan(tin)                               # 評価ゾーン(予測対象)
    known = ~ev
    pos = tvt + Z

    # PS 点と persistence-TVT(運用で使える「今いる層序位置」)
    if known.any():
        ps_idx = int(np.where(known)[0][-1])
        last_tvt = float(tin[ps_idx])
    else:
        ps_idx = 0
        last_tvt = float(tvt[0])
    persist_tvt = np.where(ev, last_tvt, tin)        # 評価ゾーンは PS の TVT を横引き

    return dict(
        sid=sid, md=md, X=X, Y=Y, Z=Z, tvt=tvt, pos=pos, gr=gr, grpresent=grpresent,
        ev=ev, known=known, ps_idx=ps_idx, last_tvt=last_tvt, persist_tvt=persist_tvt,
        tw_grid=grid, tw_gr=gr_grid_s, tw_slope=slope_grid, tw_tops=tops,
        tw_tvt_min=float(grid.min()), tw_tvt_max=float(grid.max()),
    )


def tw_slope_at(well, tvt_query):
    """GR'(TVT) を任意 TVT で内挿(範囲外 NaN)。"""
    s = np.interp(tvt_query, well["tw_grid"], well["tw_slope"], left=np.nan, right=np.nan)
    return np.where((tvt_query < well["tw_tvt_min"]) | (tvt_query > well["tw_tvt_max"]), np.nan, s)


def tw_gr_at(well, tvt_query):
    """GR_tw(TVT) を任意 TVT で内挿(範囲外 NaN)。"""
    g = np.interp(tvt_query, well["tw_grid"], well["tw_gr"], left=np.nan, right=np.nan)
    return np.where((tvt_query < well["tw_tvt_min"]) | (tvt_query > well["tw_tvt_max"]), np.nan, g)


def windowed(well, W, eval_only=True):
    """MD 方向に W ft 離れた 2 点の差分(dGR, dpos, dZ, dTVT)と中点での感度を返す。
    感度は TRUE TVT(oracle)と persistence TVT(operational)の両方で評価。
    """
    md = well["md"]; gr = well["gr"]; tvt = well["tvt"]; pos = well["pos"]; Z = well["Z"]
    pres = well["grpresent"]; ev = well["ev"]; ptvt = well["persist_tvt"]
    n = len(md)
    if n <= W:
        return None
    dgr = gr[W:] - gr[:-W]
    dpos = pos[W:] - pos[:-W]
    dz = Z[W:] - Z[:-W]
    dtvt = tvt[W:] - tvt[:-W]
    tvt_mid = 0.5 * (tvt[W:] + tvt[:-W])
    ptvt_mid = 0.5 * (ptvt[W:] + ptvt[:-W])
    slope_true = tw_slope_at(well, tvt_mid)
    slope_pers = tw_slope_at(well, ptvt_mid)
    ok = pres[W:] & pres[:-W] & np.isfinite(slope_true)
    if eval_only:
        ok = ok & ev[W:] & ev[:-W]
    return dict(dgr=dgr[ok], dpos=dpos[ok], dz=dz[ok], dtvt=dtvt[ok],
                slope_true=slope_true[ok], slope_pers=slope_pers[ok],
                tvt_mid=tvt_mid[ok])


def load_all(nwells=None, verbose=True):
    sids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))
    if nwells:
        sids = sids[:nwells]
    wells = []
    for i, sid in enumerate(sids):
        w = load_well(sid)
        if w is not None:
            wells.append(w)
        if verbose and (i + 1) % 200 == 0:
            print(f"  loaded {i+1}/{len(sids)} ({len(wells)} usable)")
    if verbose:
        print(f"loaded {len(wells)} usable wells")
    return wells


def pool(wells, W, eval_only=True, keys=("dgr", "dpos", "dz", "dtvt", "slope_true", "slope_pers", "tvt_mid")):
    parts = [windowed(w, W, eval_only=eval_only) for w in wells]
    parts = [p for p in parts if p is not None and len(p["dgr"]) > 0]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}
