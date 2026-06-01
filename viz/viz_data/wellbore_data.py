"""
ROGII Wellbore ビジュアライザ : データ層

水平坑井 / Typewell の読み込み、座標断面のための幾何計算、
全坑井インデックス(マップ・近傍探索・統計用)の構築をまとめる。

幾何の定義
----------
- 方位 (azimuth) : 坑井の heel(始点)→ toe(終点)の水平変位ベクトルの向き。
  北(+Y)から東(+X)向きに測った角度 [deg]。
- 沿軸水平距離 s : (X,Y) を方位ベクトルへ射影した値 [ft]。
  断面図の横軸。鉛直/ビルド区間では s≒0 のまま Z が変化する。
- 地層トップ列 (ANCC..BUDA) : 各 MD 地点での地層境界の Z 深度 [ft]。訓練のみ。
- Typewell の Geology : TVT 軸上で地層ラベルが切り替わる位置が地層境界。
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # viz/viz_data/ -> リポジトリルート
INPUT = ROOT / "input"
CACHE = Path(__file__).resolve().parent / ".cache"
CACHE.mkdir(parents=True, exist_ok=True)

# 地層トップ列(水平坑井) = 主要地層。浅い→深い順。
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# 地層カラー(公式可視化に合わせる)。Typewell の希少ラベルも含む。
FORMATION_COLORS = {
    "ANCC": "#e6194b",   # red
    "ASTNU": "#f58231",  # orange
    "ASTNL": "#911eb4",  # purple
    "EGFDU": "#3cb44b",  # green
    "EGFDL": "#46f0f0",  # cyan
    "BUDA": "#f032e6",   # magenta
    "LTHL": "#bcbd22",
    "LTGT": "#17becf",
    "LBHL": "#8c564b",
    "MNSS": "#7f7f7f",
    "OLMOS": "#1f77b4",
}


# ----------------------------------------------------------------------
# 基本ロード
# ----------------------------------------------------------------------
def list_wells(split: str = "train") -> list[str]:
    return sorted(
        p.name.split("__")[0]
        for p in (INPUT / split).glob("*__horizontal_well.csv")
    )


def available_splits() -> list[str]:
    return [s for s in ("train", "test") if (INPUT / s).exists()]


def load_horizontal(well: str, split: str) -> pd.DataFrame:
    return pd.read_csv(INPUT / split / f"{well}__horizontal_well.csv")


def load_typewell(well: str, split: str) -> pd.DataFrame:
    p = INPUT / split / f"{well}__typewell.csv"
    if not p.exists():
        return pd.DataFrame(columns=["TVT", "GR", "Geology"])
    return pd.read_csv(p)


# ----------------------------------------------------------------------
# 幾何
# ----------------------------------------------------------------------
def azimuth_rad(x: np.ndarray, y: np.ndarray) -> float:
    """heel→toe の水平変位から方位 [rad](北基準・東正)を返す。"""
    xf = x[np.isfinite(x)]
    yf = y[np.isfinite(y)]
    if xf.size < 2:
        return 0.0
    dx, dy = xf[-1] - xf[0], yf[-1] - yf[0]
    if dx == 0 and dy == 0:
        return 0.0
    return float(np.arctan2(dx, dy))


def along_azimuth(x: np.ndarray, y: np.ndarray, az: float | None = None) -> np.ndarray:
    """(X,Y) を方位ベクトルへ射影した沿軸水平距離 s [ft]。始点を 0 とする。"""
    if az is None:
        az = azimuth_rad(x, y)
    x0 = x[np.isfinite(x)][0] if np.isfinite(x).any() else 0.0
    y0 = y[np.isfinite(y)][0] if np.isfinite(y).any() else 0.0
    return (x - x0) * np.sin(az) + (y - y0) * np.cos(az)


def eval_mask(hw: pd.DataFrame) -> np.ndarray:
    """評価ゾーン(TVT_input が NaN の行)。"""
    return hw["TVT_input"].isna().to_numpy()


def ps_index(hw: pd.DataFrame) -> int | None:
    """Prediction Start の行 index(評価ゾーンの先頭)。無ければ None。"""
    em = eval_mask(hw)
    idx = np.where(em)[0]
    return int(idx[0]) if idx.size else None


def inclination(hw: pd.DataFrame) -> np.ndarray:
    """|dZ/dMD|。1≒鉛直, 0≒水平(lateral)。"""
    md = hw["MD"].to_numpy(float)
    z = hw["Z"].to_numpy(float)
    if md.size < 2:
        return np.zeros_like(md)
    return np.abs(np.gradient(z, md))


def typewell_boundaries(tw: pd.DataFrame) -> dict[str, float]:
    """Typewell の Geology ラベルが始まる TVT(=地層境界)。"""
    if "Geology" not in tw.columns:
        return {}
    g = tw.dropna(subset=["Geology"])
    if g.empty:
        return {}
    return g.groupby("Geology")["TVT"].min().to_dict()


def typewell_interp(tw: pd.DataFrame, step: float = 0.5):
    """Typewell GR を TVT 軸で等間隔内挿した (grid, gr)。"""
    t = tw["TVT"].to_numpy(float)
    g = tw["GR"].to_numpy(float)
    m = np.isfinite(t) & np.isfinite(g)
    t, g = t[m], g[m]
    if t.size < 2:
        return np.array([]), np.array([])
    o = np.argsort(t)
    t, g = t[o], g[o]
    grid = np.arange(t.min(), t.max(), step)
    return grid, np.interp(grid, t, g)


def gr_calibration(hw: pd.DataFrame, tw: pd.DataFrame):
    """既知ゾーンで水平GR→TypewellGR の線形キャリブ係数 (a,b) と相関を返す。"""
    tvt = hw["TVT"].to_numpy(float) if "TVT" in hw.columns else hw["TVT_input"].to_numpy(float)
    gr = hw["GR"].to_numpy(float)
    known = ~eval_mask(hw)
    grid, twg = typewell_interp(tw)
    if grid.size == 0:
        return 1.0, 0.0, np.nan
    kt, kg = tvt[known], gr[known]
    tw_at = np.interp(kt, grid, twg, left=np.nan, right=np.nan)
    m = np.isfinite(kg) & np.isfinite(tw_at)
    if m.sum() < 20:
        return 1.0, 0.0, np.nan
    a, b = np.polyfit(kg[m], tw_at[m], 1)
    corr = float(np.corrcoef(kg[m], tw_at[m])[0, 1])
    return float(a), float(b), corr


# ----------------------------------------------------------------------
# 全坑井インデックス(マップ・近傍・統計)
# ----------------------------------------------------------------------
_INDEX_COLS = ["MD", "X", "Y", "Z", "GR", "TVT", "TVT_input"]


def _summarize_well(well: str, split: str):
    """1坑井の要約スカラ + 間引き軌跡を返す。"""
    try:
        df = pd.read_csv(INPUT / split / f"{well}__horizontal_well.csv")
    except Exception:
        return None, None
    cols = {c: df[c].to_numpy(float) for c in _INDEX_COLS if c in df.columns}
    md = cols.get("MD", np.array([]))
    x = cols.get("X", np.full(len(df), np.nan))
    y = cols.get("Y", np.full(len(df), np.nan))
    tvt = cols.get("TVT")
    tin = cols.get("TVT_input", np.full(len(df), np.nan))
    n = len(df)
    em = np.isnan(tin)
    az = azimuth_rad(x, y)
    # 評価ゾーン重心(マップ・近傍の代表点)
    if em.any():
        cx, cy = float(np.nanmean(x[em])), float(np.nanmean(y[em]))
        ps_md = float(md[em][0]) if md.size else np.nan
        ps_idx = int(np.where(em)[0][0])
    else:
        cx, cy = float(np.nanmean(x)), float(np.nanmean(y))
        ps_md, ps_idx = np.nan, -1
    # TVT レベル / offset(訓練のみ)
    tvt_level = last_known = offset = np.nan
    if tvt is not None and em.any() and (~em).any():
        e_ok = em & np.isfinite(tvt)
        if e_ok.any():
            tvt_level = float(np.nanmean(tvt[e_ok]))
        kt = tvt[~em]
        kt = kt[np.isfinite(kt)]
        if kt.size:
            last_known = float(kt[-1])
            if np.isfinite(tvt_level):
                offset = tvt_level - last_known
    row = dict(
        well=well, split=split, n_rows=n,
        md_min=float(md.min()) if md.size else np.nan,
        md_max=float(md.max()) if md.size else np.nan,
        well_len=float(md.max() - md.min()) if md.size else np.nan,
        ps_md=ps_md, ps_idx=ps_idx, n_eval=int(em.sum()),
        azimuth_deg=float(np.degrees(az)),
        heel_x=float(x[0]) if np.isfinite(x).any() else np.nan,
        heel_y=float(y[0]) if np.isfinite(y).any() else np.nan,
        toe_x=float(x[-1]) if np.isfinite(x).any() else np.nan,
        toe_y=float(y[-1]) if np.isfinite(y).any() else np.nan,
        cx=cx, cy=cy,
        tvt_level=tvt_level, last_known_tvt=last_known, offset=offset,
        gr_nan=float(np.isnan(cols.get("GR", np.array([np.nan]))).mean()),
    )
    # 間引き軌跡(マップ用)
    step = max(1, n // 150)
    sel = np.arange(0, n, step)
    track = pd.DataFrame({"well": well, "split": split, "x": x[sel], "y": y[sel]})
    return row, track


def build_index(split: str = "train", use_cache: bool = True):
    """split 内の全坑井インデックス (index_df, tracks_df) を構築・キャッシュ。"""
    idx_path = CACHE / f"index_{split}.parquet"
    trk_path = CACHE / f"tracks_{split}.parquet"
    if use_cache and idx_path.exists() and trk_path.exists():
        return pd.read_parquet(idx_path), pd.read_parquet(trk_path)
    rows, tracks = [], []
    for w in list_wells(split):
        row, track = _summarize_well(w, split)
        if row is not None:
            rows.append(row)
            tracks.append(track)
    index_df = pd.DataFrame(rows)
    tracks_df = pd.concat(tracks, ignore_index=True) if tracks else pd.DataFrame(columns=["well", "split", "x", "y"])
    try:
        index_df.to_parquet(idx_path)
        tracks_df.to_parquet(trk_path)
    except Exception:
        pass
    return index_df, tracks_df


def nearest_wells(index_df: pd.DataFrame, well: str, k: int = 6) -> pd.DataFrame:
    """評価ゾーン重心(cx,cy)のユークリッド距離で近い坑井を返す(自分を除く)。"""
    if well not in set(index_df["well"]):
        return index_df.iloc[0:0].assign(dist=[])
    me = index_df.loc[index_df["well"] == well].iloc[0]
    d = np.hypot(index_df["cx"] - me["cx"], index_df["cy"] - me["cy"])
    out = index_df.assign(dist=d)
    out = out[out["well"] != well].sort_values("dist")
    return out.head(k).reset_index(drop=True)
