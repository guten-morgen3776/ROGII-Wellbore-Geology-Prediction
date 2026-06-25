#!/usr/bin/env python
"""exp123 — exp089 の typewell-free 系列ビルダーを pos(=Z+TVT)追従用に拡張。

exp089 からの追加(後方互換・チャネルは同一):
  - z_c(coarse Z, ft) / z_ps / pos_ps を seq dict に保持(pos 復元・運動モデル傾き用)。
  - tvt_in_c(coarse 既知TVT入力, PS手前は真値)を保持(s_tvt / s_pos の直線fit用)。
  - eval_z(1ft 評価行の真 Z)を保持(pos→TVT 復元で平滑誤差を避け真Zを引く)。
チャネルグループ(base/gr/geom)・正規化・mask は exp089 と完全一致。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]

TVT_SCALE = 40.0          # tvt/pos 系を割って O(1) に
COORD_SCALE = 1000.0
Z_SCALE = 100.0


def _block_mean(a, stride):
    n = (len(a) // stride) * stride
    if n == 0:
        return a[:1].astype(float)
    return a[:n].reshape(-1, stride).mean(1)


def _interp_fill(a):
    return pd.Series(a).interpolate().bfill().ffill().to_numpy()


def load_seq(case: str, split_dir: Path, stride: int = 4):
    """1 坑井 -> 系列 dict。失敗時 None。"""
    h = pd.read_csv(split_dir / f"{case}__horizontal_well.csv")
    md = h["MD"].to_numpy(float)
    x, y, z = h["X"].to_numpy(float), h["Y"].to_numpy(float), h["Z"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)              # 真 TVT(採点/学習 loss 専用)
    tvt_in = h["TVT_input"].to_numpy(float)     # 既知 TVT(PS まで), 評価ゾーンは NaN

    known = ~np.isnan(tvt_in)
    ev_raw = np.isnan(tvt_in)
    if known.sum() < 4 or known.all() or ev_raw.sum() < 5 or np.isnan(tvt).all():
        return None
    ps = int(np.flatnonzero(known)[-1])
    tvt_ps = float(tvt_in[ps])
    md_ps = float(md[ps])
    z_ps = float(z[ps])

    # --- 粗視化(stride) ---
    gr_f = _interp_fill(gr)
    md_c = _block_mean(md, stride)
    x_c = _block_mean(x, stride); y_c = _block_mean(y, stride); z_c = _block_mean(z, stride)
    gr_c = _block_mean(gr_f, stride)
    tvt_c = _block_mean(_interp_fill(tvt), stride)           # 真 TVT(粗)
    tvt_in_known = np.where(known, tvt_in, np.nan)
    tvt_in_c = _block_mean(_interp_fill(tvt_in_known), stride)
    Lc = len(md_c)
    ps_c = int(np.abs(md_c - md_ps).argmin())

    gr_z = (gr_c - gr_c.mean()) / (gr_c.std() + 1e-9)

    def dscale(sig_ft):
        s = max(sig_ft / stride, 0.5)
        return gaussian_filter1d(gr_z, s, order=1)

    z_ps_c = z_c[ps_c]; x_ps = x_c[ps_c]; y_ps = y_c[ps_c]
    dz_dmd = np.gradient(z_c) / (np.gradient(md_c) + 1e-9)
    known_c = (np.arange(Lc) <= ps_c).astype(np.float32)

    chans = {
        # base(常用)
        "md_from_ps":   ((md_c - md_ps) / COORD_SCALE).astype(np.float32),
        "known_mask":   known_c,
        "tvt_input_rel": np.where(np.arange(Lc) <= ps_c,
                                  (tvt_in_c - tvt_ps) / TVT_SCALE, 0.0).astype(np.float32),
        # gr グループ
        "gr_z":   gr_z.astype(np.float32),
        "dgr_s2":  dscale(2).astype(np.float32),
        "dgr_s8":  dscale(8).astype(np.float32),
        "dgr_s32": dscale(32).astype(np.float32),
        # geom グループ
        "z_rel":  ((z_c - z_ps_c) / Z_SCALE).astype(np.float32),
        "dz_dmd": dz_dmd.astype(np.float32),
        "x_rel":  ((x_c - x_ps) / COORD_SCALE).astype(np.float32),
        "y_rel":  ((y_c - y_ps) / COORD_SCALE).astype(np.float32),
    }

    tvt_rel_c = ((tvt_c - tvt_ps) / TVT_SCALE).astype(np.float32)   # 真 ΔTVT/40
    future_mask = (np.arange(Lc) > ps_c).astype(np.float32)
    future_mask[-1] = 0.0

    # 採点: 1ft 評価行(TVT_input NaN)の真 TVT / MD / Z
    eval_rows = np.flatnonzero(ev_raw)
    eval_md = md[eval_rows]; eval_true = tvt[eval_rows]; eval_zz = z[eval_rows]
    ok = ~np.isnan(eval_true)
    eval_md, eval_true, eval_zz = eval_md[ok], eval_true[ok], eval_zz[ok]

    return dict(
        case=case, stride=stride, Lc=Lc, ps_c=ps_c,
        tvt_ps=tvt_ps, z_ps=z_ps, pos_ps=tvt_ps + z_ps,
        md_c=md_c.astype(np.float32), md_ps=md_ps,
        z_c=z_c.astype(np.float32),                 # coarse Z(ft) — pos 復元用
        tvt_in_c=tvt_in_c.astype(np.float32),       # coarse 既知TVT入力(PS手前=真値) — 傾きfit用
        chans=chans, tvt_rel_c=tvt_rel_c, future_mask=future_mask,
        eval_md=eval_md.astype(np.float64), eval_true=eval_true.astype(np.float64),
        eval_z=eval_zz.astype(np.float64),
    )


def motion_slopes(seq, dip_window_ft: float):
    """PS直前 dip_window_ft の既知系列を直線fit → 運動モデル傾き(ft/ft)。

    s_tvt = 既知 TVT_input の傾き / s_pos = 既知 pos(=TVT_input+Z) の傾き。
    既知が短い場合は窓を縮める。失敗時は 0(=定数=persistence/定数pos に縮退)。
    """
    ps_c = seq["ps_c"]; md_c = seq["md_c"]
    if ps_c < 2:
        return 0.0, 0.0
    md_ps = md_c[ps_c]
    sel = (md_c <= md_ps) & (md_c >= md_ps - dip_window_ft)
    idx = np.flatnonzero(sel)
    if len(idx) < 3:
        idx = np.arange(max(0, ps_c - 2), ps_c + 1)
    mm = md_c[idx]
    tvt_k = seq["tvt_in_c"][idx]
    pos_k = tvt_k + seq["z_c"][idx]
    try:
        s_tvt = float(np.polyfit(mm, tvt_k, 1)[0])
        s_pos = float(np.polyfit(mm, pos_k, 1)[0])
    except Exception:
        return 0.0, 0.0
    return s_tvt, s_pos


GROUPS = {
    "base": ["md_from_ps", "known_mask", "tvt_input_rel"],
    "gr":   ["gr_z", "dgr_s2", "dgr_s8", "dgr_s32"],
    "geom": ["z_rel", "dz_dmd", "x_rel", "y_rel"],
}


def stack_channels(seq, groups):
    names = list(GROUPS["base"])
    for g in groups:
        if g in ("base",):
            continue
        names += GROUPS[g]
    arr = np.stack([seq["chans"][n] for n in names], axis=0)
    return arr, names


def load_groups_csv():
    p = ROOT / "EDA" / "typewell_groups.csv"
    d = pd.read_csv(p)
    return dict(zip(d["case"], d["typewell_group"]))
