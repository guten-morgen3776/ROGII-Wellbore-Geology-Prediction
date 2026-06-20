#!/usr/bin/env python
"""exp089 — typewell-free な MD軸 1D系列の構築。

各坑井を MD でインデックスした 1D 系列にし、CNN の入力チャネルとターゲットを作る。
- 軸 = MD(stride で粗視化)。GR/幾何/既知TVT を「同じ MD で連動した」チャネルに。
- ターゲット = velocity(per-step ΔTVT)。モデルは velocity を出し、PS から cumsum で TVT 復元。
- leak-free: 真 TVT は train well の loss/採点のみ。評価ゾーンでは TVT_input(=NaN)を入力に混ぜない。

チャネルは「グループ」で出し分け(ablation 用):
  base  … md_from_ps, known_mask, tvt_input_rel(PS手前の既知 TVT の形=初期条件)  ← 常に入れる
  gr    … 井内zスコア GR + 多スケール ΔGR(σ=2/8/32ft)
  geom  … z_rel, dz/dMD(傾斜), x_rel, y_rel(評価ゾーンでも survey 既知)
marginal_GR = RMSE(base+geom) − RMSE(base+geom+gr) を測るのが本 exp の主目的。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]

TVT_SCALE = 40.0          # tvt 系を割って O(1) に
COORD_SCALE = 1000.0      # md/x/y を割る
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

    # --- 粗視化(stride) ---
    gr_f = _interp_fill(gr)
    md_c = _block_mean(md, stride)
    x_c = _block_mean(x, stride); y_c = _block_mean(y, stride); z_c = _block_mean(z, stride)
    gr_c = _block_mean(gr_f, stride)
    tvt_c = _block_mean(_interp_fill(tvt), stride)           # 真 TVT(粗)
    # 既知 TVT(PS手前のみ。評価側は NaN=未知 → 0 埋め + mask)
    tvt_in_known = np.where(known, tvt_in, np.nan)
    tvt_in_c = _block_mean(_interp_fill(tvt_in_known), stride)
    Lc = len(md_c)
    ps_c = int(np.abs(md_c - md_ps).argmin())

    # 井内 z スコア GR(評価ゾーン含む全長で標準化)
    gr_z = (gr_c - gr_c.mean()) / (gr_c.std() + 1e-9)

    def dscale(sig_ft):
        s = max(sig_ft / stride, 0.5)
        return gaussian_filter1d(gr_z, s, order=1)          # 平滑後の微分(=多スケール ΔGR)

    z_ps = z_c[ps_c]; x_ps = x_c[ps_c]; y_ps = y_c[ps_c]
    dz_dmd = np.gradient(z_c) / (np.gradient(md_c) + 1e-9)

    # known_mask: PS 以前 = 1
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
        "z_rel":  ((z_c - z_ps) / Z_SCALE).astype(np.float32),
        "dz_dmd": dz_dmd.astype(np.float32),
        "x_rel":  ((x_c - x_ps) / COORD_SCALE).astype(np.float32),
        "y_rel":  ((y_c - y_ps) / COORD_SCALE).astype(np.float32),
    }

    # 学習/採点用ターゲット(相対 TVT, 粗)
    tvt_rel_c = ((tvt_c - tvt_ps) / TVT_SCALE).astype(np.float32)   # 真 ΔTVT/40
    # future loss mask: PS より先 & 末尾の粗視化端を除く
    future_mask = (np.arange(Lc) > ps_c).astype(np.float32)
    future_mask[-1] = 0.0                                            # 端のブロック平均は不安定

    # 採点: 1ft 評価行(TVT_input NaN)の真 TVT と MD
    eval_rows = np.flatnonzero(ev_raw)
    eval_md = md[eval_rows]
    eval_true = tvt[eval_rows]
    ok = ~np.isnan(eval_true)
    eval_md, eval_true = eval_md[ok], eval_true[ok]

    return dict(
        case=case, stride=stride, Lc=Lc, ps_c=ps_c, tvt_ps=tvt_ps,
        md_c=md_c.astype(np.float32),
        chans=chans, tvt_rel_c=tvt_rel_c, future_mask=future_mask,
        eval_md=eval_md.astype(np.float64), eval_true=eval_true.astype(np.float64),
    )


# チャネルグループ定義(run_tcn.py から参照)
GROUPS = {
    "base": ["md_from_ps", "known_mask", "tvt_input_rel"],
    "gr":   ["gr_z", "dgr_s2", "dgr_s8", "dgr_s32"],
    "geom": ["z_rel", "dz_dmd", "x_rel", "y_rel"],
}


def stack_channels(seq, groups):
    """指定グループのチャネルを (C, L) に積む。base は常に含める。"""
    names = list(GROUPS["base"])
    for g in groups:
        if g in ("base",):
            continue
        names += GROUPS[g]
    arr = np.stack([seq["chans"][n] for n in names], axis=0)   # (C, L)
    return arr, names


def load_groups_csv():
    p = ROOT / "EDA" / "typewell_groups.csv"
    d = pd.read_csv(p)
    return dict(zip(d["case"], d["typewell_group"]))
