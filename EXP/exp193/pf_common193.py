"""
exp193 共有: exp160 の prep_well を土台に、PF 遷移の物理補正候補に必要な追加配列を付与する。

追加フィールド(すべて eval ゾーン長 n または スカラ):
  x_v, y_v      : eval ゾーンの X,Y(azimuth / 水平変位方向用)
  dm_v[i]       : max(MD[i]-MD[i-1], 1.0)  (prev は i=0 で last_MD) = PF ループの dm と厳密一致
  dz_v[i]       : Z[i]-Z[i-1]              (prev は i=0 で last_Z)
  dhoriz_v[i]   : sqrt(max(dm_v^2 - dz_v^2, eps)) = 水平変位(X,Y 不要で MD/Z から復元)
  dxy_v[i]      : sqrt(dX^2+dY^2)          (X,Y からの厳密水平変位; dhoriz_v との一致確認用)
  ir_horiz      : median((dTVT_input+dZ)/dHoriz) over 末尾30 known = dEGFDL/dHoriz(dhoriz motion 用の init rate)

base 配列(md_v, z_v, gr_v, tw_*, gs, last_*, ir, lo, hi, true)は exp160 と bit 一致
(=baseline が exp011 と厳密一致する保証)。
"""
import os
import sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "exp160"))
sys.path.insert(0, _EXP160)

from pf_common import (  # noqa: E402  (exp160 の正準 prep/loader/定数を再利用)
    prep_well as _prep_base,
    load_well,
    train_dir,
    find_input_dir,
    list_train_wells,
    MOM, VN, PN, RP, RR, RESAMP,
)

_EPS = 1e-6


def prep_well193(wid, base=None):
    S = _prep_base(wid, base)
    if S is None:
        return None
    base = base or train_dir()
    hw, _tw = load_well(wid, base)

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]

    x_v = ev["X"].values.astype(np.float64)
    y_v = ev["Y"].values.astype(np.float64)

    md = S["md_v"]
    z = S["z_v"]
    prev_md = np.concatenate([[S["last_MD"]], md[:-1]])
    prev_z = np.concatenate([[S["last_Z"]], z[:-1]])
    dm_v = np.maximum(md - prev_md, 1.0)          # PF ループの dm と一致
    dz_v = z - prev_z
    dhoriz_v = np.sqrt(np.maximum(dm_v ** 2 - dz_v ** 2, _EPS))

    # X,Y からの厳密水平変位(検算用; 先頭は last の X,Y が無いので dhoriz_v[0] で代用)
    last_x = float(kn.iloc[-1]["X"])
    last_y = float(kn.iloc[-1]["Y"])
    prev_x = np.concatenate([[last_x], x_v[:-1]])
    prev_y = np.concatenate([[last_y], y_v[:-1]])
    dxy_v = np.sqrt((x_v - prev_x) ** 2 + (y_v - prev_y) ** 2)

    # ir_horiz: dEGFDL/dHoriz over 末尾30 known
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values)
    dz = np.diff(tail["Z"].values)
    dmk = np.diff(tail["MD"].values)
    dhk = np.sqrt(np.maximum(dmk ** 2 - dz ** 2, _EPS))
    m = dmk > 0
    ir_horiz = float(np.median(((dt + dz)[m]) / dhk[m])) if m.sum() >= 3 else 0.0

    # mu_g: flat-TVT rate attractor。dTVT->0 に必要な rate は g=dz/dm(pos が Z に追従=TVT一定)。
    # baseline は rate->0(=pos-freeze)へ revert するため TVT が -Σdz だけ一方向 drift する(exp151 -7.7ft)。
    # 既知 Z から trailing rolling-median(window30) の dz/dm を作り attractor に据える(eval でも Z 既知=leak-free)。
    kn31 = kn.tail(31)
    dzk_all = np.diff(kn31["Z"].values)
    dmk_all = np.maximum(np.diff(kn31["MD"].values), 1.0)
    gk = dzk_all / dmk_all if len(dzk_all) else np.array([0.0])   # 末尾 known の flat-TVT rate
    g_eval = dz_v / dm_v                                          # eval-zone per-step(dm≡1 → ≈ dz_v)
    g_full = np.concatenate([gk, g_eval])
    mu_g = pd.Series(g_full).rolling(30, min_periods=1).median().values[len(gk):].astype(np.float64)

    mu_g_raw = (dz_v / dm_v).astype(np.float64)   # 生 flat-TVT rate(dm≡1 → =dz_v, 平滑なし・当step厳密)

    S.update(
        x_v=x_v, y_v=y_v,
        dm_v=dm_v, dz_v=dz_v, dhoriz_v=dhoriz_v, dxy_v=dxy_v,
        ir_horiz=ir_horiz, mu_g=mu_g, mu_g_raw=mu_g_raw,
    )
    return S
