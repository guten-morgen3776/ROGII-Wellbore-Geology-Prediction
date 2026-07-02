"""exp175 — public-test 集合/分布の逆推定 共通ライブラリ。

per_well6.csv (exp169) の 6-arm force-hidden 残差 Gram 対角 g_i_i を per-well SSE として使う。
pooled RMSE(部分集合 S) = sqrt( sum_{i in S} g_aa_i / sum_{i in S} n_i )。

ARM 順: 0 base(exp160 PF), 1 combined(exp166), 2 beam, 3 selector(exp166),
        4 pers(persistence), 5 uk(exp117 augment offset-UK)。

LB(public ≈52井)実測:
  base 8.929 / combined 9.153 / selector 8.670 / pers 15.883 / uk 11.523
  (beam は単独提出なし → LB ターゲットから除外, 特徴付けには使う)
CV(773 honest, Gram で再現確認済):
  base 10.7248 / combined 10.5195 / beam 15.6972 / selector 10.1683 / pers 15.9099 / uk 10.6217
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))

ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk']
# LB targets (public ~52 wells). None = never submitted standalone.
LB = {'base': 8.929, 'combined': 9.153, 'beam': None,
      'selector': 8.670, 'pers': 15.883, 'uk': 11.523}
# arms used as inversion constraints (those with a real standalone LB)
TARGET_ARMS = ['base', 'combined', 'selector', 'pers', 'uk']
N_PUBLIC = 52  # public LB ≈ 26% of 200 test wells


def load():
    """Return DataFrame with per-well n, code, z_span, SSE per arm (sse_<arm>),
    MSE per arm (mse_<arm>), joined with geography (well_features) and
    PF-divergence (exp119) properties."""
    p = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp169', 'per_well6.csv'))
    for i, a in enumerate(ARMS):
        p[f'sse_{a}'] = p[f'g_{i}_{i}']
        p[f'mse_{a}'] = p[f'g_{i}_{i}'] / p['n']
    keep = ['wid', 'n', 'code', 'z_span', 'fold', 'uk_align'] + \
           [f'sse_{a}' for a in ARMS] + [f'mse_{a}' for a in ARMS]
    p = p[keep].copy()

    wf = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp116', 'well_features.csv'))
    wfcols = ['case', 'grp', 'x_heel', 'y_heel', 'x_mid', 'y_mid', 'lat_len',
              'azimuth', 'md_min', 'md_max', 'gr_mean', 'ps_x', 'ps_y', 'ps_z',
              'ps_md', 'n_eval', 'tw_span', 'tw_n', 'dip_deg', 'r2_full',
              'var_ratio_lat', 'lat_frac']
    wf = wf[wfcols].rename(columns={'case': 'wid'})
    # PS distance = how far eval zone extends past PS (md_max - ps_md)
    wf['ps_dist'] = wf['md_max'] - wf['ps_md']
    p = p.merge(wf, on='wid', how='left')

    t = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp119', 'exp119_train_table.csv'))
    tcols = ['wid', 'seedstd_mean', 'seedstd_max', 'seedstd_p90', 'disagree_rms',
             'sel_std', 'uk_std', 'alias_frac', 'alias_modes', 'tortuosity',
             'zdip_eval', 'z_curv_eval', 'gr_std_eval', 'md_eval_span',
             'tw_covers_band', 'tw_margin_lo', 'tw_margin_hi', 'tw_gr_range']
    t = t[tcols]
    p = p.merge(t, on='wid', how='left')
    return p


def pooled_rmse(sse, n):
    """pooled RMSE = sqrt(sum sse / sum n)."""
    return np.sqrt(sse.sum() / n.sum())


def arm_matrix(df, arms=ARMS):
    """Return (SSE[nwell,narm], n[nwell]) numpy arrays."""
    sse = np.column_stack([df[f'sse_{a}'].values for a in arms])
    n = df['n'].values.astype(float)
    return sse, n


def subset_rmse(sse, n, mask, arms_idx=None):
    """pooled RMSE per arm over boolean/weight mask (weights on wells)."""
    w = mask.astype(float)
    num = (sse * w[:, None]).sum(axis=0)
    den = (n * w).sum()
    return np.sqrt(num / den)
