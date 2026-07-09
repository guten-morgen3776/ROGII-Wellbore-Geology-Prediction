"""
a1_richfeat — build a RICH set of leak-free per-well features (beyond the 8 provided).

All features here are TRUTH-INDEPENDENT (only use arm predictions pf/hgb/cnn/pers, geometry,
and group id). None use `target`. => valid as holdout-time gate inputs.

Point-level novelties (the interesting part):
  - per-well QUANTILES of pairwise |arm_a - arm_b| (q10/q50/q90/iqr) -> distribution of disagreement,
    not just its RMS.
  - "odd-one-out" fractions: per point, which of the 3 arms is farthest from the 3-arm median;
    per-well fraction each arm is the outlier. Hints WHICH arm to distrust in this well.
  - per-well correlation of each arm's local slope vs the others (are arms locally parallel?).
Ratios / logs / interactions of the base disagreements.
GROUP-level aggregates over grp (typewell id) of the leak-free per-well features.
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
import lib194 as L

CACHE = os.path.join(HERE, 'a1_richfeat.npz')


def _pointwise_per_well(D):
    """Per-well aggregates computed from per-POINT arm predictions (leak-free)."""
    A = D['A']; arms = A['arms']; well = A['well']
    pf, hgb, cnn = arms['pf'], arms['hgb'], arms['cnn']
    ab = np.abs(pf - hgb); ac = np.abs(pf - cnn); bc = np.abs(hgb - cnn)
    med = np.median(np.stack([pf, hgb, cnn], 1), axis=1)
    # odd-one-out: which arm is farthest from the 3-arm median at each point
    dpf = np.abs(pf - med); dhgb = np.abs(hgb - med); dcnn = np.abs(cnn - med)
    dstack = np.stack([dpf, dhgb, dcnn], 1)
    outlier = np.argmax(dstack, axis=1)          # 0/1/2
    is_pf_out = (outlier == 0).astype(np.float64)
    is_hgb_out = (outlier == 1).astype(np.float64)
    is_cnn_out = (outlier == 2).astype(np.float64)

    df = pd.DataFrame({'wid': well, 'ab': ab, 'ac': ac, 'bc': bc,
                       'pf_out': is_pf_out, 'hgb_out': is_hgb_out, 'cnn_out': is_cnn_out,
                       'dpf': dpf, 'dhgb': dhgb, 'dcnn': dcnn})
    g = df.groupby('wid', sort=False)
    out = {}
    for nm in ['ab', 'ac', 'bc']:
        q = g[nm].quantile([0.1, 0.5, 0.9]).unstack()
        out[f'{nm}_q10'] = q[0.1]; out[f'{nm}_q50'] = q[0.5]; out[f'{nm}_q90'] = q[0.9]
        out[f'{nm}_iqr'] = q[0.9] - q[0.1]
    for nm in ['pf_out', 'hgb_out', 'cnn_out']:
        out[nm + '_frac'] = g[nm].mean()
    # mean distance-to-median per arm (how outlying each arm is on average)
    for nm in ['dpf', 'dhgb', 'dcnn']:
        out[nm + '_mean'] = g[nm].mean()
    res = pd.DataFrame(out)
    # align to wid order
    res = res.reindex(pd.Index(D['wid']))
    return res.fillna(0.0)


def build(D=None, save=True):
    if D is None:
        D = L.load()
    feats = D['feats']; grp = D['grp']; wid = D['wid']
    base = {k: feats[k] for k in ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
                                  'n_eval', 'md_span', 'absdz_mean', 'dz_std']}
    F = dict(base)
    eps = 1e-6
    ab, ac, bc = base['dis_pf_hgb'], base['dis_pf_cnn'], base['dis_hgb_cnn']
    # ratios (which pair disagrees more -> which arm is the odd one)
    F['r_ab_bc'] = ab / (bc + eps)
    F['r_ac_bc'] = ac / (bc + eps)
    F['r_ab_ac'] = ab / (ac + eps)
    F['r_ab_sp'] = ab / (base['spread3'] + eps)
    F['r_ac_sp'] = ac / (base['spread3'] + eps)
    F['r_bc_sp'] = bc / (base['spread3'] + eps)
    # logs
    for k in ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3', 'n_eval', 'md_span', 'absdz_mean', 'dz_std']:
        F['log_' + k] = np.log1p(base[k])
    # interactions
    F['md_x_absdz'] = base['md_span'] * base['absdz_mean']
    F['n_x_spread'] = base['n_eval'] * base['spread3']
    F['dzstd_x_spread'] = base['dz_std'] * base['spread3']
    F['spread_per_md'] = base['spread3'] / (base['md_span'] + eps)

    # point-level per-well novelties
    pw = _pointwise_per_well(D)
    for c in pw.columns:
        F[c] = pw[c].values.astype(np.float64)
    # derived "which arm is the outlier" balance (leak-free) -> pf minus others outlier fraction
    F['pf_out_rel'] = F['pf_out_frac'] - (F['hgb_out_frac'] + F['cnn_out_frac']) / 2
    F['hgb_out_rel'] = F['hgb_out_frac'] - (F['pf_out_frac'] + F['cnn_out_frac']) / 2
    F['cnn_out_rel'] = F['cnn_out_frac'] - (F['pf_out_frac'] + F['hgb_out_frac']) / 2

    # GROUP-level aggregates over grp (typewell). leak-free (feature-only). NOTE: grp==fold so
    # these are group descriptors, not target-encoding. use mean & std of key disagreements.
    gdf = pd.DataFrame({'grp': grp})
    for k in ['spread3', 'dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'n_eval', 'absdz_mean']:
        gdf[k] = F[k]
    gg = gdf.groupby('grp')
    for k in ['spread3', 'dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'n_eval', 'absdz_mean']:
        gm = gg[k].transform('mean'); gs = gg[k].transform('std').fillna(0.0)
        F['grp_mean_' + k] = gm.values
        F['grp_std_' + k] = gs.values
        F['dev_grp_' + k] = (F[k] - gm.values)          # this well vs its group mean

    keys = list(F.keys())
    X = np.column_stack([np.asarray(F[k], float) for k in keys])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if save:
        np.savez(CACHE, X=X, keys=np.array(keys), wid=wid)
    return X, keys


if __name__ == '__main__':
    D = L.load()
    X, keys = build(D)
    print(f'rich features: {X.shape[1]} cols, {X.shape[0]} wells')
    for i, k in enumerate(keys):
        print(f'  {i:2d} {k}')
