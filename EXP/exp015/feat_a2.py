"""
exp015 family A2 — known-zone TVT_input KINEMATICS (motion-model reliability).

Hypothesis: the PF carries a motion prior learned from the known zone. If the well is
ALREADY wandering / accelerating / curving / nonlinear in the KNOWN zone near landing,
the motion prior is unreliable and the PF tends to "run away" into the eval zone (where
true TVT is ~flat). Such wells should be distrusted -> routed to persistence.

OBSERVABILITY: known-zone TVT_input is fully observable at test time (it is given up to PS).
We use ONLY known-zone TVT_input + MD. We never touch eval-zone hw['TVT'] (= label).
MD step is uniform 1.0 ft in the known zone for all 773 wells, so d(TVT)/d(MD) is well-defined.

Features (all built per-well, merged onto H.load_master() by 'wid'):

  Recent dip magnitude / level (is it still climbing/diving at landing?):
    kin_dip_last        : |mean dip over last 30 known pts|
    kin_dip_last20      : |mean dip over last 20|
    kin_dip_final1      : |single last-step dip| (TVT_in[-1]-TVT_in[-2])
    kin_dip_med_abs     : |median dip over whole known zone|

  Wander / variability of dip:
    kin_dip_std         : std of dip over whole known zone
    kin_dip_std_last    : std of dip over last 60
    kin_signchg_rate    : fraction of adjacent dip pairs that change sign (whole zone)
    kin_signchg_last    : same over last 100

  Curvature / acceleration (2nd difference, recent vs older slope):
    kin_curv_rms        : rms of 2nd difference of TVT_input (whole zone)
    kin_curv_last       : rms 2nd difference over last 60
    kin_accel           : |recent slope(last 30) - older slope(prev 30)|
    kin_accel_ratio     : |recent slope| / (|older slope| + eps)

  Trajectory range / linearity / predictability:
    kin_range_per_len   : (max-min of TVT_input) / known MD length
    kin_lin_r2          : R^2 of linear TVT_input ~ MD fit (high = predictable)
    kin_lin_resid_rms   : rms residual of that linear fit (ft)
    kin_lin_r2_last     : R^2 of linear fit over last 100 (local linearity near landing)
    kin_lin_resid_last  : rms residual of linear fit over last 100

  Deviation of recent motion from the bulk:
    kin_lastdip_vs_med  : |last-30 dip - median dip|  (is landing behaving unlike the well?)
    kin_endcurv         : signed-mag of curvature in last 30 (settling vs runaway)

We evaluate each with H.evaluate_feature(direction='auto') and the top few with
H.evaluate_combo vs seed_std_max.
"""
import os, glob, sys, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN_DIR = os.path.join(ROOT, 'input', 'train')

EPS = 1e-9


def _lin_r2_resid(x, y):
    """R^2 and rms residual of y~x linear fit. Returns (r2, resid_rms)."""
    if len(x) < 3:
        return np.nan, np.nan
    x = x - x.mean()
    sxx = float(np.dot(x, x))
    if sxx < EPS:
        return np.nan, np.nan
    slope = float(np.dot(x, y - y.mean())) / sxx
    yhat = y.mean() + slope * x
    resid = y - yhat
    ss_res = float(np.dot(resid, resid))
    ss_tot = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = 1.0 - ss_res / (ss_tot + EPS) if ss_tot > EPS else np.nan
    resid_rms = float(np.sqrt(ss_res / len(y)))
    return r2, resid_rms


def kin_one(wid):
    try:
        hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
        kn = hw[hw['TVT_input'].notna()]
        if len(kn) < 6:
            return dict(wid=wid, error='known<6')
        md = kn['MD'].values.astype(float)
        tvt = kn['TVT_input'].values.astype(float)
        n = len(tvt)
        length = float(md[-1] - md[0])

        # ---- dip = d(TVT)/d(MD) ----
        dmd = np.diff(md)
        dip = np.diff(tvt) / np.where(np.abs(dmd) < EPS, np.nan, dmd)
        dip = dip[np.isfinite(dip)]
        if len(dip) < 4:
            return dict(wid=wid, error='dip<4')

        def tail(a, k):
            return a[-k:] if len(a) > k else a

        med_dip = float(np.median(dip))

        # recent dip magnitude / level
        kin_dip_last   = float(abs(np.mean(tail(dip, 30))))
        kin_dip_last20 = float(abs(np.mean(tail(dip, 20))))
        kin_dip_final1 = float(abs(tvt[-1] - tvt[-2]))
        kin_dip_med_abs = float(abs(med_dip))

        # wander / variability
        kin_dip_std      = float(np.std(dip))
        kin_dip_std_last = float(np.std(tail(dip, 60)))
        sg = np.sign(dip)
        sg[sg == 0] = 1.0
        kin_signchg_rate = float(np.mean(sg[1:] != sg[:-1])) if len(sg) > 1 else 0.0
        sgl = tail(sg, 100)
        kin_signchg_last = float(np.mean(sgl[1:] != sgl[:-1])) if len(sgl) > 1 else 0.0

        # curvature / acceleration (2nd diff of TVT)
        curv = np.diff(tvt, 2)  # ~ d2 TVT / dMD2 since step=1
        kin_curv_rms  = float(np.sqrt(np.mean(curv ** 2)))
        kin_curv_last = float(np.sqrt(np.mean(tail(curv, 60) ** 2)))
        # recent vs older slope
        rec = tail(dip, 30); old_pool = dip[-60:-30] if len(dip) >= 60 else dip[:max(1, len(dip)-30)]
        slope_rec = float(np.mean(rec))
        slope_old = float(np.mean(old_pool)) if len(old_pool) else slope_rec
        kin_accel       = float(abs(slope_rec - slope_old))
        kin_accel_ratio = float(abs(slope_rec) / (abs(slope_old) + 0.01))

        # trajectory range / linearity
        kin_range_per_len = float((tvt.max() - tvt.min()) / (length + EPS))
        r2_all, resid_all = _lin_r2_resid(md, tvt)
        kin_lin_r2        = float(r2_all) if r2_all == r2_all else np.nan
        kin_lin_resid_rms = float(resid_all) if resid_all == resid_all else np.nan
        klast = min(100, n)
        r2_l, resid_l = _lin_r2_resid(md[-klast:], tvt[-klast:])
        kin_lin_r2_last   = float(r2_l) if r2_l == r2_l else np.nan
        kin_lin_resid_last = float(resid_l) if resid_l == resid_l else np.nan

        # recent motion vs bulk
        kin_lastdip_vs_med = float(abs(slope_rec - med_dip))
        # signed curvature settled in last 30 (mean of 2nd diff) magnitude
        kin_endcurv = float(abs(np.mean(tail(curv, 30))))

        return dict(
            wid=wid,
            kin_dip_last=kin_dip_last, kin_dip_last20=kin_dip_last20,
            kin_dip_final1=kin_dip_final1, kin_dip_med_abs=kin_dip_med_abs,
            kin_dip_std=kin_dip_std, kin_dip_std_last=kin_dip_std_last,
            kin_signchg_rate=kin_signchg_rate, kin_signchg_last=kin_signchg_last,
            kin_curv_rms=kin_curv_rms, kin_curv_last=kin_curv_last,
            kin_accel=kin_accel, kin_accel_ratio=kin_accel_ratio,
            kin_range_per_len=kin_range_per_len,
            kin_lin_r2=kin_lin_r2, kin_lin_resid_rms=kin_lin_resid_rms,
            kin_lin_r2_last=kin_lin_r2_last, kin_lin_resid_last=kin_lin_resid_last,
            kin_lastdip_vs_med=kin_lastdip_vs_med, kin_endcurv=kin_endcurv,
        )
    except Exception as ex:
        return dict(wid=wid, error=str(ex))


FEATS = ['kin_dip_last', 'kin_dip_last20', 'kin_dip_final1', 'kin_dip_med_abs',
         'kin_dip_std', 'kin_dip_std_last', 'kin_signchg_rate', 'kin_signchg_last',
         'kin_curv_rms', 'kin_curv_last', 'kin_accel', 'kin_accel_ratio',
         'kin_range_per_len', 'kin_lin_r2', 'kin_lin_resid_rms',
         'kin_lin_r2_last', 'kin_lin_resid_last', 'kin_lastdip_vs_med', 'kin_endcurv']


def build():
    wids = sorted(os.path.basename(f).split('__')[0]
                  for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    rows = []
    with ProcessPoolExecutor(max_workers=9) as ex:
        for r in ex.map(kin_one, wids):
            rows.append(r)
    ok = [r for r in rows if 'error' not in r]
    err = [r for r in rows if 'error' in r]
    ft = pd.DataFrame(ok)
    out = os.path.join(HERE, 'feat_a2_table.csv')
    ft.to_csv(out, index=False)
    print(f'built {len(ok)} ok, {len(err)} err -> {out}', flush=True)
    for r in err[:5]:
        print('  err', r['wid'], r['error'])
    return ft


def main():
    sys.path.insert(0, HERE)
    import harness as H
    df = H.load_master()
    ft = build()
    df = df.merge(ft, on='wid', how='left')
    print('grounding pooled PF', round(H.pooled(df.sse_pf, df.n), 4),
          'PERS', round(H.pooled(df.sse_pers, df.n), 4),
          'ORACLE', round(H.pooled(np.minimum(df.sse_pf, df.sse_pers), df.n), 4))

    res = []
    for c in FEATS:
        r = H.evaluate_feature(df, c, direction='auto')
        res.append(r)
    res.sort(key=lambda d: d['honest_mean'], reverse=True)
    print('\n=== per-feature (sorted by honest_mean) ===')
    print(f"{'col':22s} {'dir':5s} {'in_gain':>8s} {'hon_mean':>9s} {'hon_min':>8s} "
          f"{'sp_loss':>8s} {'sp_rmse':>8s} {'n_route':>7s}")
    for r in res:
        print(f"{r['col']:22s} {r['direction']:5s} {r['in_sample_gain']:8.4f} "
              f"{r['honest_mean']:9.4f} {r['honest_min']:8.4f} "
              f"{r['spearman_pf_loss']:8.3f} {r['spearman_rmse_pf']:8.3f} {r['n_routed']:7d}")

    print('\n=== combos with seed_std_max (high) for top features ===')
    for r in res[:4]:
        cmb = H.evaluate_combo(df, 'seed_std_max', 'high', r['col'], r['direction'])
        print(f"{r['col']:22s} combo_mean={cmb['combo_honest_mean']:+.4f} "
              f"combo_min={cmb['combo_honest_min']:+.4f} base_alone={cmb['base_alone_honest_mean']:+.4f} "
              f"increment={cmb['increment']:+.4f}")
    return df, res


if __name__ == '__main__':
    main()
