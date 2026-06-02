"""
exp015 feat_a4 — Family: eval-zone OBSERVABLE GR & geometry regime-shift signals.

At TEST time we observe, for ALL rows (incl. eval zone): MD, X, Y, Z, GR, and the typewell.
We do NOT observe eval-zone TVT (the label). So every feature here uses only:
  - eval-zone GR / MD / X / Y / Z   (observable!)
  - known-zone GR / MD / X / Y / Z / TVT_input  (observable)
  - the typewell (TVT, GR, Geology) (observable)
NONE uses hw['TVT'] in the eval zone, nor any df label column.

Hypothesis: when the eval-zone GR / geometry leaves the regime established in the known
zone, geology is changing -> persistence may break, but the PF (anchored on known-zone
calibration) may break MORE. We engineer per-well "regime-shift" indicators and let the
honest harness decide which (and which direction) flags PF-distrust.

Feature groups:
  A) eval-zone GR dispersion / level vs known-zone GR (new lithology / mean shift)
  B) fraction of eval GR outside known-GR support ([min,max] and [p5,p95]) -> novelty
  C) KS distance + standardized mean shift between eval & known GR distributions
  D) eval-zone GR lag-1 autocorrelation (texture change) + roughness
  E) eval-zone size: n_eval, n_eval/n_known
  F) eval-zone geometry: Z trend/range, |dZ/dMD| (dip change), curvature, XY path turn
  G) MD step regularity (sampling irregularity)
  H) does eval-zone GR fall in the typewell-tracked GR range? frac outside tw [p5,p95]
     and frac of eval GR that even has a TVT match in the typewell GR band.
"""
import os, glob, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN_DIR = os.path.join(ROOT, 'input', 'train')


def load_well(wid):
    hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__typewell.csv'))
    return hw, tw


def _autocorr1(x):
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom <= 0:
        return np.nan
    return float(np.dot(x[:-1], x[1:]) / denom)


def _safe(a):
    return a[np.isfinite(a)]


def feat_one(wid):
    try:
        hw, tw = load_well(wid)
        kn = hw[hw['TVT_input'].notna()]
        ev = hw[hw['TVT_input'].isna()]
        n_known = int(len(kn)); n_eval = int(len(ev))
        if n_eval == 0 or n_known == 0:
            return dict(wid=wid, error='no eval or no known')

        out = dict(wid=wid)

        # ---------- GR arrays (OBSERVABLE in both zones) ----------
        gr_k = kn['GR'].values.astype(float)
        gr_e = ev['GR'].values.astype(float)
        gk = _safe(gr_k); ge = _safe(gr_e)

        # ---- A) eval GR dispersion / level vs known ----
        if len(ge) >= 2:
            out['ev_gr_std'] = float(np.std(ge))
            out['ev_gr_iqr'] = float(np.percentile(ge, 75) - np.percentile(ge, 25))
            out['ev_gr_range'] = float(np.percentile(ge, 95) - np.percentile(ge, 5))
            out['ev_gr_mean'] = float(np.mean(ge))
        else:
            out['ev_gr_std'] = out['ev_gr_iqr'] = out['ev_gr_range'] = out['ev_gr_mean'] = np.nan

        if len(gk) >= 2 and len(ge) >= 2:
            kstd = np.std(gk); kmean = np.mean(gk)
            kiqr = np.percentile(gk, 75) - np.percentile(gk, 25)
            # ratio of eval dispersion to known dispersion (texture broadening)
            out['gr_std_ratio'] = float(np.std(ge) / kstd) if kstd > 1e-9 else np.nan
            out['gr_iqr_ratio'] = float((np.percentile(ge, 75) - np.percentile(ge, 25)) / kiqr) if kiqr > 1e-9 else np.nan
            # standardized mean shift |mean_e - mean_k| / std_k  (Cohen-d-like)
            out['gr_mean_shift_z'] = float(abs(np.mean(ge) - kmean) / kstd) if kstd > 1e-9 else np.nan
            out['gr_mean_shift_abs'] = float(abs(np.mean(ge) - kmean))
            # median shift standardized by known IQR
            out['gr_med_shift_iqr'] = float(abs(np.median(ge) - np.median(gk)) / kiqr) if kiqr > 1e-9 else np.nan
        else:
            for c in ['gr_std_ratio', 'gr_iqr_ratio', 'gr_mean_shift_z',
                      'gr_mean_shift_abs', 'gr_med_shift_iqr']:
                out[c] = np.nan

        # ---- B) fraction of eval GR outside known-GR support (novelty) ----
        if len(gk) >= 5 and len(ge) >= 1:
            kmin, kmax = gk.min(), gk.max()
            kp5, kp95 = np.percentile(gk, 5), np.percentile(gk, 95)
            kp1, kp99 = np.percentile(gk, 1), np.percentile(gk, 99)
            out['ev_gr_oob_minmax'] = float(((ge < kmin) | (ge > kmax)).mean())
            out['ev_gr_oob_p5p95'] = float(((ge < kp5) | (ge > kp95)).mean())
            out['ev_gr_oob_p1p99'] = float(((ge < kp1) | (ge > kp99)).mean())
            # how far the most-novel eval GR pushes beyond known support, in known-std units
            kstd = np.std(gk)
            if kstd > 1e-9:
                excess_hi = max(0.0, (ge.max() - kmax) / kstd)
                excess_lo = max(0.0, (kmin - ge.min()) / kstd)
                out['ev_gr_max_excess_z'] = float(max(excess_hi, excess_lo))
            else:
                out['ev_gr_max_excess_z'] = np.nan
        else:
            for c in ['ev_gr_oob_minmax', 'ev_gr_oob_p5p95', 'ev_gr_oob_p1p99', 'ev_gr_max_excess_z']:
                out[c] = np.nan

        # ---- C) KS distance between eval & known GR distributions ----
        if len(gk) >= 5 and len(ge) >= 5:
            grid = np.unique(np.concatenate([gk, ge]))
            cdf_k = np.searchsorted(np.sort(gk), grid, side='right') / len(gk)
            cdf_e = np.searchsorted(np.sort(ge), grid, side='right') / len(ge)
            out['gr_ks'] = float(np.max(np.abs(cdf_k - cdf_e)))
            # pooled-std-standardized Wasserstein-1 proxy via mean abs diff of sorted quantiles
            qs = np.linspace(0.05, 0.95, 19)
            qk = np.quantile(gk, qs); qe = np.quantile(ge, qs)
            pooled_std = np.std(np.concatenate([gk, ge]))
            out['gr_w1_z'] = float(np.mean(np.abs(qk - qe)) / pooled_std) if pooled_std > 1e-9 else np.nan
        else:
            out['gr_ks'] = out['gr_w1_z'] = np.nan

        # ---- D) eval-zone GR lag-1 autocorr + roughness ----
        out['ev_gr_ac1'] = _autocorr1(gr_e)
        out['kn_gr_ac1'] = _autocorr1(gr_k)
        a_e = out['ev_gr_ac1']; a_k = out['kn_gr_ac1']
        out['gr_ac1_drop'] = float(a_k - a_e) if (a_e == a_e and a_k == a_k) else np.nan
        # roughness = mean abs lag-1 diff (per-ft GR variability); ratio eval/known
        if len(ge) >= 3:
            out['ev_gr_rough'] = float(np.mean(np.abs(np.diff(ge))))
        else:
            out['ev_gr_rough'] = np.nan
        if len(gk) >= 3 and out['ev_gr_rough'] == out['ev_gr_rough']:
            rk = np.mean(np.abs(np.diff(gk)))
            out['gr_rough_ratio'] = float(out['ev_gr_rough'] / rk) if rk > 1e-9 else np.nan
        else:
            out['gr_rough_ratio'] = np.nan
        # eval GR NaN fraction (missing-data regime; observable)
        out['ev_gr_nan_frac'] = float(np.isnan(gr_e).mean())
        out['kn_gr_nan_frac'] = float(np.isnan(gr_k).mean())
        out['gr_nan_shift'] = out['ev_gr_nan_frac'] - out['kn_gr_nan_frac']

        # ---- E) eval-zone size ----
        out['n_eval_f'] = float(n_eval)
        out['n_known_f'] = float(n_known)
        out['eval_known_ratio'] = float(n_eval / n_known) if n_known > 0 else np.nan
        out['log_eval_known_ratio'] = float(np.log((n_eval + 1) / (n_known + 1)))
        out['eval_frac'] = float(n_eval / (n_eval + n_known))

        # ---- F) eval-zone geometry (Z / MD / XY) ----
        md_e = ev['MD'].values.astype(float)
        z_e = ev['Z'].values.astype(float)
        md_k = kn['MD'].values.astype(float)
        z_k = kn['Z'].values.astype(float)
        # eval Z range and trend (slope of Z vs MD = vertical dip in TVD/MD)
        if len(md_e) >= 3 and np.isfinite(z_e).all():
            out['ev_z_range'] = float(z_e.max() - z_e.min())
            # robust slope via least squares
            A = np.vstack([md_e - md_e.mean(), np.ones_like(md_e)]).T
            try:
                coef = np.linalg.lstsq(A, z_e, rcond=None)[0]
                out['ev_z_slope'] = float(coef[0])
                out['ev_z_slope_abs'] = float(abs(coef[0]))
            except Exception:
                out['ev_z_slope'] = out['ev_z_slope_abs'] = np.nan
            # |dZ/dMD| stats (point-wise dip variability)
            dz = np.diff(z_e); dm = np.diff(md_e)
            slope_pt = dz / np.where(np.abs(dm) < 1e-9, np.nan, dm)
            slope_pt = _safe(slope_pt)
            out['ev_dzdmd_mean'] = float(np.mean(np.abs(slope_pt))) if len(slope_pt) else np.nan
            out['ev_dzdmd_max'] = float(np.max(np.abs(slope_pt))) if len(slope_pt) else np.nan
            out['ev_dzdmd_std'] = float(np.std(slope_pt)) if len(slope_pt) >= 2 else np.nan
            # curvature: std of 2nd difference of Z (geometry bending in eval)
            if len(z_e) >= 4:
                out['ev_z_curv'] = float(np.std(np.diff(z_e, 2)))
            else:
                out['ev_z_curv'] = np.nan
        else:
            for c in ['ev_z_range', 'ev_z_slope', 'ev_z_slope_abs', 'ev_dzdmd_mean',
                      'ev_dzdmd_max', 'ev_dzdmd_std', 'ev_z_curv']:
                out[c] = np.nan
        # known-zone Z slope, and the CHANGE in dip from known to eval (regime shift in geometry)
        if len(md_k) >= 3 and np.isfinite(z_k).all():
            Ak = np.vstack([md_k - md_k.mean(), np.ones_like(md_k)]).T
            try:
                ck = np.linalg.lstsq(Ak, z_k, rcond=None)[0]
                out['kn_z_slope'] = float(ck[0])
            except Exception:
                out['kn_z_slope'] = np.nan
        else:
            out['kn_z_slope'] = np.nan
        if out.get('ev_z_slope') == out.get('ev_z_slope') and out.get('kn_z_slope') == out.get('kn_z_slope'):
            out['z_slope_change_abs'] = float(abs(out['ev_z_slope'] - out['kn_z_slope']))
        else:
            out['z_slope_change_abs'] = np.nan
        # known-zone Z roughness vs eval-zone Z roughness (geometry texture)
        if len(z_k) >= 3 and len(z_e) >= 3:
            rk = np.mean(np.abs(np.diff(z_k))); re = np.mean(np.abs(np.diff(z_e)))
            out['z_rough_ratio'] = float(re / rk) if rk > 1e-9 else np.nan
        else:
            out['z_rough_ratio'] = np.nan
        # XY path: total turn (cumulative heading change) in eval vs path length
        x_e = ev['X'].values.astype(float); y_e = ev['Y'].values.astype(float)
        if len(x_e) >= 4 and np.isfinite(x_e).all() and np.isfinite(y_e).all():
            dx = np.diff(x_e); dy = np.diff(y_e)
            seg = np.hypot(dx, dy)
            ang = np.arctan2(dy, dx)
            dang = np.diff(ang)
            dang = (dang + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi,pi]
            out['ev_xy_turn'] = float(np.sum(np.abs(dang)))
            plen = seg.sum()
            out['ev_xy_turn_per_ft'] = float(np.sum(np.abs(dang)) / plen) if plen > 1e-9 else np.nan
        else:
            out['ev_xy_turn'] = out['ev_xy_turn_per_ft'] = np.nan

        # ---- G) MD step regularity (sampling irregularity in eval) ----
        if len(md_e) >= 3:
            steps = np.diff(md_e)
            out['ev_md_step_std'] = float(np.std(steps))
            out['ev_md_step_cv'] = float(np.std(steps) / np.mean(steps)) if np.mean(steps) > 1e-9 else np.nan
            out['ev_md_step_maxgap'] = float(np.max(steps))
        else:
            out['ev_md_step_std'] = out['ev_md_step_cv'] = out['ev_md_step_maxgap'] = np.nan

        # ---- H) eval GR vs typewell-tracked GR band ----
        tw_grv = tw['GR'].dropna().values.astype(float)
        if len(tw_grv) >= 5 and len(ge) >= 1:
            tp5, tp95 = np.percentile(tw_grv, 5), np.percentile(tw_grv, 95)
            tmin, tmax = tw_grv.min(), tw_grv.max()
            out['ev_gr_oob_tw_p5p95'] = float(((ge < tp5) | (ge > tp95)).mean())
            out['ev_gr_oob_tw_minmax'] = float(((ge < tmin) | (ge > tmax)).mean())
            # standardized distance of eval GR mean from typewell GR center
            tstd = np.std(tw_grv)
            out['ev_gr_tw_center_z'] = float(abs(np.mean(ge) - np.mean(tw_grv)) / tstd) if tstd > 1e-9 else np.nan
        else:
            for c in ['ev_gr_oob_tw_p5p95', 'ev_gr_oob_tw_minmax', 'ev_gr_tw_center_z']:
                out[c] = np.nan

        # ---- I) composite regime-shift scores (combine novelty + dispersion + dip change) ----
        # all components are observable. Use simple sums of z-like quantities already computed.
        comps = [out.get('gr_mean_shift_z'), out.get('ev_gr_oob_p5p95'),
                 out.get('gr_ks')]
        comps = [c for c in comps if c == c]
        out['regime_shift_sum'] = float(np.sum(comps)) if comps else np.nan

        return out
    except Exception as ex:
        return dict(wid=wid, error=str(ex))


# columns this builder produces (excluding wid/error) — used for evaluation loop
FEATURE_COLS = [
    'ev_gr_std', 'ev_gr_iqr', 'ev_gr_range', 'ev_gr_mean',
    'gr_std_ratio', 'gr_iqr_ratio', 'gr_mean_shift_z', 'gr_mean_shift_abs', 'gr_med_shift_iqr',
    'ev_gr_oob_minmax', 'ev_gr_oob_p5p95', 'ev_gr_oob_p1p99', 'ev_gr_max_excess_z',
    'gr_ks', 'gr_w1_z',
    'ev_gr_ac1', 'kn_gr_ac1', 'gr_ac1_drop', 'ev_gr_rough', 'gr_rough_ratio',
    'ev_gr_nan_frac', 'kn_gr_nan_frac', 'gr_nan_shift',
    'n_eval_f', 'n_known_f', 'eval_known_ratio', 'log_eval_known_ratio', 'eval_frac',
    'ev_z_range', 'ev_z_slope', 'ev_z_slope_abs', 'ev_dzdmd_mean', 'ev_dzdmd_max',
    'ev_dzdmd_std', 'ev_z_curv', 'kn_z_slope', 'z_slope_change_abs', 'z_rough_ratio',
    'ev_xy_turn', 'ev_xy_turn_per_ft',
    'ev_md_step_std', 'ev_md_step_cv', 'ev_md_step_maxgap',
    'ev_gr_oob_tw_p5p95', 'ev_gr_oob_tw_minmax', 'ev_gr_tw_center_z',
    'regime_shift_sum',
]


def build():
    all_wids = sorted(os.path.basename(f).split('__')[0]
                      for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    rows = []
    with ProcessPoolExecutor(max_workers=9) as ex:
        for i, r in enumerate(ex.map(feat_one, all_wids), 1):
            rows.append(r)
            if i % 200 == 0:
                print(f'  ...{i}/{len(all_wids)}', flush=True)
    ok = [r for r in rows if 'error' not in r]
    err = [r for r in rows if 'error' in r]
    print(f'built {len(ok)} ok, {len(err)} err', flush=True)
    for r in err[:5]:
        print('  err', r['wid'], r['error'])
    feat = pd.DataFrame(ok)
    out = os.path.join(HERE, 'feat_a4_table.csv')
    feat.to_csv(out, index=False)
    print('saved', out, feat.shape, flush=True)
    return feat


if __name__ == '__main__':
    import sys
    sys.path.insert(0, HERE)
    import harness as H
    from scipy.stats import spearmanr

    feat = build()
    df = H.load_master()
    df = df.merge(feat, on='wid', how='left')
    print(f'\nmerged {df.shape}; PF={H.pooled(df.sse_pf, df.n):.4f} PERS={H.pooled(df.sse_pers, df.n):.4f}')

    results = []
    for c in FEATURE_COLS:
        if c not in df.columns:
            continue
        nfin = int(np.isfinite(df[c].values.astype(float)).sum())
        if nfin < 50:
            continue
        try:
            r = H.evaluate_feature(df, c, direction='auto')
            results.append(r)
        except Exception as ex:
            print('  eval fail', c, ex)
    results.sort(key=lambda r: r['honest_mean'], reverse=True)

    print('\n=== ALL FEATURES sorted by honest_mean desc ===')
    print(f'{"col":24s} {"dir":5s} {"in_samp":>8s} {"hon_mean":>9s} {"hon_min":>8s} {"sp_loss":>8s}')
    for r in results:
        print(f'{r["col"]:24s} {r["direction"]:5s} {r["in_sample_gain"]:8.4f} '
              f'{r["honest_mean"]:9.4f} {r["honest_min"]:8.4f} {r["spearman_pf_loss"]:8.3f}')

    print('\n=== COMBO with seed_std_max (top 3 by honest_mean) ===')
    for r in results[:3]:
        cb = H.evaluate_combo(df, 'seed_std_max', 'high', r['col'], r['direction'])
        print(f'{r["col"]:24s} combo_mean={cb["combo_honest_mean"]:.4f} '
              f'combo_min={cb["combo_honest_min"]:.4f} base_alone={cb["base_alone_honest_mean"]:.4f} '
              f'increment={cb["increment"]:+.4f}')
