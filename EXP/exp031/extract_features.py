"""
exp031 step3 — PF壊滅井の共通項探索用に、全データモダリティから per-well 特徴を抽出する。

GR/PF内部以外も含めて網羅: 軌道幾何・空間配置・地層サーフェス(ANCC..BUDA)・typewell構造・
GR-typewell識別性(aliasing)・known/eval レジーム差・TVT真値ダイナミクス(label)。
各列に leak-free(本物の隠しテストでも算出可) / label(真値TVT依存) を明示(下表)。

出力: well_features.csv (773井 × 多数特徴, exp012診断 & exp031 hardnessラベルを join)
"""
import os, glob, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN = os.path.join(ROOT, 'input', 'train')
SURF = ['ANCC', 'ASTNU', 'ASTNL', 'EGFDU', 'EGFDL', 'BUDA']

# centroids of all wells (for spatial features) — filled in main()
_CENT = None


def _safe_slope(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.ptp(x[m]) == 0:
        return 0.0
    return float(np.polyfit(x[m], y[m], 1)[0])


def feats(wid):
    try:
        hw = pd.read_csv(os.path.join(TRAIN, f'{wid}__horizontal_well.csv'))
        tw = pd.read_csv(os.path.join(TRAIN, f'{wid}__typewell.csv'))
        ev = hw['TVT_input'].isna().values
        kn = ~ev
        n = int(ev.sum())
        if n == 0:
            return None
        MD = hw['MD'].values.astype(float)
        X = hw['X'].values.astype(float); Y = hw['Y'].values.astype(float)
        Z = hw['Z'].values.astype(float)
        GR = hw['GR'].values.astype(float)
        TVT = hw['TVT'].values.astype(float)       # truth (label use)
        tvt_in = hw['TVT_input'].values.astype(float)
        last_tvt = float(tvt_in[kn][-1])
        md_ev = MD[ev]; z_ev = Z[ev]; gr_ev = GR[ev]; tvt_ev = TVT[ev]
        md_kn = MD[kn]; z_kn = Z[kn]; gr_kn = GR[kn]

        d = {'wid': wid}

        # ---------- GEOMETRY (leak-free) ----------
        d['md_total'] = float(MD[-1] - MD[0])
        d['md_eval_span'] = float(md_ev[-1] - md_ev[0])
        d['frac_eval'] = n / len(hw)
        d['xy_len'] = float(np.hypot(X[-1] - X[0], Y[-1] - Y[0]))           # net lateral displacement
        d['xy_path'] = float(np.nansum(np.hypot(np.diff(X), np.diff(Y))))   # path length
        d['tortuosity'] = d['xy_path'] / (d['xy_len'] + 1e-9)
        # trajectory dip dZ/dMD
        d['zdip_eval'] = _safe_slope(md_ev, z_ev)
        d['zdip_known'] = _safe_slope(md_kn, z_kn)
        d['zdip_change'] = d['zdip_eval'] - d['zdip_known']                 # regime change of dip
        d['z_range_eval'] = float(np.nanmax(z_ev) - np.nanmin(z_ev))
        # curvature: std of second diff of Z over MD
        if len(z_ev) > 5:
            dz = np.gradient(z_ev, md_ev); d['z_curv_eval'] = float(np.nanstd(np.gradient(dz, md_ev)))
        else:
            d['z_curv_eval'] = 0.0
        # heading change (azimuth turn) over eval
        az = np.degrees(np.arctan2(np.diff(Y[ev]), np.diff(X[ev]) + 1e-9))
        d['heading_turn'] = float(np.nanmax(az) - np.nanmin(az)) if len(az) > 2 else 0.0

        # ---------- SPATIAL field-position (leak-free) ----------
        cx, cy = float(np.nanmean(X)), float(np.nanmean(Y))
        d['cx'] = cx; d['cy'] = cy
        if _CENT is not None:
            others = _CENT[_CENT['wid'] != wid]
            dd = np.hypot(others['cx'].values - cx, others['cy'].values - cy)
            dd.sort()
            d['nn1_dist'] = float(dd[0]); d['nn5_dist'] = float(dd[:5].mean())
            d['n_within_5k'] = int((dd < 5000).sum())
            fcx, fcy = _CENT['cx'].mean(), _CENT['cy'].mean()
            d['field_dist'] = float(np.hypot(cx - fcx, cy - fcy))

        # ---------- GEOLOGY SURFACES (leak-free) ----------
        # surfaces are absolute-Z formation tops along the well
        surf_present = [s for s in SURF if s in hw and hw[s].notna().any()]
        d['n_surf'] = len(surf_present)
        # layer thicknesses at well (adjacent surface spacing), median over eval
        if len(surf_present) >= 2:
            S = hw[surf_present].values.astype(float)[ev]          # (n_eval, n_surf)
            S_sorted = np.sort(S, axis=1)
            thick = np.diff(S_sorted, axis=1)                      # (n_eval, n_surf-1)
            d['layer_thick_min'] = float(np.nanmedian(np.nanmin(thick, axis=1)))
            d['layer_thick_med'] = float(np.nanmedian(thick))
            # well Z proximity to nearest surface (are we hugging a boundary?)
            prox = np.nanmin(np.abs(S - z_ev[:, None]), axis=1)
            d['surf_prox_med'] = float(np.nanmedian(prox))
            d['surf_prox_min'] = float(np.nanmin(prox))
            # how many distinct surfaces does the well's Z cross within eval (sign changes of Z-surf)
            crossings = 0
            for j in range(S.shape[1]):
                sgn = np.sign(z_ev - S[:, j])
                crossings += int(np.sum(np.abs(np.diff(sgn)) > 0) > 0)
            d['n_surf_crossed_eval'] = crossings
            # structural dip of surfaces (use first present surface)
            d['surf_dip'] = _safe_slope(md_ev, S[:, 0])
            # surface roughness = residual of linear fit (fault/undulation proxy)
            s0 = hw[surf_present[0]].values.astype(float)
            sl = _safe_slope(MD, s0)
            resid = s0 - (sl * (MD - MD[0]) + np.nanmean(s0))
            d['surf_roughness'] = float(np.nanstd(resid))
        else:
            for k in ['layer_thick_min', 'layer_thick_med', 'surf_prox_med', 'surf_prox_min',
                      'n_surf_crossed_eval', 'surf_dip', 'surf_roughness']:
                d[k] = np.nan

        # ---------- TYPEWELL structure (leak-free) ----------
        tw_s = tw.sort_values('TVT')
        tw_tvt = tw_s['TVT'].values.astype(float)
        tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
        d['tw_len'] = len(tw)
        d['tw_tvt_span'] = float(tw_tvt[-1] - tw_tvt[0])
        d['tw_gr_range'] = float(np.percentile(tw_gr, 95) - np.percentile(tw_gr, 5)) if len(tw_gr) > 5 else 0.0
        d['tw_n_geol'] = int(tw['Geology'].dropna().nunique())
        # coverage: eval band TVT vs typewell span. Use persistence band last_tvt +/- expected move.
        band_lo, band_hi = last_tvt - 150, last_tvt + 150
        d['tw_covers_band'] = float((tw_tvt[0] <= band_lo) and (tw_tvt[-1] >= band_hi))
        d['tw_margin_lo'] = float(last_tvt - tw_tvt[0])      # how far last_tvt is above typewell bottom
        d['tw_margin_hi'] = float(tw_tvt[-1] - last_tvt)

        # ---------- GR-TYPEWELL IDENTIFIABILITY / ALIASING (leak-free) ----------
        # informativeness: |dGR/dTVT| of typewell within the band around last_tvt
        bm = (tw_tvt >= band_lo) & (tw_tvt <= band_hi)
        if bm.sum() > 3:
            g = tw_gr[bm]; t = tw_tvt[bm]
            grad = np.abs(np.gradient(g, t))
            d['tw_grad_band'] = float(np.nanmedian(grad))     # low = flat = uninformative
            d['tw_gr_std_band'] = float(np.nanstd(g))
        else:
            d['tw_grad_band'] = np.nan; d['tw_gr_std_band'] = np.nan
        # aliasing: for the eval-zone observed GR (leak-free!), how many TVT positions in the
        # band match within +/- gs. Many matches = multimodal likelihood = non-identifiable.
        tw_at_k = np.interp(tvt_in[kn], tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(gr_kn - tw_at_k), 10., 60.))
        d['gs'] = gs
        # representative observed GR level in eval (median), aliasing count across FULL typewell
        gr_obs_med = float(np.nanmedian(gr_ev))
        match = np.abs(tw_gr - gr_obs_med) < gs
        # count contiguous matching runs (each run = an alias mode)
        runs = int(np.sum(np.diff(match.astype(int)) == 1) + (1 if match[0] else 0)) if len(match) else 0
        d['alias_modes'] = runs
        d['alias_frac'] = float(match.mean())                 # fraction of typewell consistent w/ obs GR
        # local autocorr of typewell GR (repetition -> aliasing)
        if len(tw_gr) > 50:
            x = tw_gr - tw_gr.mean()
            ac = np.correlate(x, x, 'full')[len(x) - 1:]
            ac = ac / (ac[0] + 1e-9)
            # max autocorr at lags 20..200 (excluding 0) — periodicity/self-similarity
            hi = min(200, len(ac) - 1)
            d['tw_gr_autocorr'] = float(np.nanmax(ac[20:hi])) if hi > 21 else np.nan
        else:
            d['tw_gr_autocorr'] = np.nan

        # ---------- KNOWN vs EVAL regime (GR shift leak-free; TVT shift = label) ----------
        d['gr_shift_known_eval'] = float(np.nanmedian(gr_ev) - np.nanmedian(gr_kn))   # leak-free
        d['gr_std_eval'] = float(np.nanstd(gr_ev))
        d['gr_nan_frac'] = float(np.isnan(gr_ev).mean())
        # MD sampling irregularity
        dmd = np.diff(md_ev)
        d['md_step_cv'] = float(np.nanstd(dmd) / (np.nanmean(dmd) + 1e-9))

        # ---------- TVT TRUTH DYNAMICS (LABEL — explains, not predicts) ----------
        d['tvt_drift'] = float(np.nanmax(tvt_ev) - np.nanmin(tvt_ev))
        d['tvt_disp'] = float(np.nanmean(tvt_ev) - last_tvt)          # net displacement from PS
        d['tvt_abs_disp_final'] = float(abs(tvt_ev[-1] - last_tvt))
        if len(tvt_ev) > 10:
            dd = np.diff(tvt_ev)
            d['tvt_abrupt_jump'] = float(np.nanmax(np.abs(np.convolve(dd, np.ones(10)/10, 'valid'))))
            d['tvt_dip_eval'] = _safe_slope(md_ev, tvt_ev)
            # reversal: does the sign of TVT trend flip?
            half = len(tvt_ev) // 2
            s1 = _safe_slope(md_ev[:half], tvt_ev[:half]); s2 = _safe_slope(md_ev[half:], tvt_ev[half:])
            d['tvt_reversal'] = float(np.sign(s1) != np.sign(s2) and min(abs(s1), abs(s2)) > 1e-4)
        else:
            d['tvt_abrupt_jump'] = 0.0; d['tvt_dip_eval'] = 0.0; d['tvt_reversal'] = 0.0
        d['last_tvt'] = last_tvt
        return d
    except Exception as ex:
        return {'wid': wid, 'error': str(ex)}


def main():
    global _CENT
    wids = sorted(os.path.basename(f).split('__')[0]
                  for f in glob.glob(os.path.join(TRAIN, '*__horizontal_well.csv')))
    # pass 1: centroids
    cent = []
    for w in wids:
        try:
            hw = pd.read_csv(os.path.join(TRAIN, f'{w}__horizontal_well.csv'), usecols=['X', 'Y'])
            cent.append({'wid': w, 'cx': float(hw['X'].mean()), 'cy': float(hw['Y'].mean())})
        except Exception:
            pass
    _CENT = pd.DataFrame(cent)
    _CENT.to_csv(os.path.join(HERE, 'well_centroids.csv'), index=False)
    print(f'centroids: {len(_CENT)} wells')

    # pass 2: full features (parallel)
    rows = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init, initargs=(_CENT,)) as ex:
        for i, r in enumerate(ex.map(feats, wids), 1):
            if r is not None:
                rows.append(r)
            if i % 100 == 0:
                print(f'  ...{i}/{len(wids)}')
    df = pd.DataFrame([r for r in rows if 'error' not in r])
    errs = [r for r in rows if 'error' in r]
    print(f'feats: {len(df)} ok, {len(errs)} err')
    for e in errs[:5]:
        print('  err', e['wid'], e.get('error'))

    # join hardness labels
    diag = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp012', 'diagnostics_s128_full.csv'))
    hard = pd.read_csv(os.path.join(HERE, 'well_hardness.csv'))
    df = df.merge(diag[['wid', 'rmse_pf', 'rmse_pers', 'sse_pf', 'sse_pers', 'n',
                        'seed_std_mean', 'eff_seeds', 'post_std_max', 'avg_loglik']], on='wid', how='left')
    df = df.merge(hard[['wid', 'gain', 'sse_excess', 'quad', 'toxic']], on='wid', how='left')
    p = os.path.join(HERE, 'well_features.csv')
    df.to_csv(p, index=False)
    print(f'saved -> {p}  shape={df.shape}')
    print('columns:', list(df.columns))


def _init(cent):
    global _CENT
    _CENT = cent


if __name__ == '__main__':
    main()
