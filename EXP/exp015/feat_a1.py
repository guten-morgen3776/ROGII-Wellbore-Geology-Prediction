"""
exp015 / feat_a1 — FAMILY: known-zone GR<->typewell residual temporal/quality structure.

OBSERVABLE at test time: for the KNOWN zone we have GR and TVT_input. We build the residual
    r = GR_known - typewell_GR(TVT_input_known)
(NaN-aware: drop rows where GR is NaN; rows ordered by MD = position along wellbore, so the
LAST rows are physically nearest the Prediction Start point PS).

Hypothesis: if r is trending / structured / heteroscedastic AS WE APPROACH PS, the typewell
match is degrading and the PF observation model is about to fail in the eval zone -> distrust PF,
route to persistence. We engineer a battery of such features and score each with the shared
honest harness (3 deterministic A/B splits, tune-on-one apply-to-other, both directions).

ABSOLUTELY NO eval-zone TVT (label) is used. Only known-zone GR, TVT_input, MD, and the typewell.

Run:
  cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction && \
  EXP/exp008/.venv/bin/python EXP/exp015/feat_a1.py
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


def _safe_std(x):
    return float(np.std(x)) if len(x) >= 2 else np.nan


def _slope(xv, yv):
    """OLS slope of yv on xv. Returns nan if degenerate."""
    if len(xv) < 3:
        return np.nan
    xv = np.asarray(xv, float); yv = np.asarray(yv, float)
    xc = xv - xv.mean()
    den = float(np.dot(xc, xc))
    if den <= 0:
        return np.nan
    return float(np.dot(xc, yv - yv.mean()) / den)


def _autocorr(r, lag):
    if len(r) <= lag + 2:
        return np.nan
    a = r[:-lag]; b = r[lag:]
    a = a - a.mean(); b = b - b.mean()
    da = float(np.dot(a, a)); db = float(np.dot(b, b))
    if da <= 0 or db <= 0:
        return np.nan
    return float(np.dot(a, b) / np.sqrt(da * db))


def feat_one(wid):
    try:
        hw, tw = load_well(wid)
        tw_s = tw.sort_values('TVT')
        tw_tvt = tw_s['TVT'].values.astype(float)
        tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
        if len(tw_tvt) < 2:
            return dict(wid=wid, error='typewell<2')

        kn = hw[hw['TVT_input'].notna()].sort_values('MD')
        ev = hw[hw['TVT_input'].isna()]
        if len(kn) == 0 or len(ev) == 0:
            return dict(wid=wid, error='no known/eval')

        md_k = kn['MD'].values.astype(float)
        tvt_k = kn['TVT_input'].values.astype(float)
        gr_k = kn['GR'].values.astype(float)
        tw_at_k = np.interp(tvt_k, tw_tvt, tw_gr)
        r_full = gr_k - tw_at_k                       # raw residual (may contain NaN where GR NaN)

        mk = np.isfinite(r_full)                      # NaN-aware mask (drop NaN GR)
        r = r_full[mk]
        md = md_k[mk]
        nK = int(mk.sum())
        out = dict(wid=wid)

        if nK < 5:
            # too few clean known residuals to characterize structure
            return dict(wid=wid, error='too_few_clean_resid')

        std_all = _safe_std(r)
        mean_all = float(np.mean(r))
        abs_r = np.abs(r)

        # ---- whole-known summary (clean, NaN-aware gs) ----
        out['a1_gs_clean'] = std_all                  # clean NaN-aware gs (recompute, observable)
        out['a1_absmean_all'] = float(np.mean(abs_r))

        # ---- "recent" windows nearest PS (last rows along MD) ----
        for w in (20, 30, 40):
            wr = r[-w:] if nK >= w else r
            wabs = np.abs(wr)
            out[f'a1_recent_absmean_{w}'] = float(np.mean(wabs))
            out[f'a1_recent_std_{w}'] = _safe_std(wr)
        # recent gs (last 30) — observable "current match quality"
        out['a1_recent_gs_30'] = _safe_std(r[-30:] if nK >= 30 else r)
        # recent |r| mean vs whole-known |r| mean (degrading match?)
        denom = out['a1_absmean_all'] if out['a1_absmean_all'] > 1e-9 else np.nan
        out['a1_absmean_ratio_30'] = (out['a1_recent_absmean_30'] / denom) if denom == denom else np.nan
        out['a1_absmean_ratio_40'] = (out['a1_recent_absmean_40'] / denom) if denom == denom else np.nan
        # recent std vs whole std
        out['a1_std_ratio_30'] = (out['a1_recent_std_30'] / std_all) if std_all and std_all > 1e-9 else np.nan

        # ---- trend slope of r over last 20-40 known pts (signed & abs) ----
        for w in (20, 30, 40):
            idx = slice(-w, None) if nK >= w else slice(None)
            rw = r[idx]; mw = md[idx]
            s = _slope(mw, rw)
            out[f'a1_slope_r_{w}'] = s
            out[f'a1_abs_slope_r_{w}'] = abs(s) if s == s else np.nan
        # slope of |r| vs MD (whole known) — is match systematically widening with depth?
        out['a1_slope_absr_all'] = _slope(md, abs_r)
        out['a1_abs_slope_absr_all'] = abs(out['a1_slope_absr_all']) if out['a1_slope_absr_all'] == out['a1_slope_absr_all'] else np.nan
        # slope of |r| over last 40
        idx = slice(-40, None) if nK >= 40 else slice(None)
        out['a1_slope_absr_40'] = _slope(md[idx], abs_r[idx])

        # ---- autocorrelation of r (structured residual = systematic mismatch) ----
        out['a1_acf1'] = _autocorr(r, 1)
        out['a1_acf5'] = _autocorr(r, 5)
        out['a1_acf1_abs'] = abs(out['a1_acf1']) if out['a1_acf1'] == out['a1_acf1'] else np.nan
        # acf of recent window (last 40)
        out['a1_acf1_recent40'] = _autocorr(r[-40:] if nK >= 40 else r, 1)

        # ---- fraction of known with |r| > 2*std(r) (outlier fraction) ----
        if std_all and std_all > 1e-9:
            out['a1_frac_outlier_2std'] = float(np.mean(abs_r > 2.0 * std_all))
            out['a1_frac_outlier_3std'] = float(np.mean(abs_r > 3.0 * std_all))
        else:
            out['a1_frac_outlier_2std'] = np.nan
            out['a1_frac_outlier_3std'] = np.nan

        # ---- heteroscedasticity: std(last third)/std(first third) ----
        third = nK // 3
        if third >= 3:
            std_first = _safe_std(r[:third])
            std_last = _safe_std(r[-third:])
            out['a1_hetero_ratio'] = (std_last / std_first) if std_first and std_first > 1e-9 else np.nan
            out['a1_hetero_diff'] = (std_last - std_first) if (std_last == std_last and std_first == std_first) else np.nan
        else:
            out['a1_hetero_ratio'] = np.nan
            out['a1_hetero_diff'] = np.nan

        # ---- mean shift: recent mean vs whole mean (level drift of residual toward PS) ----
        recent_mean_30 = float(np.mean(r[-30:] if nK >= 30 else r))
        out['a1_meanshift_30'] = recent_mean_30 - mean_all
        out['a1_abs_meanshift_30'] = abs(out['a1_meanshift_30'])

        # ---- max |r| in recent window (a single bad recent fit can mislead PF) ----
        out['a1_recent_maxabs_30'] = float(np.max(np.abs(r[-30:] if nK >= 30 else r)))
        out['a1_recent_maxabs_ratio'] = (out['a1_recent_maxabs_30'] / std_all) if std_all and std_all > 1e-9 else np.nan

        out['a1_n_clean'] = nK
        return out
    except Exception as ex:
        return dict(wid=wid, error=str(ex))


def build():
    all_wids = sorted(os.path.basename(f).split('__')[0]
                      for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    print(f'[build] wells={len(all_wids)}', flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=9) as ex:
        for i, r in enumerate(ex.map(feat_one, all_wids), 1):
            rows.append(r)
            if i % 200 == 0:
                print(f'  ...{i}/{len(all_wids)}', flush=True)
    ok = [r for r in rows if 'error' not in r]
    err = [r for r in rows if 'error' in r]
    print(f'[build] ok={len(ok)} err={len(err)}', flush=True)
    for r in err[:8]:
        print('  err', r['wid'], r['error'])
    feat = pd.DataFrame(ok)
    out = os.path.join(HERE, 'feat_a1_table.csv')
    feat.to_csv(out, index=False)
    print(f'[build] feature table {feat.shape} -> {out}', flush=True)
    return feat


def main():
    import sys
    sys.path.insert(0, HERE)
    import harness as H

    feat = build()
    df = H.load_master()
    # grounding
    print('\n[grounding] pooled PF', round(H.pooled(df.sse_pf, df.n), 4),
          'PERS', round(H.pooled(df.sse_pers, df.n), 4),
          'ORACLE', round(H.pooled(np.minimum(df.sse_pf, df.sse_pers), df.n), 4))

    feat_cols = [c for c in feat.columns if c.startswith('a1_') and c != 'a1_n_clean']
    m = df.merge(feat[['wid'] + feat_cols + ['a1_n_clean']], on='wid', how='left')
    print(f'[merge] master {df.shape} + feat -> {m.shape}; feature cols={len(feat_cols)}')

    results = []
    for c in feat_cols:
        nfin = int(np.isfinite(m[c].values.astype(float)).sum())
        if nfin < 50:
            print(f'  skip {c} (only {nfin} finite)')
            continue
        res = H.evaluate_feature(m, c, direction='auto')
        results.append(res)
    rdf = pd.DataFrame(results).sort_values('honest_mean', ascending=False).reset_index(drop=True)
    pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
    print('\n========= RESULTS sorted by honest_mean =========')
    print(rdf[['col', 'direction', 'in_sample_gain', 'honest_mean', 'honest_min',
               'spearman_pf_loss', 'spearman_rmse_pf', 'n_routed']].to_string())

    # combos with seed_std_max for top 3 by honest_mean (that have honest_min >= 0)
    print('\n========= COMBO with seed_std_max (top by honest_mean) =========')
    top = rdf.head(6)
    for _, row in top.iterrows():
        combo = H.evaluate_combo(m, 'seed_std_max', 'high', row['col'], row['direction'])
        print(f"  {row['col']:24s} dir={row['direction']:4s} "
              f"combo_mean={combo['combo_honest_mean']:+.4f} combo_min={combo['combo_honest_min']:+.4f} "
              f"base_alone={combo['base_alone_honest_mean']:+.4f} incr={combo['increment']:+.4f}")

    # also seed_std_max alone for reference
    print('\n[ref] seed_std_max alone:', H.evaluate_feature(m, 'seed_std_max', 'high'))
    rdf.to_csv(os.path.join(HERE, 'feat_a1_results.csv'), index=False)
    return rdf


if __name__ == '__main__':
    main()
