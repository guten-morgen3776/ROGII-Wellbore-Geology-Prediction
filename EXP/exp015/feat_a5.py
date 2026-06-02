"""
exp015 feat_a5 — PF-diagnostic interactions / runaway & confidently-wrong detectors.

Family: build ratios/products from existing OBSERVABLE df diagnostic columns ONLY
(no raw files). Target the catastrophic "confidently wrong" wells: PF deviates far
from persistence (large dev_max/dev_mean) but with LOW self-disagreement (low
seed_std / post_std), i.e. the runaways that seed_std_max alone misses.

All inputs are observable PF diagnostics:
  seed_std_mean, seed_std_max, post_std_mean, dev_max, dev_mean, neff_mean,
  avg_loglik, clip_frac, n, n_eval, last_tvt.
NONE of pf_loss / rmse_* / sse_* / *_resid_* / drift_* / true_drift_* are used as
inputs (those are labels).

Run:
  cd /Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction && \
  EXP/exp008/.venv/bin/python EXP/exp015/feat_a5.py
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness as H  # noqa: E402


def build_features(df):
    """Return df with new candidate confidence/untrust columns added.

    'untrust' = high value should mean PF is less trustworthy (route to persistence).
    direction='auto' in the harness handles sign, but we name with intent in mind.
    """
    out = df.copy()

    eps = 1e-3
    dmax = out['dev_max'].astype(float)
    dmean = out['dev_mean'].astype(float)
    ssmax = out['seed_std_max'].astype(float)
    ssmean = out['seed_std_mean'].astype(float)
    pstd = out['post_std_mean'].astype(float)
    neff = out['neff_mean'].astype(float)
    loglik = out['avg_loglik'].astype(float)
    n_eval = out['n_eval'].astype(float)
    last = out['last_tvt'].astype(float).abs() + 1.0

    # --- "confidently far" ratios: large deviation NOT supported by self-disagreement ---
    # high => PF makes a big claimed move but the seeds agree (low spread) => confident & possibly wrong
    out['a5_devmax_over_seedmean'] = dmax / (ssmean + 1.0)
    out['a5_devmax_over_seedmax'] = dmax / (ssmax + 1.0)
    out['a5_devmax_over_poststd'] = dmax / (pstd + 1.0)
    out['a5_devmean_over_seedmean'] = dmean / (ssmean + 1.0)
    out['a5_devmean_over_poststd'] = dmean / (pstd + 1.0)
    # combined denominator: any source of self-uncertainty
    out['a5_devmax_over_allstd'] = dmax / (ssmax + pstd + 1.0)
    out['a5_devmean_over_allstd'] = dmean / (ssmax + pstd + 1.0)

    # --- seed-disagreement tail-heaviness (a few seeds blow up) ---
    out['a5_seed_tailratio'] = ssmax / (ssmean + eps)

    # --- products: big move AND high spread (a different failure mode: chaotic runaway) ---
    out['a5_devmax_x_seedmax'] = dmax * ssmax
    out['a5_devmean_x_seedmax'] = dmean * ssmax
    out['a5_devmax_x_poststd'] = dmax * pstd

    # --- degeneracy / fit-quality observables ---
    out['a5_neg_neff'] = -neff               # low neff = degenerate particle cloud
    out['a5_neg_loglik'] = -loglik           # worse per-pt fit (more negative loglik) = distrust
    out['a5_neg_loglik_x_n'] = -loglik * n_eval  # total misfit budget
    out['a5_neg_loglik_x_devmax'] = -loglik * dmax  # misfit AND big move

    # --- scale-free deviation forms ---
    out['a5_devmax_scalefree'] = dmax / last     # big move relative to TVT magnitude
    out['a5_devmean_scalefree'] = dmean / last

    # --- "confident extrapolation budget": dev * (1 / spread) * sqrt(n) style ---
    out['a5_conf_move'] = dmax * np.log1p(n_eval) / (ssmax + pstd + 1.0)

    # --- low spread combined with big move via subtraction-style margin (scale-free) ---
    # LOW margin (dev small vs its own spread) => PF is wandering/unsupported => distrust.
    # k=2.5 chosen on the in-sample sweep; note: gain is sensitive to k (see NOTE in result).
    out['a5_margin'] = (dmax - 2.5 * (ssmax + pstd)) / last
    out['a5_margin_k3'] = (dmax - 3.0 * (ssmax + pstd)) / last

    feat_cols = [c for c in out.columns if c.startswith('a5_')]
    return out, feat_cols


def main():
    df = H.load_master()
    out, feat_cols = build_features(df)

    # sanity: none of our inputs are label columns
    label_like = {'pf_loss', 'rmse_pf', 'rmse_pers', 'sse_pf', 'sse_pers', 'delta_sse',
                  'true_drift_max', 'true_drift_final', 'eval_resid_std', 'eval_resid_mean',
                  'eval_resid_mae', 'drift_std', 'drift_ratio', 'pf_skill', 'log_ratio'}
    assert not (set(feat_cols) & label_like)

    results = []
    for c in feat_cols:
        r = H.evaluate_feature(out, c, direction='auto')
        results.append(r)

    res = pd.DataFrame(results).sort_values('honest_mean', ascending=False).reset_index(drop=True)
    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', 30)
    print(res[['col', 'direction', 'in_sample_gain', 'honest_mean', 'honest_min',
               'spearman_pf_loss', 'spearman_rmse_pf', 'n_routed']].to_string())

    # save feature table
    keep = ['wid'] + feat_cols
    out[keep].to_csv(os.path.join(HERE, 'feat_a5_table.csv'), index=False)
    res.to_csv(os.path.join(HERE, 'feat_a5_results.csv'), index=False)

    # combos with incumbent for top features by honest_mean
    print('\n--- combos with seed_std_max (top 4 by honest_mean) ---')
    for _, row in res.head(4).iterrows():
        c = row['col']; d = row['direction']
        cm = H.evaluate_combo(out, 'seed_std_max', 'high', c, d)
        print(c, d, cm)

    return res


if __name__ == '__main__':
    main()
