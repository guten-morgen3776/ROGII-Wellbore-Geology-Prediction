"""
exp015 — PF観測モデル(typewell GR-TVT対応)の「近似の粗さ」を per-well で定量化し、
それと「PFのスコア悪化度」の関係を測る材料CSVを作る。

動機(ユーザ問い): PFの信頼度として exp012 の seed_std_mean 以外の指標を発掘したい。
特に:
  (A) 各井の raw gs(クリップ前) の分布 — どれだけの井が「マッチ良好」帯にいるか
  (B) known帯 gs vs eval帯の実残差 の相関 — 校正ドリフト(knownで良くてもevalで崩れるか)

近似の粗さ measures(本物テストでは真TVTが無いので一部は「採点専用ラベル」= ゲート性能の
評価にだけ使う。test時に使える観測量は gs_raw / gr_nan / tw_range / oob(known) など known帯のみ):

  観測可能(test時も計算可, 信頼度候補):
    gs_raw_nb     : nanstd( GR_known.fillna(0) - tw_gr@TVT_known )  ← PFが実際に使うgsの pre-clip 生値
    gs_clean      : nanstd( GR_known - tw_gr@TVT_known ), GR notna のみ(真の既知帯フィット)
    known_resid_mean : mean 残差(既知帯のGRレベル系統オフセット)
    known_gr_nan_frac: 既知帯GR欠損率(高いと gs_raw_nb が fillna(0) で汚染)
    known_oob_frac   : 既知帯 TVT_input が typewell範囲外の割合(interpがクランプ→無情報)
    tw_tvt_span / tw_gr_range / n_tw : typewellの情報量
    n_known

  採点専用(真TVT使用, ラベル):
    eval_resid_std : nanstd( GR_eval - tw_gr@TVT_eval_true )  ← eval帯の観測モデルフィット(校正の的)
    eval_resid_mean / eval_resid_mae
    eval_oob_frac  : eval真TVTが typewell範囲外の割合
    eval_bias_shift: eval_resid_mean - known_resid_mean(known→evalのGRレベルずれ=校正ドリフトの平均成分)
    drift_std      : eval_resid_std - gs_clean  (>0 = evalで残差が広がる=校正ドリフトのばらつき成分)
    drift_ratio    : eval_resid_std / gs_clean
    true_drift_max / true_drift_final : |真TVT - last_tvt| の最大/末尾(井の「本当の難しさ」=交絡統制用)

そのあと diagnostics_s128_full.csv(773井, s128 の PF/persistence スコア + 既存診断)に wid でマージ。
degradation 指標(pf_loss = rmse_pf - rmse_pers 等)はマージ後に算出。
PFは再実行しない(スコアは既存の honest 773 を流用)。
"""
import os, glob, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN_DIR = os.path.join(ROOT, 'input', 'train')
DIAG = os.path.join(ROOT, 'EXP', 'exp012', 'diagnostics_s128_full.csv')


def load_well(wid):
    hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__typewell.csv'))
    return hw, tw


def coarseness_one(wid):
    try:
        hw, tw = load_well(wid)
        # --- typewell GR(TVT) lookup, EXACTLY as PF builds it ---
        tw_s   = tw.sort_values('TVT')
        tw_tvt = tw_s['TVT'].values.astype(float)
        tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
        if len(tw_tvt) < 2:
            return dict(wid=wid, error='typewell<2pts')
        tvt_lo, tvt_hi = float(tw_tvt[0]), float(tw_tvt[-1])

        kn = hw[hw['TVT_input'].notna()]
        ev = hw[hw['TVT_input'].isna()]
        n_known = int(len(kn)); n_eval = int(len(ev))
        if n_eval == 0 or n_known == 0:
            return dict(wid=wid, error='no eval or no known')

        last_tvt = float(kn.iloc[-1]['TVT_input'])

        # ---------- KNOWN-zone observation-model fit (test-time observable) ----------
        tvt_k   = kn['TVT_input'].values.astype(float)
        tw_at_k = np.interp(tvt_k, tw_tvt, tw_gr)
        gr_k    = kn['GR'].values.astype(float)
        # PF's actual gs: fillna(0) then std (pre-clip)
        gs_raw_nb = float(np.nanstd(np.where(np.isnan(gr_k), 0.0, gr_k) - tw_at_k))
        # honest known fit: GR notna only
        mk = ~np.isnan(gr_k)
        if mk.sum() >= 2:
            resid_k = gr_k[mk] - tw_at_k[mk]
            gs_clean        = float(np.std(resid_k))
            known_resid_mean = float(np.mean(resid_k))
        else:
            gs_clean = np.nan; known_resid_mean = np.nan
        known_gr_nan_frac = float(np.isnan(gr_k).mean())
        known_oob_frac    = float(((tvt_k < tvt_lo) | (tvt_k > tvt_hi)).mean())

        # ---------- EVAL-zone observation-model fit (uses TRUE TVT = label) ----------
        true_ev = hw.loc[ev.index, 'TVT'].values.astype(float)
        gr_ev   = hw.loc[ev.index, 'GR'].values.astype(float)
        tw_at_ev = np.interp(true_ev, tw_tvt, tw_gr)
        me = ~np.isnan(gr_ev)
        if me.sum() >= 2:
            resid_ev = gr_ev[me] - tw_at_ev[me]
            eval_resid_std  = float(np.std(resid_ev))
            eval_resid_mean = float(np.mean(resid_ev))
            eval_resid_mae  = float(np.mean(np.abs(resid_ev)))
        else:
            eval_resid_std = eval_resid_mean = eval_resid_mae = np.nan
        eval_oob_frac = float(((true_ev < tvt_lo) | (true_ev > tvt_hi)).mean())

        # calibration drift (known -> eval)
        drift_std   = (eval_resid_std - gs_clean) if (gs_clean==gs_clean and eval_resid_std==eval_resid_std) else np.nan
        drift_ratio = (eval_resid_std / gs_clean) if (gs_clean and gs_clean==gs_clean) else np.nan
        eval_bias_shift = (eval_resid_mean - known_resid_mean) \
            if (known_resid_mean==known_resid_mean and eval_resid_mean==eval_resid_mean) else np.nan

        # true difficulty (label) — to disentangle "hard well" from "bad obs-model"
        true_drift_max   = float(np.max(np.abs(true_ev - last_tvt)))
        true_drift_final = float(np.abs(true_ev[-1] - last_tvt))

        # typewell info
        tw_grv = tw['GR'].dropna().values
        tw_gr_range = float(np.percentile(tw_grv, 95) - np.percentile(tw_grv, 5)) if len(tw_grv) > 5 else 0.0

        return dict(
            wid=wid, n_known=n_known, n_eval=n_eval, last_tvt=last_tvt,
            gs_raw_nb=gs_raw_nb, gs_clean=gs_clean, known_resid_mean=known_resid_mean,
            known_gr_nan_frac=known_gr_nan_frac, known_oob_frac=known_oob_frac,
            eval_resid_std=eval_resid_std, eval_resid_mean=eval_resid_mean,
            eval_resid_mae=eval_resid_mae, eval_oob_frac=eval_oob_frac,
            drift_std=drift_std, drift_ratio=drift_ratio, eval_bias_shift=eval_bias_shift,
            true_drift_max=true_drift_max, true_drift_final=true_drift_final,
            tw_tvt_span=float(tvt_hi - tvt_lo), tw_gr_range=tw_gr_range, n_tw=int(len(tw_tvt)),
        )
    except Exception as ex:
        return dict(wid=wid, error=str(ex))


def main():
    all_wids = sorted(os.path.basename(f).split('__')[0]
                      for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    print(f'[cfg] wells={len(all_wids)}  diag={os.path.basename(DIAG)}', flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=9) as ex:
        for i, r in enumerate(ex.map(coarseness_one, all_wids), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f'  ...{i}/{len(all_wids)}', flush=True)
    ok  = [r for r in rows if 'error' not in r]
    err = [r for r in rows if 'error' in r]
    cz = pd.DataFrame(ok)
    print(f'coarseness computed: {len(ok)} ok, {len(err)} err', flush=True)
    for r in err[:5]:
        print('  err', r['wid'], r['error'])

    # ---- merge with PF/persistence scores ----
    diag = pd.read_csv(DIAG)
    keep = ['wid', 'n', 'rmse_pf', 'rmse_pers', 'sse_pf', 'sse_pers',
            'seed_std_mean', 'seed_std_max', 'avg_loglik', 'neff_mean',
            'post_std_mean', 'dev_max', 'dev_mean', 'clip_frac', 'gr_nan_frac', 'gs', 'ir_abs']
    keep = [c for c in keep if c in diag.columns]
    m = cz.merge(diag[keep], on='wid', how='inner')
    # sanity: n_eval should equal diag n
    assert (m['n_eval'] == m['n']).all(), 'n mismatch between coarseness and diagnostics'

    # ---- degradation metrics ----
    m['pf_loss']    = m['rmse_pf'] - m['rmse_pers']          # >0: PF worse than persistence
    m['pf_skill']   = 1.0 - m['rmse_pf'] / m['rmse_pers']    # >0: PF better (fraction)
    m['log_ratio']  = np.log(m['rmse_pf'] / m['rmse_pers'])  # >0: PF worse
    m['delta_sse']  = m['sse_pf'] - m['sse_pers']            # pooled contribution (>0: PF worse)
    m['pf_loses']   = (m['rmse_pf'] > m['rmse_pers']).astype(int)

    out = os.path.join(HERE, 'coarseness_master.csv')
    m.to_csv(out, index=False)
    print(f'\nmerged shape {m.shape} -> {out}', flush=True)

    # ---- quick grounding prints ----
    tot_n = m['n'].sum()
    print(f'pooled PF   = {np.sqrt((m.sse_pf.sum())/tot_n):.4f}  (expect ~11.08)')
    print(f'pooled PERS = {np.sqrt((m.sse_pers.sum())/tot_n):.4f}  (expect 15.9099)')
    print(f'PF loses to persistence: {int(m.pf_loses.sum())}/{len(m)} wells')
    print('\nraw gs (pre-clip, NB-style fillna0):')
    print(m['gs_raw_nb'].describe(percentiles=[.1,.25,.5,.75,.9]).round(2).to_string())
    print('  gs_raw_nb >= 60 (would clip at ceil):', int((m.gs_raw_nb>=60).sum()))
    print('  gs_raw_nb <  20 ("good match" band):', int((m.gs_raw_nb<20).sum()))
    print('\ngs_clean (GR-notna only):')
    print(m['gs_clean'].describe(percentiles=[.1,.5,.9]).round(2).to_string())
    print('\neval_resid_std (eval-zone obs-model fit, true TVT):')
    print(m['eval_resid_std'].describe(percentiles=[.1,.5,.9]).round(2).to_string())
    print('\ndrift_std (eval_resid_std - gs_clean):')
    print(m['drift_std'].describe(percentiles=[.1,.25,.5,.75,.9]).round(2).to_string())

    # spearman quick look: which coarseness corr with pf_loss
    from scipy.stats import spearmanr
    cands = ['gs_raw_nb','gs_clean','eval_resid_std','eval_resid_mae','drift_std','drift_ratio',
             'eval_bias_shift','eval_oob_frac','known_oob_frac','known_gr_nan_frac','gr_nan_frac',
             'tw_gr_range','seed_std_mean','avg_loglik','neff_mean','true_drift_max','clip_frac']
    cands = [c for c in cands if c in m.columns]
    print('\nSpearman rho vs pf_loss (rmse_pf-rmse_pers) and vs rmse_pf:')
    for c in cands:
        sub = m[[c,'pf_loss','rmse_pf']].dropna()
        r1,_ = spearmanr(sub[c], sub['pf_loss'])
        r2,_ = spearmanr(sub[c], sub['rmse_pf'])
        print(f'  {c:18s} rho(pf_loss)={r1:+.3f}   rho(rmse_pf)={r2:+.3f}   n={len(sub)}')


if __name__ == '__main__':
    main()
