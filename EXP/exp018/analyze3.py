"""
exp018 — persistence / PF / KNN-offset の「いつ強い/弱いか」を 773井で特徴づける。

出す:
  1. pooled / 勝率 / 3-way best 分布 / oracle best-of-3(任意ルータの天井)
  2. 各手法が「唯一最良」の井の共変量プロファイル(=その手法が勝つ条件)
  3. 共変量ビン別の pooled & best% 表(true_drift_max / nbr_dist / gs_clean / knn_known_rmse / seed_std_max)
  4. 相補性: PF が負ける井で KNN が救えるか / 誤差相関 / 破綻PF井を KNN が直すか
  5. 観測可能ルータの teaser(honest, best-of-3 にどれだけ近づけるか)
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, 'compare3_master.csv')
METHODS = ['pers', 'pf', 'knn']


def pooled(df, c):
    return float(np.sqrt(df[f'sse_{c}'].sum() / df['n'].sum()))


def main():
    pd.set_option('display.width', 200)
    m = pd.read_csv(M)
    m['best'] = m[[f'rmse_{k}' for k in METHODS]].idxmin(axis=1).str.replace('rmse_', '')
    m['sse_oracle'] = m[[f'sse_{k}' for k in METHODS]].min(axis=1)

    # ---------- 1. headline ----------
    print('== 1. pooled / win / oracle (773 wells) ==')
    for k in METHODS:
        print(f'   pooled {k:5s} = {pooled(m, k):.4f}   per-well-median rmse = {m[f"rmse_{k}"].median():.3f}')
    print(f'   pooled ORACLE best-of-3 = {pooled(m, "oracle"):.4f}   (= ceiling of any per-well router)')
    print('   3-way "best method" share (wells / pooled-sse%):')
    tot_sse = m[[f"sse_{k}" for k in METHODS]].min(axis=1).sum()
    for k in METHODS:
        w = (m.best == k); sse_share = m.loc[w, 'sse_oracle'].sum()
        print(f'     {k:5s}: {w.sum():3d} wells ({100*w.mean():4.1f}%)   holds {100*sse_share/tot_sse:4.1f}% of oracle sse')
    print('   pairwise win-rate (row beats col, per-well rmse):')
    for a in METHODS:
        line = '     ' + a + ' : '
        for b in METHODS:
            if a == b: line += f'{"-":>7s}'
            else: line += f'{100*(m[f"rmse_{a}"] < m[f"rmse_{b}"]).mean():6.1f}%'
        print(line)

    # ---------- 2. winner profiles ----------
    covs = [c for c in ['true_drift_max', 'nbr_dist_meanK', 'gs_clean', 'knn_known_rmse',
                        'seed_std_max', 'gr_nan_frac', 'n'] if c in m.columns]
    print('\n== 2. covariate profile of wells where each method is UNIQUE best (median) ==')
    print('   ' + 'method'.ljust(7) + ''.join(f'{c[:13]:>14s}' for c in covs))
    for k in METHODS:
        sub = m[m.best == k]
        print('   ' + k.ljust(7) + ''.join(f'{sub[c].median():14.2f}' for c in covs))
    print('   ' + 'ALL'.ljust(7) + ''.join(f'{m[c].median():14.2f}' for c in covs))

    # ---------- 3. regime tables ----------
    def regime(col, q=4, labels=None):
        sub = m.dropna(subset=[col]).copy()
        try:
            sub['bin'] = pd.qcut(sub[col], q, labels=labels, duplicates='drop')
        except Exception:
            sub['bin'] = pd.cut(sub[col], q, labels=labels)
        print(f'\n   --- by {col} ({q}-quantile) ---')
        print(f'   {"bin":12s} {"n":>4s} {"pl_pers":>8s} {"pl_pf":>8s} {"pl_knn":>8s}  best%(pers/pf/knn)')
        for b, g in sub.groupby('bin', observed=True):
            bp = [100 * (g.best == k).mean() for k in METHODS]
            print(f'   {str(b):12s} {len(g):4d} {pooled(g,"pers"):8.3f} {pooled(g,"pf"):8.3f} {pooled(g,"knn"):8.3f}  '
                  f'{bp[0]:4.0f}/{bp[1]:4.0f}/{bp[2]:4.0f}')
    print('\n== 3. regime tables (pooled per method + which wins, by covariate bin) ==')
    regime('true_drift_max', 4, ['flatQ1', 'Q2', 'Q3', 'driftQ4'])
    regime('nbr_dist_meanK', 4, ['nearQ1', 'Q2', 'Q3', 'farQ4'])
    regime('gs_clean', 4, ['matchQ1', 'Q2', 'Q3', 'mismatchQ4'])
    regime('knn_known_rmse', 4, ['knnfitQ1', 'Q2', 'Q3', 'knnbadQ4'])
    regime('seed_std_max', 4, ['pfconfQ1', 'Q2', 'Q3', 'pfunsureQ4'])

    # ---------- 4. complementarity ----------
    print('\n== 4. complementarity (orthogonality of PF and KNN) ==')
    pf_loses = m['rmse_pf'] > m['rmse_pers']
    knn_loses = m['rmse_knn'] > m['rmse_pers']
    print(f'   PF loses to persistence: {pf_loses.sum()}/{len(m)} ({100*pf_loses.mean():.0f}%) '
          f'| KNN loses to persistence: {knn_loses.sum()}/{len(m)} ({100*knn_loses.mean():.0f}%)')
    rescue = pf_loses & (m['rmse_knn'] < m['rmse_pers'])
    print(f'   among PF-loses wells, KNN beats persistence (rescues): {rescue.sum()}/{pf_loses.sum()} '
          f'({100*rescue.mean()/max(pf_loses.mean(),1e-9):.0f}%)')
    both_lose = pf_loses & knn_loses
    print(f'   both PF and KNN lose to persistence: {both_lose.sum()} wells (truly flat/unpredictable)')
    # error correlation (per-well rmse, Spearman)
    from scipy.stats import spearmanr
    print(f'   Spearman(rmse_pf, rmse_knn)={spearmanr(m.rmse_pf, m.rmse_knn)[0]:+.3f}  '
          f'(low => orthogonal failure modes)')
    # do the catastrophic PF wells get fixed by KNN?
    m['delta_pf'] = m['sse_pf'] - m['sse_pers']
    worst = m.nlargest(10, 'delta_pf')
    fixed = ((worst['rmse_knn'] < worst['rmse_pf']) & (worst['rmse_knn'] < worst['rmse_pers'])).sum()
    print(f'   top-10 PF-blowup wells: KNN is best on {fixed}/10  '
          f'(median rmse pf={worst.rmse_pf.median():.1f} knn={worst.rmse_knn.median():.1f} pers={worst.rmse_pers.median():.1f})')

    # ---------- 5. observable router teaser (honest, leak-free signals only) ----------
    print('\n== 5. observable router teaser (best-of-3 ceiling vs simple honest rules) ==')
    print(f'   best single method        : {min(pooled(m,k) for k in METHODS):.4f}  (PF)')
    print(f'   ORACLE best-of-3          : {pooled(m,"oracle"):.4f}  (label-routed ceiling)')
    # simple observable rule: pick KNN when its known-fit is good AND neighbors near, else PF, else persistence-ish
    # (illustrative only; honest gate design is a follow-up exp)
    if 'knn_known_rmse' in m.columns:
        sse_pick = m['sse_pf'].copy().values
        use_knn = (m['knn_known_rmse'].values < np.nanmedian(m['knn_known_rmse'].values)) & \
                  (m['nbr_dist_meanK'].values < np.nanmedian(m['nbr_dist_meanK'].values)) & \
                  (m['rmse_knn'].values < m['rmse_pf'].values)  # NB: last term uses label -> oracle-ish, teaser only
        # honest version: drop the label term
        use_knn_honest = (m['knn_known_rmse'].values < np.nanmedian(m['knn_known_rmse'].values)) & \
                         (m['nbr_dist_meanK'].values < np.nanmedian(m['nbr_dist_meanK'].values))
        sse_h = np.where(use_knn_honest, m['sse_knn'].values, m['sse_pf'].values)
        print(f'   honest rule (KNN if known-fit good & neighbors near, else PF): '
              f'{float(np.sqrt(sse_h.sum()/m.n.sum())):.4f}  (routes {use_knn_honest.sum()} wells to KNN)')
    print('\n   => 詳細な honest ルータ/ブレンド設計は次exp。ここは「3手法の住み分け」を示すのが目的。')


if __name__ == '__main__':
    main()
