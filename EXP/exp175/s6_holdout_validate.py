"""exp175 s6 — 逆推定した public 分布の OUT-OF-SAMPLE 検証。
fit に使わなかった 2 手法(U2Net shipped exp137 [LB<CV], HGB aug_top50 exp170 [LB>CV])の
per-well SSE を作り, public 復元重みで pooled RMSE を予測 → 実 LB と比較。
両方(逆符号 gap)が当たれば復元は robust。"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
base = load()[['wid', 'n']].copy()

# ---- held-out arm 1: U2Net shipped (exp137) ----
u = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp137', 'per_well_rmse.csv'))
u['sse_u2net'] = u['rmse_tvt']**2 * u['n_eval']
u = u.rename(columns={'n_eval': 'n_u'})[['wid', 'sse_u2net', 'n_u']]

# ---- held-out arm 2: HGB aug_top50 (exp170) from OOF residuals ----
feats = np.load(os.path.join(ROOT, 'EXP', 'exp170', 'exp170_feats.npz'), allow_pickle=True)
oof = np.load(os.path.join(ROOT, 'EXP', 'exp170', 'oof_aug_top50.npz'), allow_pickle=True)
well = feats['well']; target = feats['target'].astype(float)
pred = oof['d_sub1'].astype(float)
resid = target - pred
# group by well
dfh = pd.DataFrame({'wid': well, 'sse_hgb': resid**2})
g = dfh.groupby('wid', sort=False).agg(sse_hgb=('sse_hgb', 'sum'),
                                        n_h=('sse_hgb', 'size')).reset_index()
pooled_hgb = np.sqrt(g['sse_hgb'].sum() / g['n_h'].sum())
print('HGB aug_top50 raw-OOF pooled = %.4f  (memory CV 8.4275; pp may shift slightly)' % pooled_hgb)

m = base.merge(u, on='wid', how='left').merge(g, on='wid', how='left')
# sanity: n alignment
print('n vs n_u match:', np.allclose(m['n'], m['n_u']), '| n vs n_h match:', np.allclose(m['n'], m['n_h']))
print('U2Net pooled(all) = %.4f (CV≈10.76 shipped honest, LB 9.130)' % np.sqrt(m['sse_u2net'].sum()/m['n_u'].sum()))

# ---- load public reconstruction weights ----
klt = pd.read_csv(os.path.join(HERE, 's2_per_well.csv'))[['wid', 'w_klt', 'prop_klt', 'prop_boot']]
mc = pd.read_csv(os.path.join(HERE, 's3_per_well.csv'))[['wid', 'inc_prob']]
m = m.merge(klt, on='wid', how='left').merge(mc, on='wid', how='left')

def pooled_w(sse, n, w):
    w = np.asarray(w, float)
    return np.sqrt((sse*w).sum() / (n*w).sum())

print('\n=== OUT-OF-SAMPLE prediction of held-out method LBs ===')
print(f'{"method":14s} {"CV(uniform)":>12s} {"pred(min-KL)":>13s} {"pred(boot)":>11s} {"pred(mcmc)":>11s} {"observed LB":>12s}')
for nm, ssecol, ncol, obs in [('U2Net(exp137)', 'sse_u2net', 'n_u', 9.130),
                              ('HGB(exp170)', 'sse_hgb', 'n_h', 8.853)]:
    ok = m[ssecol].notna()
    sse = m.loc[ok, ssecol].values; nn = m.loc[ok, ncol].values
    cv = pooled_w(sse, nn, np.ones(ok.sum()))
    pk = pooled_w(sse, nn, m.loc[ok, 'w_klt'].values)
    pb = pooled_w(sse, nn, m.loc[ok, 'prop_boot'].values)
    pm = pooled_w(sse, nn, m.loc[ok, 'inc_prob'].values)
    print(f'{nm:14s} {cv:12.3f} {pk:13.3f} {pb:11.3f} {pm:11.3f} {obs:12.3f}')
    print(f'{"  gap CV->LB":14s} {"":12s} min-KL pred gap={pk-cv:+.3f}  boot={pb-cv:+.3f}  mcmc={pm-cv:+.3f}  observed gap={obs-cv:+.3f}')

m.to_csv(os.path.join(HERE, 's6_holdout.csv'), index=False)
print('\nsaved s6_holdout.csv')
