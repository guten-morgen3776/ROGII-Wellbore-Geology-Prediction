"""exp175 s9 — 敵対検証で挙がった2点を自前で決着。
(a) 'ESS 691/773 は穏やか' の基準: 自然 point-ESS(w=1, 井のnが不均一)を計算し比較。
(b) joint-feasibility に判別力があるか: 相関考慮 Mahalanobis で観測LBの位置を測り,
    反実仮想(相関構造を破るLB)を棄却できるかを確認。
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import load, ARMS, LB, TARGET_ARMS, N_PUBLIC

HERE = os.path.dirname(os.path.abspath(__file__))
df = load()
n = df['n'].values.astype(float)
q = n / n.sum()

# (a) natural point-ESS baseline
nat_ess = 1.0 / (q**2).sum()
print('(a) natural point-ESS (w=1)         = %.1f / %d wells' % (nat_ess, len(df)))
print('    reweighted point-ESS (min-KL)   = 690.8')
print('    => reweight keeps %.1f%% of the natural ESS (mild if ~100%%)'
      % (100*690.8/nat_ess))

# (b) feasibility discriminating power via correlation-aware Mahalanobis
B = np.load(os.path.join(HERE, 's1_boot.npz'))
rmse_d = B['rmse_d']
tj = [ARMS.index(a) for a in TARGET_ARMS]
X = rmse_d[:, tj]                       # [NBOOT, 5] draw cloud
mu = X.mean(0); C = np.cov(X.T)
Cinv = np.linalg.pinv(C)
def maha2(v):
    d = v - mu
    return float(d @ Cinv @ d)
lbv = np.array([LB[a] for a in TARGET_ARMS])
d_obs = maha2(lbv)
# empirical p: fraction of draws with larger Mahalanobis (how central is observed LB)
dcloud = ((X - mu) @ Cinv * (X - mu)).sum(1)
p_emp = (dcloud > d_obs).mean()
print('\n(b) observed LB Mahalanobis^2 = %.2f (df~5, chi2 p=%.3f)' % (d_obs, 1 - chi2.cdf(d_obs, 5)))
print('    empirical: %.1f%% of random 52-draws are FURTHER from center than observed LB'
      % (100*p_emp), '=> observed LB is a typical/central draw' if p_emp > 0.2 else '=> peripheral')

# counterfactuals: does the test REJECT impossible LB vectors?
print('\n    counterfactual LB vectors (can the feasibility test reject?):')
tests = {
    'observed LB': lbv,
    'all -3ft (uniformly easy)': lbv * 0 + np.array([LB[a] for a in TARGET_ARMS]) - 3.0,
    'PF easy + UK also easy (break anti-corr)': np.array([8.9, 8.6, 9.1, 15.9, 8.5]),
    'PF hard + UK easy': np.array([13.0, 12.5, 12.8, 15.9, 8.5]),
    'all at CV': np.array([np.sqrt(df[f'sse_{a}'].sum()/n.sum()) for a in TARGET_ARMS]),
}
for name, v in tests.items():
    dm = maha2(v)
    p = 1 - chi2.cdf(dm, 5)
    # also min |z| achievable: closest draw
    std = X.std(0)
    zmax = (np.abs((X - v) / std).max(1)).min()
    print(f'      {name:42s} maha^2={dm:8.1f} chi2p={p:7.4f} best-draw zmax={zmax:5.2f} '
          f'{"ACHIEVABLE" if zmax<1.0 else "REJECTED (no draw close)"}')

print('\n=> if impossible vectors get zmax>>1 (no matching draw) while observed LB has zmax~0,')
print('   the feasibility test HAS discriminating power (not vacuous).')
