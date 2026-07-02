"""exp175 s2 — public-analog 分布の逆推定。
(A) min-KL 指数傾斜(population view): p_i ∝ q_i·exp(θ·m_i), 5 LB moment を厳密一致。
(B) bootstrap propensity(nonparametric): LB を再現する random 52-draw に各井が入る相対頻度。
両者で「どの井が over/under-represented か」を求め、実 well-property と相関を取る。
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import load, ARMS, LB, TARGET_ARMS, N_PUBLIC

HERE = os.path.dirname(os.path.abspath(__file__))
df = load()
nwell = len(df)
n = df['n'].values.astype(float)
q = n / n.sum()                                   # train point-share
tj = TARGET_ARMS
m = np.column_stack([df[f'mse_{a}'].values for a in tj])   # [773, 5] per-well MSE
t = np.array([LB[a]**2 for a in tj])              # target MSE (LB^2)
cv2 = (q[:, None] * m).sum(axis=0)                # train pooled MSE == CV^2
print('train pooled MSE (CV^2):', dict(zip(tj, np.round(np.sqrt(cv2), 3))))
print('target sqrt(t)  (LB)  :', dict(zip(tj, np.round(np.sqrt(t), 3))))

# ---- (A) min-KL exponential tilt ----
# standardize columns for conditioning (solution invariant)
mu = m.mean(0); sd = m.std(0)
ms = (m - mu) / sd
ts = (t - mu) / sd
def negobj(theta):
    z = ms @ theta
    z -= z.max()
    ew = q * np.exp(z)
    Z = ew.sum()
    p = ew / Z
    # match moments: E_p[ms] = ts  ->  minimize logZ - theta·ts (convex dual)
    logZ = np.log(Z) + (ms @ theta).max()
    val = logZ - theta @ ts
    grad = (p[:, None] * ms).sum(0) - ts
    return val, grad
res = minimize(negobj, np.zeros(len(tj)), jac=True, method='L-BFGS-B',
               options=dict(maxiter=5000, ftol=1e-14, gtol=1e-12))
theta = res.x
z = ms @ theta; z -= z.max()
w = np.exp(z)                                     # per-well reweight (rel. to natural mass)
p = q * w; p /= p.sum()                           # reweighted point-share
achieved = (p[:, None] * m).sum(0)
print('\n[min-KL] achieved LB:', dict(zip(tj, np.round(np.sqrt(achieved), 3))),
      '| solver ok=', res.success, 'gnorm=%.2e' % np.linalg.norm(res.jac))
ess_pts = 1.0 / (p**2).sum()                      # effective #points-mass concentration
# effective #wells: interpret p as point-share; convert to well-inclusion propensity
# well weight w_i normalized so mean over wells of (w_i) ~ representation multiplier
wnorm = w / (w * q).sum() * q.sum()               # so that sum_i q_i*wnorm_i = 1 ... keep raw ratio
prop_klt = w / np.average(w, weights=q)           # propensity: >1 = over-represented (point-weighted)
df['w_klt'] = w
df['prop_klt'] = prop_klt
print('[min-KL] theta(std units):', dict(zip(tj, np.round(theta, 3))))
print('[min-KL] point-ESS = %.1f (of %d pts)' % (ess_pts, len(df)))

# ---- (B) bootstrap propensity ----
B = np.load(os.path.join(HERE, 's1_boot.npz'))
draws = B['draws']; rmse_d = B['rmse_d']; std_j = B['std_j']; lbv = B['lbv']
tidx = [ARMS.index(a) for a in tj]
z_d = (rmse_d[:, tidx] - lbv) / std_j
zmax = np.abs(z_d).max(axis=1)
# soft Gaussian weight on draws (bandwidth h in z-units); tight so only LB-like draws count
for h in [0.4]:
    dw = np.exp(-0.5 * (z_d**2).sum(axis=1) / h**2)
    dw /= dw.sum()
    # per-well inclusion prob under weighted draws vs uniform (52/773)
    inc = np.zeros(nwell)
    # accumulate weighted inclusion
    for b in range(len(draws)):
        inc[draws[b]] += dw[b]
    base_inc = N_PUBLIC / nwell
    prop_boot = inc / base_inc
    df[f'prop_boot'] = prop_boot
    nmatch_eff = 1.0 / (dw**2).sum()
    print(f'\n[boot h={h}] effective #matching draws={nmatch_eff:.0f}  '
          f'(tight draws with all|z|<0.5: {(zmax<0.5).sum()})')

# ---- correlate propensity with properties ----
props = ['mse_base', 'mse_selector', 'mse_uk', 'mse_pers', 'seedstd_mean',
         'seedstd_max', 'disagree_rms', 'alias_frac', 'ps_dist', 'lat_len',
         'n_eval', 'md_eval_span', 'tw_span', 'dip_deg', 'r2_full',
         'var_ratio_lat', 'z_span', 'zdip_eval', 'z_curv_eval', 'tortuosity',
         'gr_std_eval', 'tw_covers_band', 'tw_margin_lo']
print('\n=== propensity vs property (Spearman) ===')
print(f'{"property":18s} {"corr_klt":>9s} {"corr_boot":>9s}')
rows = []
from scipy.stats import spearmanr
for pr in props:
    if pr not in df.columns:
        continue
    v = df[pr].values.astype(float)
    ok = np.isfinite(v)
    ck = spearmanr(df['prop_klt'].values[ok], v[ok]).correlation
    cb = spearmanr(df['prop_boot'].values[ok], v[ok]).correlation
    print(f'{pr:18s} {ck:9.3f} {cb:9.3f}')
    rows.append(dict(prop=pr, corr_klt=ck, corr_boot=cb))
pd.DataFrame(rows).to_csv(os.path.join(HERE, 's2_prop_corr.csv'), index=False)

df.to_csv(os.path.join(HERE, 's2_per_well.csv'), index=False)
print('\nsaved s2_per_well.csv, s2_prop_corr.csv')
