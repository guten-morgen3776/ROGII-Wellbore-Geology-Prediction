"""exp175 s3 — 52井部分集合の事後分布を MCMC でサンプルし,全5 LB を厳密再現する
public-analog 集合を復元。per-well 事後包含確率 + regime 構成(PF-catastrophic / UK-hard /
easy)を train と比較。代表集合も出力。"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import load, ARMS, LB, TARGET_ARMS, N_PUBLIC

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(7)
df = load()
nwell = len(df)
n = df['n'].values.astype(float)
tj = TARGET_ARMS
tidx = [ARMS.index(a) for a in tj]
SSE = np.column_stack([df[f'sse_{a}'].values for a in tj])   # [773,5]
lbv = np.array([LB[a] for a in tj])
t2 = lbv**2
# tight tolerance so matched sets truly reproduce every LB (~0.12 ft or 1.2% of LB)
sig = np.maximum(0.12, 0.012 * lbv)

def rmse_of(sum_sse, sum_n):
    return np.sqrt(sum_sse / sum_n)

def logp(sum_sse, sum_n):
    r = rmse_of(sum_sse, sum_n)
    return -0.5 * (((r - lbv) / sig)**2).sum()

# ---- MCMC: swap moves ----
NCHAIN = 8
BURN = 40_000
ITERS = 260_000
THIN = 100
incl = np.zeros(nwell)          # posterior inclusion count (weighted by samples)
nsamp = 0
best = None; best_lp = -1e18
samples = []                    # store thinned sets (subset of chains)
acc_total = 0; prop_total = 0
for c in range(NCHAIN):
    # init from a random draw, then anneal toward LB
    cur = RNG.choice(nwell, size=N_PUBLIC, replace=False)
    inS = np.zeros(nwell, bool); inS[cur] = True
    ssum = SSE[cur].sum(0); nsum = n[cur].sum()
    lp = logp(ssum, nsum)
    for it in range(BURN + ITERS):
        # anneal temperature during burn-in to reach the LB basin
        if it < BURN:
            T = 1.0 + 20.0 * (1 - it / BURN)
        else:
            T = 1.0
        out_pos = RNG.integers(N_PUBLIC)
        i_out = cur[out_pos]
        i_in = RNG.integers(nwell)
        while inS[i_in]:
            i_in = RNG.integers(nwell)
        nssum = ssum - SSE[i_out] + SSE[i_in]
        nnsum = nsum - n[i_out] + n[i_in]
        nlp = logp(nssum, nnsum)
        prop_total += 1
        if np.log(RNG.random()) < (nlp - lp) / T:
            inS[i_out] = False; inS[i_in] = True
            cur[out_pos] = i_in
            ssum, nsum, lp = nssum, nnsum, nlp
            acc_total += 1
        if it >= BURN and (it - BURN) % THIN == 0:
            incl[cur] += 1
            nsamp += 1
            if lp > best_lp:
                best_lp = lp; best = cur.copy()
            if c < 3:
                samples.append(cur.copy())

inc_prob = incl / nsamp
base_inc = N_PUBLIC / nwell
df['inc_prob'] = inc_prob
df['prop_mcmc'] = inc_prob / base_inc
print('MCMC: samples=%d accept=%.3f' % (nsamp, acc_total / prop_total))
# best set rmse
bs = SSE[best].sum(0); bn = n[best].sum()
print('best set rmse:', dict(zip(tj, np.round(rmse_of(bs, bn), 3))), 'vs LB', dict(zip(tj, lbv)))
print('best set logp=%.3f' % best_lp)

# ---- regime composition ----
# PF-catastrophic = worst wells by base per-well SSE (contribute most to base pooled SSE)
order_pf = np.argsort(-df['sse_base'].values)
cum_pf = np.cumsum(df['sse_base'].values[order_pf]) / df['sse_base'].sum()
n39 = int((cum_pf < 0.51).sum()) + 1     # wells making up ~51% of base SSE (exp135 tail)
pf_tail = set(order_pf[:n39].tolist())
df['is_pf_tail'] = df.index.isin(pf_tail)
# UK-hard = top quintile by uk per-well MSE
uk_thr = np.quantile(df['mse_uk'], 0.8)
df['is_uk_hard'] = df['mse_uk'] >= uk_thr
# easy-both = low base MSE AND low uk MSE (bottom half both)
df['is_easy'] = (df['mse_base'] <= df['mse_base'].median()) & (df['mse_uk'] <= df['mse_uk'].median())

print(f'\nPF-catastrophic tail = {n39} wells (=~51% of base SSE, cf exp135 "39 wells")')
def expected_count(mask):
    # expected # of such wells in public analog (sum of inc_prob over mask), vs uniform 52-draw
    exp_pub = inc_prob[mask.values].sum()
    exp_uni = base_inc * mask.sum()
    return exp_pub, exp_uni, mask.sum()
for nm, mask in [('PF-catastrophic', df['is_pf_tail']),
                 ('UK-hard(top20%)', df['is_uk_hard']),
                 ('easy-both', df['is_easy'])]:
    ep, eu, tot = expected_count(mask)
    print(f'  {nm:18s}: train has {tot:3d}/{nwell}  '
          f'-> public-analog E[#]={ep:5.2f}  (uniform 52-draw E[#]={eu:5.2f})  '
          f'ratio={ep/eu:.2f}')

# SSE-share reproduced: fraction of each arm's pooled SSE the tail contributes
print('\nshare of pooled SSE from PF-catastrophic tail:')
for a in ['base', 'selector', 'uk', 'pers']:
    tail_share = df.loc[df['is_pf_tail'], f'sse_{a}'].sum() / df[f'sse_{a}'].sum()
    print(f'  {a:10s}: {100*tail_share:.1f}% of full pooled SSE')

df.to_csv(os.path.join(HERE, 's3_per_well.csv'), index=False)
np.savez(os.path.join(HERE, 's3_mcmc.npz'), inc_prob=inc_prob,
         best_set=df['wid'].values[best], samples=np.array(samples))
# dump the representative (MAP) set
rep = df.iloc[best][['wid', 'n', 'code', 'mse_base', 'mse_uk', 'mse_pers',
                     'seedstd_mean', 'ps_dist', 'lat_len']].copy()
rep.to_csv(os.path.join(HERE, 's3_representative_set.csv'), index=False)
print('\nsaved s3_per_well.csv, s3_mcmc.npz, s3_representative_set.csv')
