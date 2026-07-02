"""exp175 s4 — 統一機序の検証: 「PF-tail 井の過少代表」が PF↓ と UK↑ を同時に生むか。
2x2 regime (PF-hard x UK-hard) の propensity と, PF-tail 井の UK-相対難度を調べる。"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import ARMS, LB, TARGET_ARMS, N_PUBLIC

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 's3_per_well.csv'))
n = df['n'].values.astype(float)
nwell = len(df)

def pooled(mask_or_w, arm):
    w = mask_or_w.astype(float)
    return np.sqrt((df[f'sse_{arm}'].values * w).sum() / (n * w).sum())

# per-well RMSE per arm
for a in ['base', 'selector', 'uk', 'pers']:
    df[f'rmse_{a}'] = np.sqrt(df[f'mse_{a}'])

full_uk = pooled(np.ones(nwell), 'uk')
full_base = pooled(np.ones(nwell), 'base')
print('full pooled: base=%.3f  uk=%.3f' % (full_base, full_uk))

# ---- are PF-catastrophic wells UK-favorable? ----
pf_tail = df['is_pf_tail'].values
print('\n=== PF-catastrophic tail (%d wells) relative difficulty ===' % pf_tail.sum())
for a in ['base', 'selector', 'uk', 'pers']:
    # pooled rmse restricted to tail wells (point-weighted within tail)
    tail_pooled = pooled(pf_tail, a)
    rest_pooled = pooled(~pf_tail, a)
    print(f'  {a:10s}: tail-only pooled={tail_pooled:6.2f}  rest pooled={rest_pooled:6.2f}  '
          f'(full={pooled(np.ones(nwell),a):6.2f})  tail {"HARDER" if tail_pooled>pooled(np.ones(nwell),a) else "EASIER"}')

# leave-tail-out effect: remove the PF-tail from full -> what happens to each arm?
print('\n=== effect of removing ALL PF-tail wells from the 773 population ===')
for a in ['base', 'selector', 'uk', 'pers']:
    f = pooled(np.ones(nwell), a); r = pooled(~pf_tail, a)
    print(f'  {a:10s}: {f:6.3f} -> {r:6.3f}  (delta {r-f:+.3f})')

# ---- 2x2 regime: PF-hard x UK-hard (top-tercile by per-well RMSE) ----
pf_hi = df['rmse_base'] >= df['rmse_base'].quantile(2/3)
uk_hi = df['rmse_uk'] >= df['rmse_uk'].quantile(2/3)
prop = df['prop_mcmc'].values
print('\n=== 2x2 regime propensity (prop_mcmc; >1 over-represented in public) ===')
print(f'{"":14s}{"UK-easy":>12s}{"UK-hard":>12s}')
for pf_lab, pf_m in [('PF-easy', ~pf_hi), ('PF-hard', pf_hi)]:
    cells = []
    for uk_m in [~uk_hi, uk_hi]:
        cell = pf_m & uk_m
        cells.append(f'{prop[cell.values].mean():.2f}(n{cell.sum()})')
    print(f'{pf_lab:14s}{cells[0]:>12s}{cells[1]:>12s}')

# correlation of per-well base vs uk error (do the same wells fail both?)
from scipy.stats import spearmanr
c = spearmanr(df['rmse_base'], df['rmse_uk']).correlation
print(f'\nspearman(rmse_base, rmse_uk) = {c:.3f}  (low=>PF-fail and UK-fail are DIFFERENT wells)')

# ---- decompose: reconstruct LB by scaling the PF-tail representation ----
# sweep a single knob: down-weight PF-tail wells by factor f, keep rest=1, see all arms
print('\n=== single-knob sweep: down-weight PF-tail by factor f ===')
print(f'{"f":>5s}  ' + '  '.join(f'{a:>8s}' for a in ['base','selector','uk','pers']))
for f in [1.0, 0.8, 0.66, 0.5, 0.3, 0.0]:
    w = np.where(pf_tail, f, 1.0)
    vals = [pooled(w, a) for a in ['base', 'selector', 'uk', 'pers']]
    print(f'{f:5.2f}  ' + '  '.join(f'{v:8.3f}' for v in vals))
print('LB targets:            ' + '  '.join(f'{LB[a]:8.3f}' for a in ['base','selector','uk','pers']))

df.to_csv(os.path.join(HERE, 's4_per_well.csv'), index=False)
print('\nsaved s4_per_well.csv')
