"""exp175 s5 — 正しい機序: persistence(LB≈CV)を不変アンカーに,
public draw は (1) PF-excess-over-persistence 井を過少代表(PF↓, pers不変),
(2) UK-excess-over-persistence 井を過剰代表(UK↑, pers不変)。両者は別集合。
2-lever sweep で全5 LB を pers 不変のまま再現できるか検証。"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import ARMS, LB

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 's4_per_well.csv'))
n = df['n'].values.astype(float)
nwell = len(df)
for a in ['base', 'selector', 'uk', 'pers', 'combined']:
    df[f'rmse_{a}'] = np.sqrt(df[f'sse_{a}'] / df['n'])

def pooled(w, arm):
    w = np.asarray(w, float)
    return np.sqrt((df[f'sse_{arm}'].values * w).sum() / (n * w).sum())

# excess-over-persistence per well (how much a method fails BEYOND intrinsic wander)
df['pf_exc'] = df['rmse_base'] - df['rmse_pers']
df['uk_exc'] = df['rmse_uk'] - df['rmse_pers']
from scipy.stats import spearmanr
print('spearman(pf_exc, uk_exc) = %.3f  (different wells fail PF vs UK)'
      % spearmanr(df['pf_exc'], df['uk_exc']).correlation)

# divergence set = PF fails hardest beyond persistence; uk-fail set = UK fails hardest beyond persistence
pf_div = df['pf_exc'] >= df['pf_exc'].quantile(0.90)     # top 10%
uk_fail = df['uk_exc'] >= df['uk_exc'].quantile(0.90)
print('PF-div wells=%d, UK-fail wells=%d, overlap=%d'
      % (pf_div.sum(), uk_fail.sum(), (pf_div & uk_fail).sum()))
print('\nPF-div set: base pooled=%.2f pers=%.2f uk=%.2f (PF≫pers, uk near pers)'
      % (pooled(pf_div, 'base'), pooled(pf_div, 'pers'), pooled(pf_div, 'uk')))
print('UK-fail set: uk pooled=%.2f pers=%.2f base=%.2f (UK≫pers)'
      % (pooled(uk_fail, 'uk'), pooled(uk_fail, 'pers'), pooled(uk_fail, 'base')))

# ---- 2-lever sweep: down-weight PF-div by fA, up-weight UK-fail by fB ----
print('\n=== 2-lever sweep (down-weight PF-div=fA, up-weight UK-fail=fB) ===')
best = None
for fA in np.linspace(0.0, 1.0, 21):
    for fB in np.linspace(1.0, 6.0, 26):
        w = np.ones(nwell)
        w[pf_div.values] *= fA
        w[uk_fail.values] *= fB
        vb = pooled(w, 'base'); vs = pooled(w, 'selector')
        vu = pooled(w, 'uk'); vp = pooled(w, 'pers'); vc = pooled(w, 'combined')
        err = ((vb-LB['base'])**2 + (vs-LB['selector'])**2 + (vu-LB['uk'])**2
               + (vp-LB['pers'])**2 + (vc-LB['combined'])**2)
        if best is None or err < best[0]:
            best = (err, fA, fB, vb, vs, vu, vp, vc)
err, fA, fB, vb, vs, vu, vp, vc = best
print(f'best fA(down PF-div)={fA:.2f}  fB(up UK-fail)={fB:.2f}  rms_err={np.sqrt(err/5):.3f} ft')
print(f'  reproduced: base={vb:.3f} selector={vs:.3f} combined={vc:.3f} uk={vu:.3f} pers={vp:.3f}')
print(f'  LB targets: base={LB["base"]:.3f} selector={LB["selector"]:.3f} combined={LB["combined"]:.3f} uk={LB["uk"]:.3f} pers={LB["pers"]:.3f}')
# effective well counts implied
wbest = np.ones(nwell); wbest[pf_div.values]*=fA; wbest[uk_fail.values]*=fB
# translate to expected counts in a 52-well analog (point-weighted share -> well share approx)
share = (wbest*n); share/=share.sum()
print(f'\n  PF-div: train {pf_div.sum()}/{nwell} ({100*pf_div.sum()/nwell:.1f}%) '
      f'-> public point-share {100*share[pf_div.values].sum():.1f}% (train share {100*(n*pf_div.values).sum()/n.sum():.1f}%)')
print(f'  UK-fail: train {uk_fail.sum()}/{nwell} ({100*uk_fail.sum()/nwell:.1f}%) '
      f'-> public point-share {100*share[uk_fail.values].sum():.1f}% (train share {100*(n*uk_fail.values).sum()/n.sum():.1f}%)')

# ---- confirm min-KL propensity gradient matches these regimes ----
klt = pd.read_csv(os.path.join(HERE, 's2_per_well.csv'))[['wid', 'prop_klt']]
df = df.merge(klt, on='wid', how='left')
print('\n=== min-KL propensity by regime (>1 over-represented) ===')
for nm, m in [('PF-div (PF≫pers)', pf_div), ('UK-fail (UK≫pers)', uk_fail),
              ('neither', ~(pf_div | uk_fail))]:
    print(f'  {nm:22s}: prop_klt mean={df.loc[m.values,"prop_klt"].mean():.3f}  n={m.sum()}')

df['pf_div'] = pf_div.values; df['uk_fail'] = uk_fail.values
df.to_csv(os.path.join(HERE, 's5_per_well.csv'), index=False)
print('\nsaved s5_per_well.csv')
