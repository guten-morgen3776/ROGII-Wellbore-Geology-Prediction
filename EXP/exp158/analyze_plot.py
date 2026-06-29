"""exp158 analysis figure: AMCL-PF vs deployed baseline (honest 773).
Reads amcl_per_well.csv (written by run_amcl_cv.py --combine). Produces amcl_result.png:
  A) pooled RMSE per motion (vs baseline & persistence)
  B) between/within decomposition (irreducible offset vs scatter)
  C) thin-tail screen: cumulative gain vs well-rank (diffuse line vs tail-concentrated knee)
  D) per-well base vs AMCL RMSE scatter, colored by injection activity (does firing help or hurt?)
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 'amcl_per_well.csv'))
Ntot = df.n.sum()
PERSIST = float(np.sqrt(df.persist_sse.sum() / Ntot))

motions = [c[4:] for c in df.columns if c.startswith('sse_')]
amcl = [m for m in motions if m != 'baseline']
base_sse = df['sse_baseline'].values
nn = df.n.values
base_rmse = np.sqrt(base_sse / nn)


def pooled(m):
    return float(np.sqrt(df[f'sse_{m}'].sum() / Ntot))


def betweenwithin(m):
    sse = df[f'sse_{m}'].values; se = df[f'sumerr_{m}'].values
    between = np.sqrt(np.sum(se ** 2 / nn) / Ntot)
    within = np.sqrt(np.sum(sse - se ** 2 / nn) / Ntot)
    return between, within


pb = pooled('baseline')
fig, ax = plt.subplots(2, 2, figsize=(15, 11))
COL = {'baseline': '#444444'}
palette = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']
for i, m in enumerate(amcl):
    COL[m] = palette[i % len(palette)]

# --- A) pooled RMSE ---
a = ax[0, 0]
allm = ['baseline'] + amcl
vals = [pooled(m) for m in allm]
bars = a.bar(range(len(allm)), vals, color=[COL[m] for m in allm])
a.axhline(PERSIST, ls='--', color='gray', lw=1)
a.text(len(allm) - 0.5, PERSIST + 0.05, f'persistence {PERSIST:.3f}', ha='right', color='gray', fontsize=9)
a.axhline(pb, ls=':', color='#444444', lw=1)
for j, (m, v) in enumerate(zip(allm, vals)):
    d = v - pb
    lbl = f'{v:.3f}' if m == 'baseline' else f'{v:.3f}\n({d:+.3f})'
    a.text(j, v + 0.05, lbl, ha='center', va='bottom', fontsize=9,
           color=('#444' if m == 'baseline' else ('green' if d < 0 else 'red')))
a.set_xticks(range(len(allm))); a.set_xticklabels(allm, rotation=15)
a.set_ylabel('pooled RMSE (ft)')
a.set_title(f'A) honest 773 pooled RMSE — baseline={pb:.3f}（vs base Δ併記）')
a.set_ylim(0, max(vals + [PERSIST]) * 1.12)

# --- B) between / within ---
b = ax[0, 1]
x = np.arange(len(allm)); wbar = 0.38
bw = {m: betweenwithin(m) for m in allm}
b.bar(x - wbar / 2, [bw[m][0] for m in allm], wbar, label='between（井別offset=irreducible）', color='#8c564b')
b.bar(x + wbar / 2, [bw[m][1] for m in allm], wbar, label='within（軌道scatter）', color='#17becf')
b.set_xticks(x); b.set_xticklabels(allm, rotation=15)
b.set_ylabel('RMSE成分 (ft)'); b.legend(fontsize=8)
b.set_title('B) between/within 分解（b²+w²=pooled²）')

# --- C) thin-tail screen: cumulative gain vs well rank ---
c = ax[1, 0]
order = np.argsort(base_sse)[::-1]      # worst baseline wells first
n_w = len(df); k5 = max(1, int(round(0.05 * n_w)))
frac_rank = (np.arange(n_w) + 1) / n_w
for m in amcl:
    d_sse = df[f'sse_{m}'].values - base_sse     # neg=gain
    gain = -d_sse[order]                          # pos=improvement, worst-well first
    cum = np.cumsum(gain)
    tot = cum[-1]
    norm = cum / tot if abs(tot) > 1e-9 else cum
    c.plot(frac_rank, norm, label=f'{m} (総gain={tot:+.0f} SSE)', color=COL[m], lw=1.8)
c.axvline(0.05, ls='--', color='red', lw=1)
c.text(0.06, 0.1, 'worst-5%井', color='red', fontsize=9)
c.plot([0, 1], [0, 1], ls=':', color='gray', lw=1, label='完全diffuse（井寄与均一）')
c.set_xlabel('井ランク（baseline SSE降順の累積割合）')
c.set_ylabel('累積gainの割合')
c.set_title('C) thin-tailスクリーン：worst井に左肩で飽和→tail限定=LB非転移')
c.legend(fontsize=8, loc='lower right'); c.set_xlim(0, 1); c.grid(alpha=0.3)

# --- D) per-well base vs AMCL RMSE, colored by injection ---
d = ax[1, 1]
m0 = amcl[-1] if amcl else None       # most active variant (last in bracket)
if m0 is not None:
    m_rmse = np.sqrt(df[f'sse_{m0}'].values / nn)
    fired = df[f'inj_events_{m0}'].values > 0 if f'inj_events_{m0}' in df.columns else np.zeros(n_w, bool)
    d.scatter(base_rmse[~fired], m_rmse[~fired], s=10, c='#bbbbbb', label='注入なし井', alpha=0.6)
    d.scatter(base_rmse[fired], m_rmse[fired], s=18, c='#d62728', label='注入発火井', alpha=0.8)
    lim = max(base_rmse.max(), m_rmse.max()) * 1.05
    d.plot([0, lim], [0, lim], ls='--', color='k', lw=1)
    d.set_xlabel('baseline 井別RMSE (ft)'); d.set_ylabel(f'{m0} 井別RMSE (ft)')
    d.set_title(f'D) {m0}: 対角線上=不変／上=悪化・下=改善（赤=注入発火）')
    d.legend(fontsize=8); d.set_xlim(0, lim); d.set_ylim(0, lim)

plt.tight_layout()
out = os.path.join(HERE, 'amcl_result.png')
plt.savefig(out, dpi=110, bbox_inches='tight')
print(f'saved {out}')

# also print a compact text summary for the README
print(f'\n=== summary | {n_w} wells | persist={PERSIST:.4f} | baseline={pb:.4f} ===')
for m in amcl:
    bt, wi = betweenwithin(m); p = pooled(m)
    d_sse = df[f'sse_{m}'].values - base_sse
    tot = d_sse.sum()
    tail_share = (d_sse[order[:k5]].sum() / tot * 100) if abs(tot) > 1e-9 else float('nan')
    m_rmse = np.sqrt(df[f'sse_{m}'].values / nn)
    med_d = float(np.median(m_rmse - base_rmse))
    n_impr = int((d_sse < -1e-9).sum()); n_wors = int((d_sse > 1e-9).sum())
    fired = int((df[f'inj_events_{m}'] > 0).sum()) if f'inj_events_{m}' in df.columns else 0
    print(f'{m:12s} pooled={p:.4f} ({p-pb:+.4f}) between={bt:.3f} within={wi:.3f} | '
          f'%gain@w5%={tail_share:5.1f} med_dRMSE={med_d:+.4f} #impr={n_impr} #wors={n_wors} fired_on={fired}井')
