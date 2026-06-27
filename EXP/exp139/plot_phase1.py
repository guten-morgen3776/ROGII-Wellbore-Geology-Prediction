"""exp139 Phase1 可視化。phase1_per_well.csv(combine 後)から4面PNG。
日本語化け対策に japanize-matplotlib。"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 'phase1_per_well.csv'))
N = df.n.sum()
SM_STDS = [4, 8, 12, 15, 20]
MM_FRACS = [0.1, 0.2, 0.3, 0.4]

def pooled(c): return float(np.sqrt(df[c].sum() / N))
def pw(c): return np.sqrt(df[c] / df.n)

fig, ax = plt.subplots(2, 2, figsize=(14, 10))

# (1) argmin vs PF: 平滑バイアス カーブ
a = ax[0, 0]
sm_arg = [pooled(f'sm_argmin_sse_{s}') for s in SM_STDS]
a.plot(SM_STDS, sm_arg, 'o-', label='argmin-decode', color='tab:orange')
a.plot([15], [pooled('sm15_pf_sse')], 'P', ms=14, color='tab:blue', label='PF-decode @std15')
a.plot(SM_STDS, SM_STDS, '--', color='gray', lw=1, label='y=std (理論argmin)')
a.axhline(pooled('persist_sse'), ls=':', color='k', label=f'persist {pooled("persist_sse"):.2f}')
a.axhline(11.08, ls=':', color='tab:red', label='deployed PF 11.08')
a.set_xlabel('平滑バイアス std (ft)'); a.set_ylabel('pooled RMSE (ft)')
a.set_title('(1) 平滑バイアス(単峰): PF vs argmin'); a.legend(fontsize=8); a.grid(alpha=0.3)

# (2) argmin vs PF: 多峰 カーブ
b = ax[0, 1]
mm_arg = [pooled(f'mm_argmin_sse_{int(f*100):02d}') for f in MM_FRACS]
b.plot(MM_FRACS, mm_arg, 'o-', label='argmin-decode', color='tab:orange')
b.plot([0.3], [pooled('mm_pf_sse')], 'P', ms=14, color='tab:blue', label='PF-decode @f0.3')
b.axhline(pooled('persist_sse'), ls=':', color='k', label=f'persist {pooled("persist_sse"):.2f}')
b.axhline(11.08, ls=':', color='tab:red', label='deployed PF 11.08')
b.set_xlabel('デコイ優勢割合 frac'); b.set_ylabel('pooled RMSE (ft)')
b.set_title('(2) 多峰デコイ: PF vs argmin'); b.legend(fontsize=8); b.grid(alpha=0.3)

# (3) per-well RMSE 分布
c = ax[1, 0]
for name, col, color in [('persist', 'persist_sse', 'k'),
                         ('PF smoothBias15', 'sm15_pf_sse', 'tab:blue'),
                         ('PF multimodal30', 'mm_pf_sse', 'tab:green'),
                         ('argmin multimodal30', 'mm_argmin_sse_30', 'tab:orange')]:
    c.hist(np.clip(pw(col), 0, 40), bins=40, histtype='step', lw=1.8, color=color, label=name)
c.set_xlabel('per-well RMSE (ft)'); c.set_ylabel('井数')
c.set_title('(3) per-well RMSE 分布'); c.legend(fontsize=8); c.grid(alpha=0.3)

# (4) pooled まとめ棒
d = ax[1, 1]
items = [('persist', pooled('persist_sse')),
         ('deployedPF\n(GR,11.08)', 11.08),
         ('oracle\nPF', pooled('ora_pf_sse')),
         ('smooth15\nargmin', pooled('sm_argmin_sse_15')),
         ('smooth15\nPF', pooled('sm15_pf_sse')),
         ('mm0.3\nargmin', pooled('mm_argmin_sse_30')),
         ('mm0.3\nPF', pooled('mm_pf_sse'))]
names = [x[0] for x in items]; vals = [x[1] for x in items]
colors = ['k', 'tab:red', 'tab:purple', 'tab:orange', 'tab:blue', 'tab:orange', 'tab:green']
d.bar(names, vals, color=colors)
for i, v in enumerate(vals):
    d.text(i, v + 0.1, f'{v:.2f}', ha='center', fontsize=8)
d.axhline(11.08, ls=':', color='tab:red')
d.set_ylabel('pooled RMSE (ft)'); d.set_title('(4) pooled 比較'); d.grid(alpha=0.3, axis='y')
plt.setp(d.get_xticklabels(), fontsize=7)

plt.suptitle(f'exp139 Phase1: 劣化oracle感度 (773井 honest, sanity persist={pooled("persist_sse"):.4f})',
             fontsize=13)
plt.tight_layout()
out = os.path.join(HERE, 'phase1_degraded.png')
plt.savefig(out, dpi=110, bbox_inches='tight')
print('saved', out)
