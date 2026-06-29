"""exp159 mechanism screen の図化 (v2 full-band identifiability + v3 PF-regime level test)."""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try: import japanize_matplotlib  # noqa
except Exception: pass

HERE = os.path.dirname(os.path.abspath(__file__))
v3 = json.load(open(f'{HERE}/mechanism_v3_summary.json'))
v2 = json.load(open(f'{HERE}/mechanism_summary.json'))['summary']

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# --- panel A: v3 (faithful PF regime) RMSE vs prior strength ---
ax = axes[0]
sigmas = ['flat', 'sp24', 'sp12', 'sp6']
xlab = ['平坦\n(純GR)', 'σp=24\n(動作点)', 'σp=12', 'σp=6']
x = np.arange(len(sigmas))
styles = {'single': ('#000000', 'o', 3.0, '1点照合(現状PF)'),
          'win61': ('#d1495b', 's', 1.8, '窓61'),
          'win201': ('#e3a008', '^', 1.8, '窓201'),
          'win61_comb': ('#30638e', 'D', 1.8, '窓61+平滑(多角化)')}
for name, (col, mk, lw, lab) in styles.items():
    ys = [v3[name][s] for s in sigmas]
    ax.plot(x, ys, marker=mk, color=col, lw=lw, ms=8, label=lab)
ax.axvline(1, color='gray', ls=':', alpha=0.6)
ax.text(1.02, ax.get_ylim()[1]*0.97, '実効動作点\n(1点が最良)', fontsize=9, color='gray', va='top')
ax.set_xticks(x); ax.set_xticklabels(xlab)
ax.set_ylabel('レベル推定 RMSE (ft)  ※低いほど良い照合')
ax.set_title('v3: PF忠実版(局所×持続事前, 漏れ無し, 全773)\n多角化(窓)は動作点で1点照合を超えない')
ax.legend(); ax.grid(alpha=0.3)

# --- panel B: v2 (full-band identifiability) rank-of-truth + dom ---
ax = axes[1]
chans = ['point', 'smooth', 'ncc', 'comb']
clab = ['1点(現状)', '平滑', 'NCC窓\n(level不変)', '結合\n(多角化)']
ranks = [v2[c]['rankTruth'] for c in chans]
cols = ['#000000', '#7e909a', '#d1495b', '#30638e']
bars = ax.bar(np.arange(len(chans)), ranks, color=cols, alpha=0.85)
ax.axhline(0.5, color='red', ls='--', alpha=0.7, label='ランダム(0.5)')
for b, r in zip(bars, ranks):
    ax.text(b.get_x()+b.get_width()/2, r+0.008, f'{r:.3f}', ha='center', fontsize=10, fontweight='bold')
ax.set_xticks(np.arange(len(chans))); ax.set_xticklabels(clab)
ax.set_ylabel('rank-of-truth (真値の順位, →1.0が理想)')
ax.set_ylim(0.45, 0.9)
ax.set_title('v2: 全帯域 同定力(漏れ無し, 全773)\nNCC=ランダム / 結合は1点を希釈(rank低下)')
ax.legend(loc='upper right'); ax.grid(alpha=0.3, axis='y')

fig.suptitle('exp159 — 多角的GR照合の機構screen: 「窓/多チャネル化はマッチングを鋭くしない」', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(f'{HERE}/mechanism_screen.png', dpi=130)
print('saved mechanism_screen.png')
