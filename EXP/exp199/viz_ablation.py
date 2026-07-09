"""
exp199 実験2の可視化: フル773アブレーションの帰結。
左: L>=30スキップで影響を受けた34井の per-well RMSE差(sorted) = thin-tail構造
   (少数の発散救済が pooled を支配、大半の井は≈0、一部は悪化)。
右: 最大救済井 a4f989c2 の TVT トラック(baseline発散 vs skip-gap救済 vs 真値)。
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'exp011'))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import predict_min as ref
import pf_gap as gap

plt.rcParams['font.family'] = 'Hiragino Kaku Gothic ProN'
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(HERE, 'ablation773.csv'))
aff = df[df.n_skip30 > 0].copy()
aff['d30'] = aff.rmse_skip30 - aff.rmse_base
aff = aff.sort_values('d30').reset_index(drop=True)

fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={'width_ratios': [1.1, 1]})

# --- 左: per-well Δ ---
colors = ['#2ca02c' if d < 0 else '#d62728' for d in aff.d30]
axL.bar(range(len(aff)), aff.d30, color=colors)
axL.axhline(0, color='black', lw=0.8)
axL.set_xlabel('影響を受けた井 (L≥30 gap, 34井, RMSE差でソート)')
axL.set_ylabel('per-well RMSE差  skip-gap − baseline [ft]')
axL.set_title(f'左: ギャップ尤度OFFの効果は thin-tail\n'
              f'改善{int((aff.d30<0).sum())}井/悪化{int((aff.d30>0).sum())}井, '
              f'|Δ|<0.1ft={int((aff.d30.abs()<0.1).sum())}井(ほぼ無影響), '
              f'pooled Δ=−0.074は実質1井', fontsize=10.5)
# 注釈: 最大救済井
axL.annotate(f'a4f989c2\n34.8→2.5ft\n(発散救済)',
             (0, aff.d30.iloc[0]), (3, aff.d30.iloc[0]+4),
             fontsize=9, color='#2ca02c',
             arrowprops=dict(arrowstyle='->', color='#2ca02c'))
axL.annotate('edf885a3\n11.1→1.9ft', (1, aff.d30.iloc[1]), (5, aff.d30.iloc[1]-3),
             fontsize=8.5, color='#2ca02c', arrowprops=dict(arrowstyle='->', color='#2ca02c'))

# --- 右: a4f989c2 のトラック ---
wid = 'a4f989c2'
hw, tw = ref.load_well(wid, 'input/train')
ev = hw[hw['TVT_input'].isna()]; idx = ev.index
md = hw.loc[idx, 'MD'].values
truth = hw.loc[idx, 'TVT'].values
gr_raw = hw.loc[idx, 'GR'].values.astype(float)
isnan = np.isnan(gr_raw)
base = gap.run_pf_lik_ensemble(hw, tw, n_seeds=64, gap_min=None)[idx]
skip = gap.run_pf_lik_ensemble(hw, tw, n_seeds=64, gap_min=30)[idx]
# gap帯
i = 0; n = len(isnan)
while i < n:
    if isnan[i]:
        j = i
        while j < n and isnan[j]:
            j += 1
        if j - i >= 30:
            axR.axvspan(md[i], md[min(j, n-1)], color='crimson', alpha=0.15, zorder=0,
                        label='長尺ギャップ(≥30点)' if 'g' not in dir() else None)
            g = 1
        i = j
    else:
        i += 1
axR.plot(md, truth, color='black', lw=1.5, label='真値 TVT', zorder=3)
axR.plot(md, base, color='#1f77b4', lw=1.3,
         label=f'baseline(ギャップも尤度更新) RMSE={np.sqrt(np.mean((base-truth)**2)):.1f}=発散', zorder=4)
axR.plot(md, skip, color='#2ca02c', lw=1.3, ls='--',
         label=f'skip-gap(ギャップ尤度OFF) RMSE={np.sqrt(np.mean((skip-truth)**2)):.1f}=救済', zorder=5)
axR.set_xlabel('MD [ft]')
axR.set_ylabel('TVT [ft]')
axR.set_title(f'右: [{wid}] 偽ランプは「負の情報」になり得る(機序=アンサンブルseed選択)\n'
              f'64seed中 発散1seed。baselineはlik加重(scale5)がwinner-take-all→\n'
              f'末端30点の偽ランプ尤度がこの発散seedを勝者にし重み100%。ギャップ尤度OFFで良seedに反転', fontsize=9.5)
axR.legend(fontsize=8.5, loc='best')
axR.annotate('発散seedのlik重み\nbaseline 100% → skip 0%', (0.98, 0.06), xycoords='axes fraction',
             ha='right', va='bottom', fontsize=8.5, color='crimson',
             bbox=dict(boxstyle='round', fc='white', ec='crimson', alpha=0.8))

fig.suptitle('図5: フル773アブレーション — 長尺ギャップの補間ランプ尤度は「平均で無情報・稀に負情報」',
             fontsize=13, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(HERE, 'fig5_ablation.png'), dpi=130)
print(f'saved fig5_ablation.png ; a4f989c2 base={np.sqrt(np.mean((base-truth)**2)):.2f} skip={np.sqrt(np.mean((skip-truth)**2)):.2f}')
