"""
exp199 実験1: TVT トラック重ね描き。
長尺ギャップ井で ①baseline PF(ギャップ内も補間ランプで尤度更新) と
②skip-gap PF(ギャップ内は尤度を殺し遷移のみで通過) の TVT 予測を真値に重ねる。
ギャップ内で両者が一致 → その区間の(補間)観測は予測を動かしていない = 信号ゼロ。
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'exp011'))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import predict_min as ref
import pf_gap as gap

plt.rcParams['font.family'] = 'Hiragino Kaku Gothic ProN'
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))

N_SEEDS = 64
GAP_MIN = 30

wells = [('e149204f', '単一ギャップ263ft'), ('155887bb', '大ギャップ157ft'),
         ('13f598d9', 'ギャップ167ft'), ('2bff06cf', 'ギャップ155ft')]


def gap_spans(isnan, gap_min):
    spans, i, n = [], 0, len(isnan)
    while i < n:
        if isnan[i]:
            j = i
            while j < n and isnan[j]:
                j += 1
            if j - i >= gap_min:
                spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


fig, axes = plt.subplots(len(wells), 1, figsize=(15, 3.6*len(wells)))

for ax, (wid, tag) in zip(axes, wells):
    hw, tw = ref.load_well(wid, 'input/train')
    ev = hw[hw['TVT_input'].isna()]
    idx = ev.index
    md = hw.loc[idx, 'MD'].values
    truth = hw.loc[idx, 'TVT'].values
    gr_raw = hw.loc[idx, 'GR'].values.astype(float)
    isnan = np.isnan(gr_raw)

    base = gap.run_pf_lik_ensemble(hw, tw, n_seeds=N_SEEDS, gap_min=None)[idx]
    skip = gap.run_pf_lik_ensemble(hw, tw, n_seeds=N_SEEDS, gap_min=GAP_MIN)[idx]

    rmse_b = np.sqrt(np.mean((base - truth)**2))
    rmse_s = np.sqrt(np.mean((skip - truth)**2))

    # 長尺ギャップ帯
    spans = gap_spans(isnan, GAP_MIN)
    for (s, e) in spans:
        ax.axvspan(md[s], md[min(e, len(md)-1)], color='crimson', alpha=0.10, zorder=0)

    ax.plot(md, truth, color='black', lw=1.4, label='真値 TVT', zorder=3)
    ax.plot(md, base, color='#1f77b4', lw=1.3, label=f'baseline PF(ギャップも尤度更新) RMSE={rmse_b:.2f}', zorder=4)
    ax.plot(md, skip, color='#d62728', lw=1.3, ls='--',
            label=f'skip-gap PF(ギャップ尤度OFF・遷移のみ) RMSE={rmse_s:.2f}', zorder=5)

    # ギャップ内での両者の最大差
    maxdiff = 0.0
    for (s, e) in spans:
        e2 = min(e, len(md))
        if e2 > s:
            maxdiff = max(maxdiff, float(np.max(np.abs(base[s:e2] - skip[s:e2]))))

    ax.set_title(f'[{wid}] {tag}  ({N_SEEDS}-seed ens)  '
                 f'赤帯=長尺ギャップ(≥{GAP_MIN}点)  '
                 f'ギャップ内 baseline↔skip 最大差={maxdiff:.2f}ft  pooled RMSE差={rmse_s-rmse_b:+.3f}',
                 fontsize=10.5)
    ax.set_xlabel('MD [ft]')
    ax.set_ylabel('TVT [ft]')
    ax.legend(fontsize=8.5, loc='best')
    print(f'{wid}: baseRMSE={rmse_b:.3f} skipRMSE={rmse_s:.3f} '
          f'Δ={rmse_s-rmse_b:+.3f} gap内最大差={maxdiff:.2f}ft')

fig.suptitle('図3: 長尺GRギャップ区間で「補間ランプへの尤度更新」は予測を動かすか — '
             'baseline(青) vs ギャップ尤度OFF(赤破線)',
             fontsize=13, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(os.path.join(HERE, 'fig3_tracks.png'), dpi=130)
print('saved fig3_tracks.png')
