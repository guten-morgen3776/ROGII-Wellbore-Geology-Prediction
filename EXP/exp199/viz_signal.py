"""
exp199 実験3: 入力レベルでの機序。
PF が TVT を局在(localize)させる信号は「GR の局所的な揺らぎ(wiggle)」であり、
それを typewell GR プロファイルの勾配と照合して微小な TVT ずれを検出する。
長尺ギャップでは補間が GR を直線ランプに置換 → 揺らぎ(高周波成分)がゼロ
→ 局在信号がゼロ、を可視化する。

各点の「局在信号強度」の代理 = 補間観測 gr_v の局所ラフネス
(= gr_v − rolling_median を rolling std したもの, window≈25pt)。
ギャップ内で ≈0 に落ちることを示す。
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'exp011'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import predict_min as ref

plt.rcParams['font.family'] = 'Hiragino Kaku Gothic ProN'
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))

WELLS = [('e149204f', '単一ギャップ263ft'), ('155887bb', '大ギャップ157ft')]
GAP_MIN = 30
WIN = 25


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


fig, axes = plt.subplots(len(WELLS)*2, 1, figsize=(15, 3.3*len(WELLS)*2))

for w, (wid, tag) in enumerate(WELLS):
    hw, tw = ref.load_well(wid, 'input/train')
    tw_gr_mean = tw.sort_values('TVT')['GR'].fillna(tw['GR'].mean()).mean()
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr_mean)
    ev = hw[hw['TVT_input'].isna()]
    idx = ev.index
    md = hw.loc[idx, 'MD'].values
    gr_raw = hw.loc[idx, 'GR'].values.astype(float)
    gr_used = gr_interp.values.astype(float)[idx]
    isnan = np.isnan(gr_raw)
    spans = gap_spans(isnan, GAP_MIN)

    s = pd.Series(gr_used)
    rough = (s - s.rolling(WIN, center=True, min_periods=5).median()) \
        .rolling(WIN, center=True, min_periods=5).std().values

    # --- 上: 観測 GR ---
    axA = axes[2*w]
    axA.plot(md, gr_used, color='#DD8452', lw=0.7, label='PFが使う補間GR')
    axA.plot(md[~isnan], gr_raw[~isnan], '.', color='#1f4e8c', ms=1.6, label='実測GR')
    for (a, b) in spans:
        axA.axvspan(md[a], md[min(b, len(md)-1)], color='crimson', alpha=0.12, zorder=0)
    axA.set_title(f'[{wid}] {tag} — 上: 観測GR(赤帯=長尺ギャップ→補間で直線ランプ)', fontsize=10.5)
    axA.set_ylabel('GR [API]')
    axA.legend(fontsize=8, loc='upper right')

    # --- 下: 局在信号強度(局所ラフネス) ---
    axB = axes[2*w+1]
    axB.plot(md, rough, color='#4C72B0', lw=0.8)
    axB.fill_between(md, 0, rough, color='#4C72B0', alpha=0.25)
    for (a, b) in spans:
        axB.axvspan(md[a], md[min(b, len(md)-1)], color='crimson', alpha=0.12, zorder=0)
        # ギャップ内平均ラフネス
        seg = rough[a:min(b, len(md))]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            axB.annotate(f'ギャップ内\n平均{np.nanmean(seg):.1f}', (0.5*(md[a]+md[min(b,len(md)-1)]), 0),
                         ha='center', va='bottom', fontsize=8, color='crimson')
    med_all = np.nanmedian(rough)
    axB.axhline(med_all, color='gray', ls=':', lw=1, label=f'全体中央値 {med_all:.1f}')
    axB.set_title(f'下: 局在信号強度の代理(局所GRラフネス, win={WIN}pt) — ギャップ内で≈0に崩落', fontsize=10.5)
    axB.set_ylabel('局所ラフネス [API]')
    axB.set_xlabel('MD [ft]')
    axB.legend(fontsize=8, loc='upper right')

    # 集計出力
    gapmask = np.zeros(len(md), bool)
    for (a, b) in spans:
        gapmask[a:min(b, len(md))] = True
    rin = np.nanmean(rough[gapmask]) if gapmask.any() else float('nan')
    rout = np.nanmean(rough[~gapmask])
    print(f'{wid}: 局所ラフネス ギャップ内={rin:.2f} vs ギャップ外={rout:.2f} (比 {rin/rout:.2f})')

fig.suptitle('図4: 局在信号の正体はGRの揺らぎ — 長尺ギャップでは補間ランプが揺らぎを消し信号≈0',
             fontsize=13, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(os.path.join(HERE, 'fig4_signal.png'), dpi=130)
print('saved fig4_signal.png')
