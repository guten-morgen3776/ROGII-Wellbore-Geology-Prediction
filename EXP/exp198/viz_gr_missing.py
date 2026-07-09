"""
exp198: 具体的な坑井で PF が GR 欠損をどう扱うかを可視化。

PF が実際に観測として使う GR (exp011 predict_min.py:106-107 と厳密に同一):
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v      = gr_interp.values[ev.index]

図1: 773井の欠損率分布 + パターン分類(間引き型 vs 長尺連続欠損型)
図2: 代表4井で raw GR(実測点) vs PF が使う補間 GR を対比。ズーム窓で欠損の埋め方を明示。
"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --- 日本語フォント(japanize_matplotlibはdistutils不在で不可 → Hiragino直指定) ---
plt.rcParams['font.family'] = 'Hiragino Kaku Gothic ProN'
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))


def load(wid):
    hw = pd.read_csv(os.path.join(BASE, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(BASE, f'{wid}__typewell.csv'))
    return hw, tw


def pf_observed_gr(hw, tw):
    """PF が評価ゾーンで観測として使う GR 系列を厳密に再現して返す。
    return: ev_index, md, gr_raw(実測, 欠損はNaN), gr_used(PFが使う補間後値)
    """
    tw_gr_mean = tw.sort_values('TVT')['GR'].fillna(tw['GR'].mean()).mean()
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr_mean)
    ev = hw[hw['TVT_input'].isna()]
    idx = ev.index
    md = hw.loc[idx, 'MD'].values.astype(float)
    gr_raw = hw.loc[idx, 'GR'].values.astype(float)         # 欠損はNaNのまま
    gr_used = gr_interp.values.astype(float)[idx]            # PFが実際に使う値
    return idx, md, gr_raw, gr_used, ev


def missing_spans(md, isnan):
    """欠損の連続区間を [ (md_start, md_end, n_points), ... ] で返す。"""
    spans = []
    i = 0
    n = len(isnan)
    while i < n:
        if isnan[i]:
            j = i
            while j < n and isnan[j]:
                j += 1
            spans.append((md[i], md[min(j, n-1)], j - i))
            i = j
        else:
            i += 1
    return spans


def max_gap_span(md, isnan):
    """最大連続欠損の (md_start, md_end, n_points) を返す。無ければ中央付近の窓。"""
    spans = missing_spans(md, isnan)
    if not spans:
        c = md[len(md)//2]
        return c-100, c+100, 0
    return max(spans, key=lambda x: x[2])


# ===================== 図1: 全井サマリ =====================
stats = pd.read_csv(os.path.join(HERE, 'gr_missing_stats.csv'))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.hist(stats['frac']*100, bins=40, color='#4C72B0', edgecolor='white')
ax.axvline(stats['frac'].mean()*100, color='crimson', ls='--', lw=1.5,
           label=f'平均 {stats["frac"].mean()*100:.1f}%')
ax.set_xlabel('評価ゾーンの GR 欠損率 [%]')
ax.set_ylabel('井の数')
ax.set_title(f'① 773井すべてに欠損あり\n(欠損ゼロ 0井 / 全体欠損率 31.7%)', fontsize=11)
ax.legend()

ax = axes[1]
ax.hist(stats['max_run'], bins=50, color='#55A868', edgecolor='white')
ax.axvline(20, color='crimson', ls='--', lw=1.2, label='20点')
ax.set_xlabel('評価ゾーン内 最大連続欠損長 [点 ≒ ft]')
ax.set_ylabel('井の数')
ax.set_title(f'② 大半は短い間引き欠損\n(最大連続>20点は {int((stats["max_run"]>20).sum())}井のみ)',
             fontsize=11)
ax.legend()

ax = axes[2]
# 末尾欠損 vs 先頭欠損
ax.bar(['末尾欠損\n(trail)', '先頭欠損\n(lead)'],
       [int((stats['trail'] > 0).sum()), int((stats['lead'] > 0).sum())],
       color=['#C44E52', '#8172B3'])
ax.set_ylabel('欠損を含む井の数')
ax.set_title('③ 末尾欠損はゼロ井\n→ 「平坦末尾埋め」は評価ゾーンで発生しない', fontsize=11)
for i, v in enumerate([int((stats['trail'] > 0).sum()), int((stats['lead'] > 0).sum())]):
    ax.text(i, v + 3, str(v), ha='center', fontsize=11, fontweight='bold')
ax.set_ylim(0, max(20, int((stats['lead'] > 0).sum())*1.2))

fig.suptitle('図1: 訓練773井 — 評価ゾーンの GR 欠損の全体像', fontsize=13, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(HERE, 'fig1_overview.png'), dpi=130)
plt.close(fig)
print('saved fig1_overview.png')


# ===================== 図2: 代表4井 =====================
# 低欠損(対比) / 高欠損・間引き型 / 長尺連続欠損型 / 中程度+大ギャップ
low_wid = stats.sort_values('frac').iloc[0]['wid']       # 最少欠損
examples = [
    (low_wid,     '対比: 最少欠損井',        'low'),
    ('86454a6f',  '間引き型: 欠損81% だが最大連続27点', 'decimated'),
    ('e149204f',  '長尺連続欠損型: 単一ギャップ263点(≒263ft)', 'longgap'),
    ('155887bb',  '中程度: 欠損27% + 大ギャップ157点', 'moderate'),
]

fig, axes = plt.subplots(len(examples), 2, figsize=(16, 4.0*len(examples)),
                         gridspec_kw={'width_ratios': [1.35, 1]})

for r, (wid, title, kind) in enumerate(examples):
    hw, tw = load(wid)
    idx, md, gr_raw, gr_used, ev = pf_observed_gr(hw, tw)
    isnan = np.isnan(gr_raw)
    frac = isnan.mean()
    spans = missing_spans(md, isnan)
    g0, g1, gap_n = max_gap_span(md, isnan)
    cen = 0.5*(g0+g1)
    # ズーム窓はギャップ全体＋両端アンカーが入る幅(最低 ±130ft)
    half = max(130.0, 0.5*(g1-g0) + 55.0)

    # ---- 左: 評価ゾーン全体 ----
    axL = axes[r, 0]
    # PFが使う補間線(全点連続)
    axL.plot(md, gr_used, color='#DD8452', lw=1.0, zorder=2,
             label='PFが使う補間GR')
    # 実測点(欠損でないところ)
    axL.plot(md[~isnan], gr_raw[~isnan], '.', color='#1f4e8c', ms=2.0, zorder=3,
             label='実測GR')
    # 欠損区間を薄く塗る
    for (s0, s1, n) in spans:
        axL.axvspan(s0, s1, color='crimson', alpha=0.06, zorder=0)
    # ズーム窓の位置を左図にも示す
    axL.axvspan(cen-half, cen+half, color='green', alpha=0.10, zorder=1)
    axL.set_title(f'{title}\n[{wid}]  評価ゾーン全体  欠損率={frac*100:.0f}%  最大連続={max((n for _,_,n in spans), default=0)}点',
                  fontsize=10.5)
    axL.set_xlabel('MD [ft]')
    axL.set_ylabel('GR [API]')
    if r == 0:
        axL.legend(fontsize=8, loc='upper right')

    # ---- 右: 最大ギャップ周辺のズーム ----
    axR = axes[r, 1]
    lo, hi = cen-half, cen+half
    m = (md >= lo) & (md <= hi)
    axR.plot(md[m], gr_used[m], color='#DD8452', lw=1.8, zorder=2,
             label='PFが使う補間GR(直線ランプ)')
    axR.plot(md[m & ~isnan], gr_raw[m & ~isnan], 'o', color='#1f4e8c', ms=4.5,
             zorder=3, label='実測GR点')
    for (s0, s1, n) in spans:
        if s1 >= lo and s0 <= hi:
            axR.axvspan(max(s0, lo), min(s1, hi), color='crimson', alpha=0.10, zorder=0)
    axR.set_xlim(lo, hi)
    axR.set_title(f'ズーム(±{half:.0f}ft): 最大ギャップ {gap_n}点(≒{g1-g0:.0f}ft) 周辺\n'
                  f'赤帯=GR欠損 → PFは両端実測点を結ぶ直線で埋めて尤度更新',
                  fontsize=10)
    axR.set_xlabel('MD [ft]')
    axR.set_ylabel('GR [API]')
    axR.legend(fontsize=8, loc='upper right')

fig.suptitle('図2: 具体的な坑井での GR 欠損の埋め方 — 実測点(青) と PFが観測に使う補間値(橙)',
             fontsize=13, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.975])
fig.savefig(os.path.join(HERE, 'fig2_wells.png'), dpi=130)
plt.close(fig)
print('saved fig2_wells.png')

# 参考: 選んだ井の統計を出力
print('\n選定井:')
for wid, title, kind in examples:
    row = stats[stats.wid == wid].iloc[0]
    print(f'  {wid}  {title:40s}  frac={row.frac:.2f} max_run={int(row.max_run)} n_ev={int(row.n_ev)}')
