"""exp200 可視化: 調査A(マスク悪化) と 調査B(外れseed支配) の図。"""
import os, sys
sys.path.insert(0, 'EXP/exp160')
sys.path.insert(0, 'EXP/exp200')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pf_common import prep_well, load_well, train_dir
import pf_numba_gap as g

plt.rcParams['font.family'] = 'Hiragino Sans'
plt.rcParams['axes.unicode_minus'] = False
HERE = 'EXP/exp200'
TDIR = train_dir()
df = pd.read_csv(f'{HERE}/investigate773.csv')


def raw_ev(wid):
    hw, _ = load_well(wid, TDIR); ev = hw[hw['TVT_input'].isna()]
    return hw.loc[ev.index, 'GR'].values.astype(float)


def md_ev(wid):
    hw, _ = load_well(wid, TDIR); ev = hw[hw['TVT_input'].isna()]
    return hw.loc[ev.index, 'MD'].values


# ==================== 図A: GRマスクの悪化 ====================
figA, (axA1, axA2) = plt.subplots(1, 2, figsize=(16, 5.2))

d30 = df['rmse_m30'] - df['rmse_base']
dall = df['rmse_mall'] - df['rmse_base']
aff30 = df[df.n_skip30 > 0]
da30 = aff30['rmse_m30'] - aff30['rmse_base']

axA1.hist(np.clip(dall, -5, 15), bins=60, color='#C44E52', alpha=0.8, label=f'全補間点マスク (773井, pooled Δ=+1.63)')
axA1.axvline(0, color='black', lw=1)
axA1.set_yscale('log')
axA1.set_xlabel('per-well RMSE差  mask − baseline [ft]  (>0=悪化)')
axA1.set_ylabel('井の数 (log)')
axA1.set_title(f'A-1: 全補間点をマスクすると大量悪化\n'
               f'悪化{int((dall>0).sum())}井/改善{int((dall<0).sum())}井, |Δ|>0.5ft悪化={int((dall>0.5).sum())}井, 最悪+{dall.max():.0f}ft\n'
               f'→ 補間GRは大半の井で有益(短ギャップの内挿は実測点を繋ぐ=情報)', fontsize=10.5)
axA1.legend(fontsize=9)

# 長尺>=30マスク: 影響34井のΔ
order = np.argsort(da30.values)
axA2.bar(range(len(da30)), da30.values[order],
         color=['#2ca02c' if v < 0 else '#d62728' for v in da30.values[order]])
axA2.axhline(0, color='black', lw=0.8)
axA2.set_xlabel('長尺>=30ギャップを持つ井 (34井, Δでソート)')
axA2.set_ylabel('per-well RMSE差  mask30 − baseline [ft]')
axA2.set_title(f'A-2: 長尺>=30マスクは wash だが悪化井あり\n'
               f'pooled Δ=+0.002, 改善{int((da30<0).sum())}/悪化{int((da30>0).sum())}井\n'
               f'最悪+{da30.max():.2f}(2bff06cf) / 最良{da30.min():.2f}(edf885a3) = thin-tail', fontsize=10.5)

figA.suptitle('図A: GRマスクによる悪化 — 「長尺だけ」はwash・悪化井あり / 「全補間」は明確に有害',
              fontsize=13, fontweight='bold')
figA.tight_layout(rect=[0, 0, 1, 0.94])
figA.savefig(f'{HERE}/figA_mask_worsening.png', dpi=130)
plt.close(figA)
print('saved figA_mask_worsening.png')

# 悪化最大井 df73b8f3 のトラック(別図の小パネルとして図Bへ回さず単独補助)
wid = 'df73b8f3'
S = prep_well(wid); true = S['true']; md = S['md_v']
b = g.run_full(S, None, n_seeds=128, grid=True)['blend']
skall = g.build_skip(raw_ev(wid), 1)
mall = g.run_full(S, skall, n_seeds=128, grid=True)['blend']
figA2, ax = plt.subplots(1, 1, figsize=(14, 4.2))
isnan = np.isnan(raw_ev(wid))
# 補間点(=マスクされた点)を薄く
ax.plot(md, true, 'k', lw=1.4, label='真値 TVT')
ax.plot(md, b, '#1f77b4', lw=1.2, label=f'baseline(補間GR使用) RMSE={np.sqrt(np.mean((b-true)**2)):.1f}')
ax.plot(md, mall, '#d62728', lw=1.2, ls='--', label=f'全補間マスク(実測GRのみ) RMSE={np.sqrt(np.mean((mall-true)**2)):.1f}=発散')
ax.set_title(f'図A補: [{wid}] 補間GRを捨てると発散 — 欠損31.7%の井で補間は情報を運んでいる', fontsize=11)
ax.set_xlabel('MD [ft]'); ax.set_ylabel('TVT [ft]'); ax.legend(fontsize=9)
figA2.tight_layout()
figA2.savefig(f'{HERE}/figA2_worst_well.png', dpi=130)
plt.close(figA2)
print('saved figA2_worst_well.png')

# ==================== 図B: 外れseed支配 ====================
figB, (axB1, axB2) = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={'width_ratios': [1.15, 1]})

# B-1: 害する外れseed支配井のseedトラック
wid = '19871e7f'
S = prep_well(wid); true = S['true']; md = S['md_v']
r = g.run_full(S, None, n_seeds=128, grid=True)
preds, w, blend = r['preds'], r['weights'], r['blend']
top = int(np.argmax(w))
med = np.median(preds, axis=0)
for s in range(preds.shape[0]):
    axB1.plot(md, preds[s], color='0.75', lw=0.3, alpha=0.5, zorder=1)
axB1.plot(md, preds[top], color='#d62728', lw=1.6, zorder=5,
          label=f'最大重みseed #{top} (重み{w[top]:.2f}=外れseed)')
axB1.plot(md, med, color='#2ca02c', lw=1.4, zorder=4, label=f'seed中央値(bulk) RMSE={np.sqrt(np.mean((med-true)**2)):.1f}')
axB1.plot(md, blend, color='#1f77b4', lw=1.4, zorder=6, label=f'lik加重blend RMSE={np.sqrt(np.mean((blend-true)**2)):.1f}')
axB1.plot(md, true, color='black', lw=1.6, zorder=7, label='真値 TVT')
axB1.set_title(f'B-1: [{wid}] 単一の外れseedが重み最大→blendが引きずられ発散\n'
               f'128seed中 大多数(灰)はbulkに集結し真値近傍だが、lik加重が外れseed(赤)を選好', fontsize=10)
axB1.set_xlabel('MD [ft]'); axB1.set_ylabel('TVT [ft]'); axB1.legend(fontsize=8.5, loc='best')

# B-2: 773散布図 harm vs winner_out
df['winner_out'] = df['top_dist'] / (df['median_dist'] + 1e-6)
df['harm'] = df['rmse_base'] - df['rmse_median']
sc = axB2.scatter(np.clip(df.winner_out, 0, 30), df.harm, s=8 + df.wmax * 120,
                  c=df.wmax, cmap='viridis', alpha=0.7, edgecolors='none')
axB2.axhline(0, color='black', lw=0.8)
axB2.axhline(0.5, color='crimson', ls=':', lw=1)
axB2.axvline(3, color='gray', ls=':', lw=1)
cb = plt.colorbar(sc, ax=axB2); cb.set_label('最大seed重み wmax')
axB2.set_xlabel('勝者seedのbulkからの外れ度  top_dist/median_dist')
axB2.set_ylabel('harm = RMSE(lik加重) − RMSE(seed中央値)  [ft]')
n_pat = int(((df.median_dist < 3) & (df.winner_out > 3) & (df.wmax > 0.1)).sum())
n_hurt = int(((df.median_dist < 3) & (df.winner_out > 3) & (df.wmax > 0.1) & (df.harm > 0.5)).sum())
axB2.set_title(f'B-2: 773井全体 — 外れseed支配は少数だが実在\n'
               f'「bulk締り&勝者外れ>3x&wmax>0.1」={n_pat}井, うち害あり={n_hurt}井(右上)\n'
               f'但し中央値集約は net で悪化(+1.26): 多数発散を救うwinner-take-allも多い(harm<0)', fontsize=10)

figB.suptitle('図B: 「揃った多数から外れた単一seedが大重み」経路 — 実在(害13〜42井)だが全体は両刃',
              fontsize=13, fontweight='bold')
figB.tight_layout(rect=[0, 0, 1, 0.94])
figB.savefig(f'{HERE}/figB_outlier_seed.png', dpi=130)
plt.close(figB)
print('saved figB_outlier_seed.png')
