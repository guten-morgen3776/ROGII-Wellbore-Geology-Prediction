"""
exp012 step0 — PF が persistence に負ける頻度・規模、および「完全ゲート」のオラクル上限。

入力: exp009 の per-well 結果 (160井, leak-free, 128-seed)。
出力: 負け井の分布 / pooled への寄与 / oracle gate(完全に勝者を選べた場合)の pooled RMSE。
これは信頼度ゲートに「伸びしろがあるか」を測るための上限値。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, '..', 'exp009', 'pf_only_cv_results.csv')

df = pd.read_csv(CSV)
df = df[~df['rmse_pf'].isna()].copy()
n_wells = len(df)
tot_n = df['n'].sum()

def pooled(sse_col):
    return float(np.sqrt(df[sse_col].sum() / tot_n))

pf_pooled   = pooled('sse_pf')
pers_pooled = pooled('sse_pers')

# per-well: PF worse than persistence?
df['pf_worse']   = df['rmse_pf'] > df['rmse_pers']
df['delta_rmse'] = df['rmse_pf'] - df['rmse_pers']        # >0 = PF worse
df['gain_rmse']  = df['rmse_pers'] - df['rmse_pf']        # >0 = PF better
# SSE-space (pooled is SSE-weighted): how much each well costs vs persistence
df['sse_excess'] = df['sse_pf'] - df['sse_pers']          # >0 = PF adds error to pool

n_worse = int(df['pf_worse'].sum())
print('='*70)
print(f'wells={n_wells}  eval points pooled={tot_n}')
print(f'pooled RMSE   PF={pf_pooled:.4f}   persistence={pers_pooled:.4f}')
print('='*70)
print(f'\n[1] PF worse than persistence (per-well RMSE): {n_worse}/{n_wells} = {100*n_worse/n_wells:.1f}%')
print(f'    PF better: {n_wells-n_worse}/{n_wells} = {100*(n_wells-n_worse)/n_wells:.1f}%')

# magnitude buckets of being worse (RMSE delta)
print('\n[2] 負けの規模分布 (delta_rmse = rmse_pf - rmse_pers, >0=PF負け):')
for lo, hi in [(0, 1), (1, 3), (3, 5), (5, 10), (10, 1e9)]:
    sel = df[(df['delta_rmse'] > lo) & (df['delta_rmse'] <= hi)]
    print(f'    {lo:>4}<Δrmse<={hi:<6}: {len(sel):3d} wells')
print('\n    勝ちの規模分布 (gain_rmse = rmse_pers - rmse_pf, >0=PF勝ち):')
for lo, hi in [(0, 1), (1, 3), (3, 5), (5, 10), (10, 1e9)]:
    sel = df[(df['gain_rmse'] > lo) & (df['gain_rmse'] <= hi)]
    print(f'    {lo:>4}<gain<={hi:<6}: {len(sel):3d} wells')

# SSE-space: pooled への寄与 (本当に効くのはここ)
print('\n[3] pooled(SSE) への寄与: PF が pool に「余分に」足す誤差 (sse_excess>0=PF負担増)')
worse = df[df['sse_excess'] > 0].sort_values('sse_excess', ascending=False)
tot_excess = worse['sse_excess'].sum()
print(f'    PF が pool に余剰SSEを足す井: {len(worse)}/{n_wells}')
print(f'    余剰SSE合計: {tot_excess:.3e}')
print('    最悪10井 (この10井だけで余剰SSEの割合):')
top10 = worse.head(10)
print(f'      top10 余剰SSE = {top10["sse_excess"].sum():.3e} = 全余剰の {100*top10["sse_excess"].sum()/tot_excess:.1f}%')
for _, r in top10.iterrows():
    print(f'      {r["wid"]}  n={int(r["n"]):5d}  pf={r["rmse_pf"]:7.2f}  pers={r["rmse_pers"]:7.2f}  Δrmse={r["delta_rmse"]:7.2f}  excessSSE={r["sse_excess"]:.3e}')

# ---- oracle gates: 完全に勝者を選べたときの pooled RMSE (ゲートの天井) ----
print('\n' + '='*70)
print('[4] ORACLE GATES — 信頼度ゲートが完璧だったときの pooled RMSE (= 伸びしろの天井)')
print('='*70)
# (a) per-well で min(pf,pers) を選ぶ (粗い: 井単位スイッチ)
sse_switch = np.where(df['sse_pf'].values <= df['sse_pers'].values,
                      df['sse_pf'].values, df['sse_pers'].values)
oracle_switch = float(np.sqrt(sse_switch.sum() / tot_n))
print(f'  (a) oracle 井単位スイッチ min(pf,pers): pooled = {oracle_switch:.4f}'
      f'   (PF単体 {pf_pooled:.4f} から {pf_pooled-oracle_switch:+.4f})')

# (b) "負け井だけ persistence に倒す" = PFが勝ってる井はPFのまま (実運用ゲートの理想)
#     これは (a) と同じ(井単位switch)。明示。
# (c) もし負け井を完全に救う代わりに、勝ち井で誤って倒してしまう率を変えたら?
#     ゲートの誤分類コストを見るため、しきい値掃引(delta基準)を per-well switch で。
print('\n[5] しきい値掃引: |pred=pers if (PF deviates) else PF| ではなく、')
print('    "Δrmse>T の井だけ persistence" の oracle 近似 (T を変えて pooled):')
for T in [-5, -2, -1, 0, 0.5, 1, 2, 3, 5, 100]:
    use_pers = df['delta_rmse'].values > T   # PFがTより悪い井はpersistenceに
    sse_mix = np.where(use_pers, df['sse_pers'].values, df['sse_pf'].values)
    p = float(np.sqrt(sse_mix.sum() / tot_n))
    print(f'    T={T:>6}: persに倒す井={int(use_pers.sum()):3d}  pooled={p:.4f}')

# 参考: 全部 persistence / 全部 PF
print(f'\n  ref: 全部PF={pf_pooled:.4f}  全部pers={pers_pooled:.4f}')
df.to_csv(os.path.join(HERE, 'loss_analysis.csv'), index=False)
print(f'\nsaved -> {os.path.join(HERE, "loss_analysis.csv")}')
