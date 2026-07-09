"""
exp200 解析: investigate773.csv から2調査の結論を出す。
A) GRマスクの悪化: mask30 / mask-all-interp が悪化させる井の数・規模・最悪例。
B) 外れseed支配経路: 「揃った多数(bulk)から外れた単一seedが大重み」を判別し件数化。
   併せて seed中央値集約(robust)が baseline を net で救うか(害の総量)。
"""
import numpy as np
import pandas as pd

df = pd.read_csv('EXP/exp200/investigate773.csv')
N = df['n_ev'].sum()
def pooled(c): return float(np.sqrt(df[c].sum() / N))

print('==================== 集計検算 ====================')
print(f'persistence pooled = {pooled("sse_pers"):.4f}  (exp001=15.9099 一致で公式CV同集計)')
print(f'baseline PF pooled = {pooled("sse_base"):.4f}')

print('\n==================== 調査A: GRマスクの悪化 ====================')
for tag, m, nsk in [('mask L>=30', 'm30', 'n_skip30'), ('mask all-interp', 'mall', 'n_skipall')]:
    d = df[f'rmse_{m}'] - df['rmse_base']
    aff = df[df[nsk] > 0]
    da = aff[f'rmse_{m}'] - aff['rmse_base']
    print(f'\n[{tag}] pooled Δ={pooled(f"sse_{m}")-pooled("sse_base"):+.4f}  影響井={len(aff)}/{len(df)} '
          f'(スキップ点={int(df[nsk].sum()):,}/{int(N):,}={df[nsk].sum()/N*100:.1f}%)')
    print(f'   影響井 per-well RMSE差: mean={da.mean():+.3f} median={da.median():+.3f} '
          f'改善={int((da<-1e-6).sum())} 悪化={int((da>1e-6).sum())} 無変化={int((da.abs()<=1e-6).sum())}')
    print(f'   悪化井 |Δ|>0.5ft={int((da>0.5).sum())}  最大悪化={da.max():+.2f}({aff.loc[da.idxmax(),"wid"] if len(da) else "-"})  '
          f'最大改善={da.min():+.2f}({aff.loc[da.idxmin(),"wid"] if len(da) else "-"})')
    worse = aff[da > 0.5].assign(d=da[da > 0.5]).sort_values('d', ascending=False)
    if len(worse):
        print('   悪化トップ5:', [(r.wid, round(r.d, 2)) for r in worse.head(5).itertuples()])

print('\n==================== 調査B: 外れseed支配経路 ====================')
# bulk が締まっている(=多数seedが揃っている)かつ勝者seedがその外にいる
df['bulk_tight'] = df['median_dist']      # 小さいほど多数seedが一致
df['winner_out'] = df['top_dist'] / (df['median_dist'] + 1e-6)  # 勝者がbulkからどれだけ外れているか
df['harm'] = df['rmse_base'] - df['rmse_median']  # >0: lik加重が中央値集約より悪い(winner-take-allが害)

# seed集中の全体像
print(f'seed有効数 neff: median={df.neff_seed.median():.0f} '
      f'(<5={int((df.neff_seed<5).sum())}井 <10={int((df.neff_seed<10).sum())}井 <20={int((df.neff_seed<20).sum())}井)  '
      f'/ 128seed')
print(f'最大seed重み wmax: median={df.wmax.median():.3f} (>0.1={int((df.wmax>0.1).sum())}井 >0.3={int((df.wmax>0.3).sum())}井 >0.5={int((df.wmax>0.5).sum())}井)')

# 「揃った多数から外れた単一seedが大重み」= bulk締まり(median_dist<3) & winner外れ(winner_out>3) & 大重み(wmax>0.1)
for (bt, wo, wm) in [(3.0, 3.0, 0.1), (5.0, 3.0, 0.15), (3.0, 5.0, 0.2)]:
    mask = (df.bulk_tight < bt) & (df.winner_out > wo) & (df.wmax > wm)
    sub = df[mask]
    hurt = sub[sub.harm > 0.5]
    print(f'\n判定[bulk<{bt} & 勝者外れ>{wo}x & wmax>{wm}]: {int(mask.sum())}井 '
          f'(うち害あり harm>0.5ft = {len(hurt)}井)')
    if len(hurt):
        h = hurt.sort_values('harm', ascending=False)
        print('   害トップ5(wid, base→medAgg):',
              [(r.wid, round(r.rmse_base, 1), round(r.rmse_median, 1)) for r in h.head(5).itertuples()])

# robust集約は net で得か損か
print('\n--- seed中央値集約(robust) vs baseline lik加重 ---')
print(f'pooled: baseline={pooled("sse_base"):.4f}  median集約={pooled("sse_median"):.4f}  '
      f'Δ={pooled("sse_median")-pooled("sse_base"):+.4f}')
h = df['harm']
print(f'per-well: 中央値集約が勝つ井={int((h>0.01).sum())} 負ける井={int((h<-0.01).sum())} '
      f'(harm>0.5={int((h>0.5).sum())} harm<-0.5={int((h<-0.5).sum())})')
print(f'  最大 harm(base>>median, winner-take-all害)={h.max():+.2f}({df.loc[h.idxmax(),"wid"]})')
print(f'  最小 harm(median>>base, 多数発散を lik加重が救済)={h.min():+.2f}({df.loc[h.idxmin(),"wid"]})')

# プロット用に候補 wid を出力
print('\n--- プロット候補 ---')
b1 = (df.bulk_tight < 3) & (df.winner_out > 3) & (df.wmax > 0.1) & (df.harm > 0.5)
print('調査B(害する外れseed支配) top3:', df[b1].sort_values('harm', ascending=False).head(3)['wid'].tolist())
dall = df['rmse_mall'] - df['rmse_base']
print('調査A(mask-all悪化) top3:', df.assign(d=dall).sort_values('d', ascending=False).head(3)['wid'].tolist())
