"""
exp198: PF が GR 欠損をどう扱うかの可視化 — まず全訓練井をスキャンし、
評価ゾーンの GR 欠損パターン（内部ギャップ / 末尾欠損 / 高欠損率）を集計して
可視化に適した代表井を選ぶ。

PF が実際に使う観測 GR の作り方(exp011 predict_min.py:106-107 と同一):
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v      = gr_interp.values[ev.index]     # 評価ゾーンだけ取り出す
"""
import os, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))

wids = sorted({os.path.basename(p).split('__')[0]
               for p in glob.glob(os.path.join(BASE, '*__horizontal_well.csv'))})
print(f'train wells: {len(wids)}')

rows = []
for wid in wids:
    hw = pd.read_csv(os.path.join(BASE, f'{wid}__horizontal_well.csv'))
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        continue
    ev_gr = hw.loc[ev.index, 'GR']
    n_ev = len(ev)
    n_nan = int(ev_gr.isna().sum())
    frac = n_nan / n_ev
    # 内部ギャップ数（欠損の連続ラン数）と最大連続欠損長（評価ゾーン内）
    isnan = ev_gr.isna().values
    runs = []
    c = 0
    for v in isnan:
        if v:
            c += 1
        elif c > 0:
            runs.append(c); c = 0
    if c > 0:
        runs.append(c)
    max_run = max(runs) if runs else 0
    n_runs = len(runs)
    # 末尾欠損長（評価ゾーンの最後から連続する欠損）
    trail = 0
    for v in isnan[::-1]:
        if v:
            trail += 1
        else:
            break
    # 先頭欠損長
    lead = 0
    for v in isnan:
        if v:
            lead += 1
        else:
            break
    md = hw.loc[ev.index, 'MD'].values
    ev_len_ft = float(md[-1] - md[0]) if n_ev > 1 else 0.0
    rows.append(dict(wid=wid, n_ev=n_ev, n_nan=n_nan, frac=frac,
                     max_run=max_run, n_runs=n_runs, trail=trail, lead=lead,
                     ev_len_ft=ev_len_ft))

df = pd.DataFrame(rows).sort_values('frac', ascending=False)
df.to_csv(os.path.join(HERE, 'gr_missing_stats.csv'), index=False)

print('\n=== 評価ゾーン GR 欠損 概況 ===')
print(f'全評価点: {df.n_ev.sum():,}  欠損点: {df.n_nan.sum():,}  '
      f'全体欠損率: {df.n_nan.sum()/df.n_ev.sum():.3f}')
print(f'欠損ゼロの井: {(df.n_nan==0).sum()} / {len(df)}')
print(f'欠損率>10%の井: {(df.frac>0.10).sum()}')
print(f'欠損率>30%の井: {(df.frac>0.30).sum()}')
print(f'末尾欠損>0 の井: {(df.trail>0).sum()}   末尾欠損>20点: {(df.trail>20).sum()}')
print(f'内部最大連続欠損>20点の井: {(df.max_run>20).sum()}')

print('\n=== 欠損率トップ12 ===')
print(df.head(12)[['wid','n_ev','n_nan','frac','max_run','n_runs','trail','lead']]
      .to_string(index=False))

print('\n=== 末尾欠損トップ8 ===')
print(df.sort_values('trail', ascending=False).head(8)
      [['wid','n_ev','n_nan','frac','max_run','trail']].to_string(index=False))

print('\n=== 内部最大連続欠損トップ8（末尾欠損は小さいもの） ===')
internal = df[df.trail < df.max_run].sort_values('max_run', ascending=False)
print(internal.head(8)[['wid','n_ev','n_nan','frac','max_run','n_runs','trail']]
      .to_string(index=False))
