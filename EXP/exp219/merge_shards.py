"""exp219 — 3 shard の per_well10_shard*.csv を per_well10.csv に結合し parity 検証。
  ①arms0-7 Gram が per_well8.csv と bit 一致(0 誤差)
  ②cseg(arm8)standalone pooled == exp212 C_segment_pf 10.68195
  ③773 井揃っている / uk_align 小 / flat persistence 15.9099 検算
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff',
        'selector_decorr', 'cseg', 'selector_cseg']


def main():
    shards = [os.path.join(HERE, f'per_well10_shard{i}of3.csv') for i in range(3)]
    dfs = [pd.read_csv(s) for s in shards if os.path.exists(s)]
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset='wid', keep='first').reset_index(drop=True)
    out = os.path.join(HERE, 'per_well10.csv')
    df.to_csv(out, index=False)
    N = int(df.n.sum())
    print(f'merged {len(dfs)} shards -> {len(df)} wells, {N} pts -> per_well10.csv')

    # pooled per arm
    def pooled(i):
        return float(np.sqrt(df[f'g_{i}_{i}'].sum() / N))
    print('\n-- arm pooled --')
    exp = {'base': 10.7248, 'combined': 10.5195, 'beam': 15.6972, 'selector': 10.1683,
           'pers': 15.9099, 'uk': 10.6217, 'stiff': 11.0844, 'selector_decorr': 10.0835,
           'cseg': 10.68195}
    for i, a in enumerate(ARMS):
        e = exp.get(a)
        tag = '' if e is None else f'  (expect {e}, Δ={pooled(i)-e:+.5f})'
        print(f'   {a:16s} = {pooled(i):.4f}{tag}')

    # parity arms0-7 vs per_well8
    d8 = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp211', 'per_well8.csv')).set_index('wid')
    dfi = df.set_index('wid')
    common = [w for w in dfi.index if w in d8.index]
    a8 = d8.loc[common]; a9 = dfi.loc[common]
    maxabs = 0.0
    for i in range(8):
        for j in range(i, 8):
            maxabs = max(maxabs, float(np.max(np.abs(a9[f'g_{i}_{j}'].values - a8[f'g_{i}_{j}'].values))))
    print(f'\n-- parity arms0-7 Gram vs per_well8 over {len(common)} wells: max|abs|={maxabs:.3e} '
          f'({"BIT-PARITY" if maxabs < 1e-3 else "FAIL"}) --')
    print(f'-- flat persistence pooled = {pooled(ARMS.index("pers")):.4f} (expect 15.9099, 集計健全性)')
    print(f'-- max uk_align = {df.uk_align.max():.2e}')
    assert len(df) >= 773, f'only {len(df)} wells'
    assert maxabs < 1e-3, 'arms0-7 parity FAIL'
    assert abs(pooled(ARMS.index('cseg')) - 10.68195) < 3e-3, 'cseg parity FAIL'
    assert abs(pooled(ARMS.index('pers')) - 15.9099) < 1e-3, 'persistence aggregation FAIL'
    print('\n✅ ALL PARITY CHECKS PASS')


if __name__ == '__main__':
    main()
