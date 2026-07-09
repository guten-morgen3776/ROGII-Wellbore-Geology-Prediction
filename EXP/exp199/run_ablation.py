"""
exp199 実験2: フル773井アブレーション(honest, 並列)。
baseline(ギャップも尤度更新) vs skip-gap L≥30 / L≥100(ギャップ尤度OFF・遷移のみ)。
同一 seed 集合(0..n_seeds-1)でペア比較。pooled RMSE と per-well RMSE を出力。

集計検算: persistence pooled が exp001=15.9099 と一致するかを確認。
"""
import os, sys, glob, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'exp011'))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from multiprocessing import Pool
import predict_min as ref
import pf_gap as gap

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
N_SEEDS = 32
CONDS = [None, 30, 100]      # gap_min
N_WORKERS = 6

wids = sorted({os.path.basename(p).split('__')[0]
               for p in glob.glob(os.path.join(BASE, '*__horizontal_well.csv'))})


def one_well(wid):
    hw, tw = ref.load_well(wid, BASE)
    ev = hw[hw['TVT_input'].isna()]
    idx = ev.index
    truth = hw.loc[idx, 'TVT'].values.astype(float)
    gr_raw = hw.loc[idx, 'GR'].values.astype(float)
    isnan = np.isnan(gr_raw)
    # persistence(最後の既知TVT横引き)
    last_known = float(hw['TVT_input'].dropna().iloc[-1])
    pers = np.full(len(truth), last_known)
    # 各ギャップ閾値でスキップ点数
    def n_skip(L):
        m = gap._gap_skip_mask(gr_raw, L)
        return int(m.sum())
    out = dict(wid=wid, n_ev=len(truth),
               sse_pers=float(np.sum((pers - truth)**2)),
               n_skip30=n_skip(30), n_skip100=n_skip(100))
    for c in CONDS:
        pred = gap.run_pf_lik_ensemble(hw, tw, n_seeds=N_SEEDS, gap_min=c)[idx]
        key = 'base' if c is None else f'skip{c}'
        out[f'sse_{key}'] = float(np.sum((pred - truth)**2))
        out[f'rmse_{key}'] = float(np.sqrt(np.mean((pred - truth)**2)))
    return out


def main():
    t0 = time.time()
    with Pool(N_WORKERS) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one_well, wids)):
            rows.append(r)
            if (i+1) % 50 == 0:
                print(f'  {i+1}/{len(wids)}  ({time.time()-t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows).sort_values('wid').reset_index(drop=True)
    df.to_csv(os.path.join(HERE, 'ablation773.csv'), index=False)

    n_ev_tot = df['n_ev'].sum()
    def pooled(col):
        return float(np.sqrt(df[col].sum() / n_ev_tot))
    print('\n================ フル773 pooled RMSE ================')
    print(f'persistence      : {pooled("sse_pers"):.4f}   (exp001=15.9099 と一致すれば集計正当)')
    print(f'baseline PF      : {pooled("sse_base"):.4f}   ({N_SEEDS}-seed ens)')
    print(f'skip-gap L>=30   : {pooled("sse_skip30"):.4f}   Δ={pooled("sse_skip30")-pooled("sse_base"):+.4f}')
    print(f'skip-gap L>=100  : {pooled("sse_skip100"):.4f}   Δ={pooled("sse_skip100")-pooled("sse_base"):+.4f}')

    # 影響を受けた井(スキップ点>0)だけの内訳
    aff30 = df[df['n_skip30'] > 0]
    print(f'\nL>=30 でスキップ点>0 の井: {len(aff30)}/773  (総スキップ点 {int(df["n_skip30"].sum()):,} / 全評価点 {int(n_ev_tot):,} = {df["n_skip30"].sum()/n_ev_tot*100:.1f}%)')
    d = aff30['rmse_skip30'] - aff30['rmse_base']
    print(f'  影響井の per-well RMSE差(skip30-base): mean={d.mean():+.3f} median={d.median():+.3f} '
          f'std={d.std():.3f}  改善={int((d<0).sum())}井 悪化={int((d>0).sum())}井')
    print(f'  |差|>0.5ft の井: {int((d.abs()>0.5).sum())}  最大改善={d.min():+.2f} 最大悪化={d.max():+.2f}')
    print(f'\n所要 {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
