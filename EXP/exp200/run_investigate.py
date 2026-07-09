"""
exp200 本調査(フル773, exp160 numba_grid 128seed)。ユーザ依頼2点:
  A) GRマスクによって悪化する井/区間がないか
     → baseline vs mask30(長尺≥30点欠損を尤度スキップ) vs maskall(全補間点=元々欠損を尤度スキップ)
        の per-well RMSE 差。悪化井を特定。
  B) 「単一seedが他と揃ってないのにそのseedの重みが大きい」経路がどの程度あるか
     → baseline 128seed の per-seed 予測/重みから、seed集中(neff)・外れseed支配を測る。
        併せて seed中央値集約(robust)の RMSE を比較(winner-take-allが害してるか)。

集計検算: persistence pooled == exp001 15.9099。
出力: investigate773.csv (per-well scalars)。
"""
import os, sys, time
sys.path.insert(0, 'EXP/exp160')
sys.path.insert(0, 'EXP/exp200')
import numpy as np
import pandas as pd
from pf_common import prep_well, list_train_wells, load_well, train_dir
import pf_numba_gap as g

N_SEEDS = 128
TDIR = train_dir()


def raw_ev(wid):
    hw, _ = load_well(wid, TDIR)
    ev = hw[hw['TVT_input'].isna()]
    return hw.loc[ev.index, 'GR'].values.astype(float)


def one_well(wid):
    S = prep_well(wid)
    if S is None:
        return None
    true = S['true']
    n = len(true)
    last_known = S['last_tvt']
    pers = np.full(n, last_known)

    rb = g.run_full(S, skip=None, n_seeds=N_SEEDS, grid=True)
    preds, w, liks, blend = rb['preds'], rb['weights'], rb['liks'], rb['blend']

    # --- 調査B: seed集中と外れseed支配 ---
    neff = float(1.0 / np.sum(w**2))
    top = int(np.argmax(w))
    wmax = float(w[top])
    med = np.median(preds, axis=0)                       # seed 中央値集約(robust)
    dist = np.sqrt(np.mean((preds - med[None, :])**2, axis=1))  # 各seed→consensus距離
    median_dist = float(np.median(dist))
    top_dist = float(dist[top])
    max_dist = float(dist.max())
    winner_is_maxdist = bool(top == int(np.argmax(dist)))
    umean_dist = float(dist.mean())
    wmean_dist = float(np.sum(w * dist))                 # 重み付き平均距離
    R_pull = wmean_dist / (umean_dist + 1e-9)            # >1: 重みが外れseedを選好
    rmse_base = float(np.sqrt(np.mean((blend - true)**2)))
    rmse_median = float(np.sqrt(np.mean((med - true)**2)))  # robust集約の実力

    # --- 調査A: gap-mask の悪化 ---
    gr = raw_ev(wid)
    sk30 = g.build_skip(gr, 30)
    skall = g.build_skip(gr, 1)
    rm30 = g.run_full(S, skip=sk30, n_seeds=N_SEEDS, grid=True)['blend']
    rmall = g.run_full(S, skip=skall, n_seeds=N_SEEDS, grid=True)['blend']
    rmse_m30 = float(np.sqrt(np.mean((rm30 - true)**2)))
    rmse_mall = float(np.sqrt(np.mean((rmall - true)**2)))

    return dict(
        wid=wid, n_ev=n, frac_missing=float(np.isnan(gr).mean()),
        sse_pers=float(np.sum((pers - true)**2)),
        sse_base=float(np.sum((blend - true)**2)), rmse_base=rmse_base,
        sse_median=float(np.sum((med - true)**2)), rmse_median=rmse_median,
        sse_m30=float(np.sum((rm30 - true)**2)), rmse_m30=rmse_m30, n_skip30=int(sk30.sum()),
        sse_mall=float(np.sum((rmall - true)**2)), rmse_mall=rmse_mall, n_skipall=int(skall.sum()),
        neff_seed=neff, wmax=wmax, top_seed=top,
        top_dist=top_dist, median_dist=median_dist, max_dist=max_dist,
        winner_is_maxdist=winner_is_maxdist, umean_dist=umean_dist,
        wmean_dist=wmean_dist, R_pull=R_pull,
    )


def main():
    wids = list_train_wells()
    # JIT ウォームアップ
    _ = one_well(wids[0])
    t0 = time.time()
    rows = []
    for i, wid in enumerate(wids):
        r = one_well(wid)
        if r is not None:
            rows.append(r)
        if (i + 1) % 25 == 0:
            print(f'  {i+1}/{len(wids)}  ({time.time()-t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows).sort_values('wid').reset_index(drop=True)
    df.to_csv('EXP/exp200/investigate773.csv', index=False)

    N = df['n_ev'].sum()
    def pooled(c): return float(np.sqrt(df[c].sum() / N))
    print('\n============ フル773 pooled RMSE ============')
    print(f'persistence   : {pooled("sse_pers"):.4f}  (exp001=15.9099 一致で集計正当)')
    print(f'baseline PF   : {pooled("sse_base"):.4f}  (128seed numba_grid)')
    print(f'mask L>=30    : {pooled("sse_m30"):.4f}  Δ={pooled("sse_m30")-pooled("sse_base"):+.4f}')
    print(f'mask all-interp: {pooled("sse_mall"):.4f}  Δ={pooled("sse_mall")-pooled("sse_base"):+.4f}')
    print(f'seed-median集約: {pooled("sse_median"):.4f}  Δ={pooled("sse_median")-pooled("sse_base"):+.4f}')
    print(f'\n所要 {time.time()-t0:.0f}s, wells={len(df)}')


if __name__ == '__main__':
    main()
