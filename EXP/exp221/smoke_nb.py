"""exp221 提出 NB の end-to-end smoke(ローカル sample, FORCE_HIDDEN=True, seed 削減)。
exp195 救済アーム(setup_globals=field/κ 構築, k16_eval)を含む deploy 経路が NaN/inf 無しで動くか確認。
救済発火を強制的に確認したい場合は --tau で GATE_TAU を下げる(machinery 実行確認用, 数値評価用でない)。"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def run_nb(name='exp221_exp195_rescue', nseeds=16, tau=None):
    nb = json.load(open(os.path.join(HERE, f'submission_{name}_nb.ipynb')))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    src = '\n\n'.join(code)
    src = src.replace('FORCE_HIDDEN = False', 'FORCE_HIDDEN = True')
    src = src.replace('N_SEEDS = 128', f'N_SEEDS = {nseeds}')
    if tau is not None:
        # gate 定数行 `RESCUE_ALPHA, GATE_TAU = 1.0000, 1.0000` の τ だけ差替(machinery 実行確認用)
        import re
        src, nrep = re.subn(r'(RESCUE_ALPHA, GATE_TAU = [0-9.]+, )[0-9.]+',
                            lambda m: m.group(1) + str(tau), src)
        assert nrep == 1, f'GATE_TAU override replaced {nrep} sites'
    cwd0 = os.getcwd(); os.chdir(HERE)
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
    g = {'__name__': '__smoke__'}
    t0 = time.time()
    try:
        exec(compile(src, f'nb_{name}', 'exec'), g)
    finally:
        os.chdir(cwd0)
    sub = pd.read_csv(os.path.join(HERE, 'submission.csv'))
    nan = int(sub['tvt'].isna().sum() + (~np.isfinite(sub['tvt'].values)).sum())
    print(f'[{name}] rows={len(sub)} cols={list(sub.columns)} NaN/inf={nan} '
          f'tvt[min/med/max]={sub.tvt.min():.1f}/{sub.tvt.median():.1f}/{sub.tvt.max():.1f} '
          f'{time.time()-t0:.0f}s (tau={tau})')
    os.rename(os.path.join(HERE, 'submission.csv'), os.path.join(HERE, f'smoke_submission_{name}.csv'))
    assert nan == 0, 'NaN/inf in submission!'
    return len(sub), nan


if __name__ == '__main__':
    tau = float(sys.argv[2]) if len(sys.argv) > 2 else None
    run_nb(nseeds=int(sys.argv[1]) if len(sys.argv) > 1 else 16, tau=tau)
