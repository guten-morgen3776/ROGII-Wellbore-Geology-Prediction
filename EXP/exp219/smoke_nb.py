"""exp219 提出 NB の end-to-end smoke(ローカル sample, FORCE_HIDDEN=True, seed 削減)。
cseg(C_segment_pf)arm + selector_decorr anchor + UK 救済 の deploy 経路が NaN/inf 無しで動くか確認。"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def run_nb(name='exp219_cseg_anchor', nseeds=16):
    nb = json.load(open(os.path.join(HERE, f'submission_{name}_nb.ipynb')))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    src = '\n\n'.join(code)
    src = src.replace('FORCE_HIDDEN = False', 'FORCE_HIDDEN = True')
    src = src.replace('N_SEEDS = 128', f'N_SEEDS = {nseeds}')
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
          f'{time.time()-t0:.0f}s')
    os.rename(os.path.join(HERE, 'submission.csv'), os.path.join(HERE, f'smoke_submission_{name}.csv'))
    assert nan == 0, 'NaN/inf in submission!'
    return len(sub), nan


if __name__ == '__main__':
    run_nb(nseeds=int(sys.argv[1]) if len(sys.argv) > 1 else 16)
