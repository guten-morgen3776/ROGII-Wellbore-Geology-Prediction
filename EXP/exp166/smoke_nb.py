"""各提出ノートを exec して end-to-end smoke(ローカル sample test, FORCE_HIDDEN=True, seed削減)。
submission.csv が出来て row 数=sample 行・NaN/inf 無し・基準(persistence)と乖離しすぎないかを確認。"""
import json, os, sys, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def run_nb(name, nseeds=16):
    path = os.path.join(HERE, f'submission_{name}_nb.ipynb')
    nb = json.load(open(path))
    code = []
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            code.append(''.join(c['source']))
    src = '\n\n'.join(code)
    # patch for fast smoke
    src = src.replace('FORCE_HIDDEN = False', 'FORCE_HIDDEN = True')
    src = src.replace('N_SEEDS = 128', f'N_SEEDS = {nseeds}')
    # run in HERE so cwd-based input/ fallback (../../input) resolves to repo input/
    cwd0 = os.getcwd(); os.chdir(HERE)
    # remove any stale submission
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
    g = {'__name__': '__smoke__'}
    t0 = __import__('time').time()
    try:
        exec(compile(src, f'nb_{name}', 'exec'), g)
    finally:
        os.chdir(cwd0)
    sub = pd.read_csv(os.path.join(HERE, 'submission.csv'))
    nan = int(sub['tvt'].isna().sum() + (~np.isfinite(sub['tvt'].values)).sum())
    print(f'[{name}] rows={len(sub)} cols={list(sub.columns)} NaN/inf={nan} '
          f'tvt[min/med/max]={sub.tvt.min():.1f}/{sub.tvt.median():.1f}/{sub.tvt.max():.1f} '
          f'{__import__("time").time()-t0:.0f}s')
    os.rename(os.path.join(HERE, 'submission.csv'), os.path.join(HERE, f'smoke_submission_{name}.csv'))
    return len(sub), nan


if __name__ == '__main__':
    names = sys.argv[1:] or ['t8', 'combined', 'kde', 'selector']
    for nm in names:
        run_nb(nm)
