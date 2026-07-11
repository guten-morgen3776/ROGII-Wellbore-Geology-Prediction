"""exp219 GPU 提出 NB の end-to-end smoke(ローカル=CUDA 無し→numba fallback 経路)。
Mac は CUDA 無しゆえ GPU_ENGINES=None → numba fallback(exp219 numba NB と同一エンジン)で
deploy 組立(prep→PF4本→selector_decorr→cseg mix→gate→UK 救済→submission)が NaN 無しで通るか確認。
= GPU 版の blend 組立ロジックを numba エンジンで検証(GPU カーネルの正しさは Kaggle で別途)。"""
import json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def run(nseeds=8):
    nb = json.load(open(os.path.join(HERE, "submission_exp219_gpu_cseg_anchor_nb.ipynb")))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    src = '\n\n'.join(code)
    REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
    src = src.replace('N_SEEDS = 128', f'N_SEEDS = {nseeds}')
    src = src.replace('FORCE_HIDDEN = False', 'FORCE_HIDDEN = True')
    src = src.replace('INPUT_DIR = find_input_dir()', f"INPUT_DIR = os.path.join({REPO!r}, 'input')")
    cwd0 = os.getcwd(); os.chdir(HERE)
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
    g = {'__name__': '__smoke__'}
    t0 = time.time()
    try:
        exec(compile(src, 'gpu_nb', 'exec'), g)
    finally:
        os.chdir(cwd0)
    sub = pd.read_csv(os.path.join(HERE, 'submission.csv'))
    nan = int(sub['tvt'].isna().sum() + (~np.isfinite(sub['tvt'].values)).sum())
    print(f'[gpu_nb smoke] rows={len(sub)} NaN/inf={nan} '
          f'tvt[min/med/max]={sub.tvt.min():.1f}/{sub.tvt.median():.1f}/{sub.tvt.max():.1f} {time.time()-t0:.0f}s')
    os.rename(os.path.join(HERE, 'submission.csv'), os.path.join(HERE, 'smoke_submission_gpu.csv'))
    assert nan == 0, 'NaN/inf in submission!'


if __name__ == '__main__':
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
