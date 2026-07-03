"""exp178 — 提出NB のローカル端到端 smoke。code セルを順に exec(cwd=ROOT で local fallback 解決)。
Run: cd ROOT && EXP/exp008/.venv/bin/python EXP/exp178/_smoke_nb.py EXP/exp178/submission_exp178_balanced_nb.ipynb"""
import sys, os, json, time, traceback

nb_path = sys.argv[1] if len(sys.argv) > 1 else 'EXP/exp178/submission_exp178_balanced_nb.ipynb'
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
os.chdir(ROOT)
if os.path.exists('submission.csv'):
    os.remove('submission.csv')

nb = json.load(open(nb_path))
code_cells = [(i, ''.join(c['source'])) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
g = {'__name__': '__main__'}
t0 = time.time()
for i, src in code_cells:
    t1 = time.time()
    try:
        exec(compile(src, f'<cell {i}>', 'exec'), g)
    except Exception:
        print(f'\n!!! CELL {i} FAILED after {time.time()-t1:.0f}s !!!')
        traceback.print_exc()
        sys.exit(1)
    print(f'--- cell {i} ok ({time.time()-t1:.0f}s) ---', flush=True)

print(f'\n=== ALL CELLS OK ({time.time()-t0:.0f}s) ===')
import pandas as pd
if os.path.exists('submission.csv'):
    s = pd.read_csv('submission.csv')
    print(f'submission.csv: {s.shape} NaN={int(s["tvt"].isna().sum())} '
          f'tvt[min={s["tvt"].min():.1f} mean={s["tvt"].mean():.1f} max={s["tvt"].max():.1f}]')
    print('captured arms present:', [k for k in ('hgb_df', 'pf_df', 'cnn_df') if k in g])
    os.remove('submission.csv')
else:
    print('!!! submission.csv NOT written !!!'); sys.exit(1)
