"""exp179 — 提出NB の新規セルのみ smoke(公開NB本体は koolbox 必要でローカル不可=Kaggle検証済)。
synthetic lb7295 submission.csv を作り、① 後処理セル / ② exp169 deploy+blend を 3井 sample で exec。
Run: cd ROOT && EXP/exp008/.venv/bin/python EXP/exp179/_smoke_lbspec.py"""
import os, sys, json, glob
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
os.chdir(ROOT)


def synth_lb7295():
    """input/test の eval 点に synthetic lb7295 予測(last + 緩やかドリフト)を作り submission.csv へ。"""
    sample = pd.read_csv('input/sample_submission.csv')
    rows = {}
    for f in glob.glob('input/test/*__horizontal_well.csv'):
        wid = os.path.basename(f).split('__')[0]
        hw = pd.read_csv(f)
        kn = hw[hw['TVT_input'].notna()]
        if len(kn) == 0:
            continue
        last = float(kn.iloc[-1]['TVT_input'])
        ev = hw[hw['TVT_input'].isna()]
        for k, (ri, _) in enumerate(ev.iterrows()):
            rows[f'{wid}_{ri}'] = last + 3.0 * np.sin(k / 500.0)   # synthetic drift
    s = sample[['id']].copy()
    s['tvt'] = s['id'].map(rows).fillna(11800.0)
    s.to_csv('submission.csv', index=False)
    return s


def exec_cells(nb_path, from_marker=None, only_last=False):
    nb = json.load(open(nb_path))
    codes = [(''.join(c['source'])) for c in nb['cells'] if c['cell_type'] == 'code']
    if only_last:
        codes = [codes[-1]]
    elif from_marker:
        start = next(i for i, s in enumerate(codes) if from_marker in s)
        codes = codes[start:]
    g = {'__name__': '__main__'}
    for i, src in enumerate(codes):
        exec(compile(src, f'<{os.path.basename(nb_path)} code {i}>', 'exec'), g)
    return g


print('=== ① light smoke (de-shrink + projection post-process) ===')
synth = synth_lb7295()
g1 = exec_cells('EXP/exp179/submission_exp179_light_nb.ipynb', only_last=True)
s1 = pd.read_csv('submission.csv')
print(f'  ① submission: {s1.shape} NaN={int(s1["tvt"].isna().sum())} '
      f'changed_vs_synth={int((s1["tvt"].values != synth["tvt"].values).sum())} '
      f'mean={s1["tvt"].mean():.2f}')
assert s1["tvt"].notna().all() and len(s1) == len(synth)

print('\n=== ② aggressive smoke (exp169 deploy FORCE_HIDDEN + affine blend) ===')
synth_lb7295()   # reset submission.csv to synthetic lb7295 for CAP_LB
g2 = exec_cells('EXP/exp179/submission_exp179_aggressive_nb.ipynb', from_marker='capture lb7295')
s2 = pd.read_csv('submission.csv')
print(f'  ② submission: {s2.shape} NaN={int(s2["tvt"].isna().sum())} mean={s2["tvt"].mean():.2f}')
print(f'  arms: lb7295_df={g2["lb7295_df"].shape} exp169C_df={g2["exp169C_df"].shape} selector_df={g2["selector_df"].shape}')
# selector_df must be non-empty (FORCE_HIDDEN → selector computed for all wells)
assert len(g2['selector_df']) > 0, 'selector_df empty (FORCE_HIDDEN not exercised)'
assert s2["tvt"].notna().all()
print('\n=== BOTH new-cell paths OK ===')
os.remove('submission.csv')
