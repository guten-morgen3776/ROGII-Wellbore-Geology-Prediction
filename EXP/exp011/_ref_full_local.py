"""
検証用リファレンス = 元NB `pub_nb/rogii-wellbore-tvt-physical-model.py` の
**beam 込み・main ループそのまま**をローカルで動く形にしたもの。

- PF / 物理 / load の各関数は predict_min から import(= 元NBと byte 同一。重複定義で
  ズレが生じる余地を消す)。
- beam 一式(BEAM_CONFIGS / beam_search / run_beam_ensemble)は元NBから**逐語コピー**。
- run_predictions_full() は元NB main ループ(L283-333)の**逐語**(tvt_beam を計算し、
  row 代入では使わない、までそのまま)。force_hidden は predict_min と対称に持たせ、
  PF 経路の同一性検証にも使えるようにしただけ(既定 False = 元NB 挙動)。

これと predict_min.run_predictions() の出力が一致すれば、「beam を消しても予測は不変」が実証される。
"""

import os, glob, warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from predict_min import (
    find_input_dir, load_well, tvt_from_contacts,
    run_particle_filter, run_pf_lik_ensemble,
)

warnings.filterwarnings('ignore')


# ---- beam: 元NB から逐語コピー(submission には使われない dead path) ----
BEAM_CONFIGS = [
    (10, 20.0, 144.0, 2),
    (10,  8.0,  64.0, 2),
    ( 8, 35.0, 220.0, 1),
    (10, 14.0,  90.0, 5),
    (20,  4.0,  36.0, 3),
    (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2),
    (20, 30.0, 200.0, 2),
    (15, 10.0,  80.0, 4),
    (25,  6.0,  50.0, 3),
    (10, 40.0, 300.0, 1),
    (12, 18.0, 120.0, 5),
    (30,  8.0,  70.0, 2),
    (10, 50.0, 400.0, 0),
]


def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n  = len(hgr)
    nt = len(tw_tvt)
    if n == 0:
        return np.array([last_tvt])

    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1)
        sgr = savgol_filter(hgr, win, min(2, win - 1))
    else:
        sgr = hgr.copy()

    si = int(np.argmin(np.abs(tw_tvt - last_tvt)))

    MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC    = mc * np.array([2., 1., 0., 1., 2.])

    bidx  = np.full(bs, si, dtype=np.int64)
    bcost = np.full(bs, np.inf)
    bcost[0] = 0.
    bn = 1

    result = np.zeros(n)

    for step in range(n):
        gv = sgr[step]
        ni = bidx[:bn, None] + MOVES[None, :]
        ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt)

        gr_e = (gv - tw_gr[ci])**2 / es
        tot  = bcost[:bn, None] + gr_e + MC[None, :]
        tot  = np.where(valid, tot, np.inf)

        ni_f  = ni.flatten()
        tot_f = tot.flatten()
        vf    = valid.flatten()
        ni_f  = ni_f[vf]
        tot_f = tot_f[vf]

        order = np.argsort(tot_f)
        ni_s  = ni_f[order]
        tot_s = tot_f[order]

        _, first = np.unique(ni_s, return_index=True)
        ni_u  = ni_s[first]
        tot_u = tot_s[first]

        kept = min(bs, len(ni_u))
        top  = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top  = top[np.argsort(tot_u[top])]

        bidx[:kept]  = ni_u[top]
        bcost[:kept] = tot_u[top]
        if kept < bs:
            bidx[kept:]  = bidx[kept - 1]
            bcost[kept:] = np.inf
        bn = kept

        result[step] = tw_tvt[bidx[0]]

    return result


def run_beam_ensemble(hw, tw):
    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy()

    last_tvt = float(kn.iloc[-1]['TVT_input'])
    tw_s  = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)
    hgr    = gr_all[ev.index]

    beam_results = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
                    for (bs, mc, es, r) in BEAM_CONFIGS]

    beam_mean = np.stack(beam_results, 0).mean(0)

    out = hw['TVT_input'].values.astype(float).copy()
    out[list(ev.index)] = beam_mean
    return out


def run_predictions_full(input_dir, n_seeds=128, force_hidden=False, verbose=True):
    """元NB main ループの逐語(beam を計算して捨てる、までそのまま)。"""
    train_dir = os.path.join(input_dir, 'train')
    test_dir  = os.path.join(input_dir, 'test')

    hw_files   = sorted(glob.glob(os.path.join(test_dir, '*__horizontal_well.csv')))
    test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]

    sample = pd.read_csv(os.path.join(input_dir, 'sample_submission.csv'))
    sample['well']    = sample['id'].str[:8]
    sample['row_idx'] = sample['id'].str[9:].astype(int)

    train_wids = set(
        os.path.basename(f).split('__')[0]
        for f in glob.glob(os.path.join(train_dir, '*__horizontal_well.csv'))
    )

    rows = []
    for wid in test_wells:
        if verbose:
            print(f'\nProcessing {wid}...')
        hw_te, tw_te = load_well(wid, test_dir)

        tvt_phys = None
        hw_tr = None
        tw_tr = None

        if (not force_hidden) and wid in train_wids:
            try:
                hw_tr, tw_tr = load_well(wid, train_dir)
                hw_te['TVT_input'] = hw_tr['TVT_input'].values
                tvt_phys = tvt_from_contacts(hw_tr, tw_tr)
                if verbose:
                    print('  Physical model OK')
            except Exception as e:
                if verbose:
                    print(f'  Physical model failed: {e}')
                tvt_phys = None

        try:
            tw_ref = tw_tr if tw_tr is not None else tw_te
            tvt_pf = run_pf_lik_ensemble(hw_te, tw_ref, n_particles=500, n_seeds=n_seeds, scale=5.0)
            if verbose:
                print('  PF lik-ensemble OK')
        except Exception as e:
            if verbose:
                print(f'  PF failed: {e}')
            last_known = hw_te['TVT_input'].dropna()
            last_val   = float(last_known.iloc[-1]) if len(last_known) > 0 else 0.0
            tvt_pf = hw_te['TVT_input'].fillna(last_val).values.astype(float)

        # --- DEAD PATH (元NB と同様に計算するが row 代入には使わない) ---
        try:
            tw_ref = tw_tr if tw_tr is not None else tw_te
            tvt_beam = run_beam_ensemble(hw_te, tw_ref)
            if verbose:
                print('  Beam 14-config ensemble OK')
        except Exception as e:
            if verbose:
                print(f'  Beam failed: {e}')
            tvt_beam = tvt_pf.copy()
        # ----------------------------------------------------------------

        ws = sample[sample['well'] == wid]
        for _, row in ws.iterrows():
            ridx = int(row['row_idx'])
            if tvt_phys is not None:
                tvt_val = float(tvt_phys.iloc[ridx])
            else:
                tvt_val = float(tvt_pf[ridx])
            rows.append({'id': row['id'], 'tvt': tvt_val})
        if verbose:
            print(f'  Added {len(ws)} rows')

    return pd.DataFrame(rows)


if __name__ == '__main__':
    input_dir = find_input_dir()
    sub = run_predictions_full(input_dir, n_seeds=128, force_hidden=False)
    sub.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'submission_full.csv'), index=False)
    print(f'\nDone: {len(sub)} rows -> submission_full.csv')
