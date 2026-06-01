"""
ROGII Wellbore Geology Prediction — MINIMAL (exp011)

公開NB `pub_nb/rogii-wellbore-tvt-physical-model.py`(v12)から、
**実際に submission の値を作る処理だけ**を残したもの。

提出値の作られ方(元NB main ループ L323-332):
  - 可視井(well id が train に在る)   -> 物理モデル  tvt_from_contacts  (tvt_phys)
  - 隠れ井(本物のテスト)             -> PFアンサンブル run_pf_lik_ensemble (tvt_pf)

→ なので残したのは: find_input_dir / load_well / tvt_from_contacts /
   run_particle_filter / run_pf_lik_ensemble / main ループ(物理 or PF の代入)。

**削除した dead code**(元NBで計算されるが submission に一切使われない):
  - BEAM_CONFIGS / beam_search / run_beam_ensemble と main の tvt_beam 一式
    (row 代入は tvt_phys か tvt_pf のみを読む。tvt_beam は計算後に捨てられる)
  - savgol_filter の import(beam 専用だった)

予測ロジック(PF/物理の計算式・seed・ハイパラ)は元NBと**完全に同一**。
本ファイルは Kaggle でも(/kaggle/input)ローカルでも(repo の input/)動く。
同一出力の検証は verify_identical.py を参照。
"""

import os, glob, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')


def find_input_dir():
    cands = ['/kaggle/input/rogii-wellbore-geology-prediction',
             '/kaggle/input/competitions/rogii-wellbore-geology-prediction']
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        cands += [os.path.abspath(os.path.join(here, '..', '..', 'input'))]
    except NameError:
        pass
    cands += [os.path.join(os.getcwd(), 'input')]
    for c in cands:
        if os.path.isfile(os.path.join(c, 'sample_submission.csv')):
            print(f'INPUT_DIR={c}')
            return c
    hits = glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    if hits:
        d = os.path.dirname(hits[0])
        print(f'Discovered INPUT_DIR={d}')
        return d
    raise FileNotFoundError('Cannot locate competition data')


def load_well(wid, base):
    hw = pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(base, f'{wid}__typewell.csv'))
    return hw, tw


def tvt_from_contacts(hw_tr, tw_tr, ref_col='EGFDU'):
    tw_g = tw_tr.dropna(subset=['Geology'])
    ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    if np.isnan(ref_tvt):
        ref_col = tw_g['Geology'].iloc[0]
        ref_tvt = tw_g[tw_g['Geology'] == ref_col]['TVT'].min()
    offset = (hw_tr['TVT'] - (ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]))).mean()
    return ref_tvt - (hw_tr['Z'] - hw_tr[ref_col]) + offset


def run_particle_filter(hw, tw, n_particles=500, seed=42):
    """Conservative PF. Returns (predictions_array, total_log_likelihood)."""
    tw_s   = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0

    last     = kn.iloc[-1]
    last_tvt = float(last['TVT_input'])
    last_Z   = float(last['Z'])
    last_MD  = float(last['MD'])

    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values)
    dz = np.diff(tail['Z'].values)
    dm = np.diff(tail['MD'].values)
    m  = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N   = n_particles
    rng = np.random.default_rng(seed)
    ls   = last_tvt + last_Z
    pos  = ls + 2.0 * rng.standard_normal(N)  # wider init spread helps wells with abrupt TVT shift at PS
    rate = ir + 0.01 * rng.standard_normal(N)
    w    = np.ones(N) / N

    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float)
    z_v  = ev['Z'].values.astype(float)
    # Interpolate GR gaps before tracking — critical for wells with high NaN fraction
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev))
    prev_MD = last_MD
    log_lik = 0.0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos  = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos   = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d  = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w)
            u0  = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos  = pos[idx]  + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w    = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]

    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=128, scale=5.0):
    """128-seed lik-weighted PF ensemble."""
    preds = []
    liks  = []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p)
        liks.append(ll)

    liks   = np.array(liks)
    liks_n = liks - liks.max()
    weights = np.exp(liks_n / scale)
    weights /= weights.sum()

    return (weights[:, None] * np.stack(preds, 0)).sum(0)


def run_predictions(input_dir, n_seeds=128, force_hidden=False, verbose=True):
    """
    元NB main ループ(L273-333)と同一の代入で submission を作る(beam を除いただけ)。

    force_hidden=True なら可視井でも物理モデルを使わず PF 経路に流す
    (本物の隠しテスト = 全井 hidden を再現するための検証用フラグ。元NBの既定は False)。
    """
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
            print(f'Processing {wid}...')
        hw_te, tw_te = load_well(wid, test_dir)

        tvt_phys = None
        hw_tr = None
        tw_tr = None

        # Physical model for visible wells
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

        # 128-seed likelihood-weighted PF ensemble (hidden-well engine)
        try:
            tw_ref = tw_tr if tw_tr is not None else tw_te
            tvt_pf = run_pf_lik_ensemble(hw_te, tw_ref, n_particles=500, n_seeds=n_seeds, scale=5.0)
            if verbose:
                print(f'  PF {n_seeds}-seed lik-ensemble OK')
        except Exception as e:
            if verbose:
                print(f'  PF failed: {e}')
            last_known = hw_te['TVT_input'].dropna()
            last_val   = float(last_known.iloc[-1]) if len(last_known) > 0 else 0.0
            tvt_pf = hw_te['TVT_input'].fillna(last_val).values.astype(float)

        ws = sample[sample['well'] == wid]
        for _, row in ws.iterrows():
            ridx = int(row['row_idx'])
            if tvt_phys is not None:
                tvt_val = float(tvt_phys.iloc[ridx])   # visible well: physical model
            else:
                tvt_val = float(tvt_pf[ridx])          # hidden well: PF-only
            rows.append({'id': row['id'], 'tvt': tvt_val})
        if verbose:
            print(f'  Added {len(ws)} rows')

    return pd.DataFrame(rows)


def main():
    input_dir = find_input_dir()
    submission = run_predictions(input_dir, n_seeds=128, force_hidden=False)
    submission.to_csv('submission.csv', index=False)
    print(f'\nDone: {len(submission)} rows')
    print(submission.head())


if __name__ == '__main__':
    main()
