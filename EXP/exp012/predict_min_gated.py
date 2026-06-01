"""
ROGII Wellbore — exp012: PF + confidence-gated persistence blend (production).

exp011 の predict_min.py(物理(可視)+PF(隠れ))を土台に、隠れ井エンジン=PFアンサンブルの
出力を「信頼度ゲート付き persistence ブレンド」に置き換える。

ゲートの根拠と ★フル773検証での重要な訂正(EXP/exp012/README.md):
  - 当初(160井部分集合)は seed_std_mean(seed間不一致)が「PF負け」を綺麗に分離し、c_hi=1.0で
    勝ち井保護しつつ 9.45->8.83 と見えた。だが FULL 773 検証で 160-subset は PF に楽観的と判明:
    生PF honest CV 9.45(160) -> 11.08(773)。フル773では seed_std の per-well 信頼度は global 一律
    縮小への上乗せがほぼ無く(ratio 10.50 vs global 10.57)、信号分離も部分集合の産物だった。
  - => ゲートの実体 = 「PFは系統的に自信過剰 -> 一律 ~22% persistence へ縮小」。生PF 11.08 -> 10.57(CV)。
    ただし DWTスタック10.40 / cloud-plane9.98 には及ばず standalone 改善ではない(価値=アンサンブル多様性)。

ゲート: per-well 予測 = c * PF + (1-c) * persistence(=last_tvt)
        z = (seed_std_mean - GATE_MU) / GATE_SD          # train 較正の標準化
        c = clip(GATE_C_HI - GATE_K * max(z, 0), GATE_C_LO, GATE_C_HI)
        既定 GATE_K=0 => c = GATE_C_HI = 0.78 (純 global 縮小)。seed_std は計算・印字するが既定では未使用。
GATE_* は **train(真TVTを持つ訓練井)で較正したハイパラ**(=リーク無、本番でも固定)。
PF/物理の数値は exp011 と完全同一(seed/ハイパラ不変)。計装は seed_std 算出のみ追加。
"""
import os, glob, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ===== gate hyperparameters — calibrated/verified on FULL 773 train wells @128 seeds =====
# ★重要(2026-06-02 フル773検証で判明): seed=0 の160井部分集合はPFにとって楽観的だった。
#   honest pooled CV は 160-subset 9.45 -> FULL 773 で 11.08(persistence 15.91=exp001一致で集計確証)。
#   フル773では seed_std_mean による per-well 信頼度は global 一律縮小への上乗せがほぼ無い
#   (ratio 10.50 vs global 10.57、差0.07で勝ち井ダメージは増)。160で見えた綺麗な分離は部分集合の産物。
#   => ゲートの実体は「PFは系統的に自信過剰 -> 一律 ~22% persistence へ縮小」。GATE_K=0 = 純 global 縮小。
#   結果: 生PF 11.08 -> global縮小 10.57(-0.51, CV)。ただし DWTスタック10.40 / cloud-plane9.98 には及ばず
#   standalone改善ではない(PFの価値はアンサンブル多様性)。詳細 EXP/exp012/README.md。
GATE_MU   = 2.1759  # mean(seed_std_mean) over FULL 773 train wells @128 seeds
GATE_SD   = 2.3771  # std(seed_std_mean)  over FULL 773 train wells @128 seeds
GATE_C_HI = 0.78    # global shrink level: c = 0.78 for all wells (PF over-confidence correction)
GATE_C_LO = 0.0
GATE_K    = 0.00    # 0 = pure global shrink (seed_std modulation found non-robust on full 773).
                    #     set >0 (e.g. 0.10, c_hi=1.0) to re-enable seed_std ramp — NOT recommended (see README)
# =========================================================================================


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
        d = os.path.dirname(hits[0]); print(f'Discovered INPUT_DIR={d}'); return d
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
    """exp011 と数値同一の PF。(predictions_array, total_log_likelihood) を返す。"""
    tw_s   = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0

    last     = kn.iloc[-1]
    last_tvt = float(last['TVT_input']); last_Z = float(last['Z']); last_MD = float(last['MD'])

    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m  = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N = n_particles
    rng = np.random.default_rng(seed)
    ls   = last_tvt + last_Z
    pos  = ls + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w    = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float); z_v = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev)); prev_MD = last_MD; log_lik = 0.0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos  = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos   = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d  = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.)); lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum()); log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev_MD = md_v[i]

    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_lik_ensemble_gated(hw, tw, n_particles=500, n_seeds=128, scale=5.0):
    """exp011 と同一の PF lik-ensemble を計算し、信頼度ゲート blend を適用。
       返り値: (gated_pred_full, info) — info に seed_std_mean / c / raw_pf を格納。"""
    ev_mask = hw['TVT_input'].isna().values
    kn = hw[hw['TVT_input'].notna()]
    if ev_mask.sum() == 0 or len(kn) == 0:
        base = hw['TVT_input'].values.astype(float).copy()
        return base, dict(seed_std_mean=0.0, c=1.0, raw_pf=base)
    last_val = float(kn.iloc[-1]['TVT_input'])

    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p); liks.append(ll)
    liks = np.array(liks); weights = np.exp((liks - liks.max()) / scale); weights /= weights.sum()
    stack = np.stack(preds, 0)                    # (S, n_rows)
    raw_pf = (weights[:, None] * stack).sum(0)    # exp011 と同一の PF 出力

    # ---- observable confidence signal: lik-weighted seed disagreement over eval zone ----
    ev_stack = stack[:, ev_mask]                  # (S, n_ev)
    wmean = (weights[:, None] * ev_stack).sum(0)
    wvar  = (weights[:, None] * (ev_stack - wmean) ** 2).sum(0)
    seed_std_mean = float(np.sqrt(np.maximum(wvar, 0.0)).mean())

    # ---- gate: shrink high-disagreement wells toward persistence; protect confident winners ----
    if GATE_MU is None or GATE_SD is None:
        c = 1.0   # ungated fallback (= exp011 behaviour) until calibrated
    else:
        z = (seed_std_mean - GATE_MU) / GATE_SD
        c = float(np.clip(GATE_C_HI - GATE_K * max(z, 0.0), GATE_C_LO, GATE_C_HI))

    gated = raw_pf.copy()
    gated[ev_mask] = c * raw_pf[ev_mask] + (1.0 - c) * last_val
    return gated, dict(seed_std_mean=seed_std_mean, c=c, raw_pf=raw_pf)


def run_predictions(input_dir, n_seeds=128, force_hidden=False, verbose=True):
    train_dir = os.path.join(input_dir, 'train'); test_dir = os.path.join(input_dir, 'test')
    hw_files = sorted(glob.glob(os.path.join(test_dir, '*__horizontal_well.csv')))
    test_wells = [os.path.basename(f).split('__')[0] for f in hw_files]
    sample = pd.read_csv(os.path.join(input_dir, 'sample_submission.csv'))
    sample['well'] = sample['id'].str[:8]; sample['row_idx'] = sample['id'].str[9:].astype(int)
    train_wids = set(os.path.basename(f).split('__')[0]
                     for f in glob.glob(os.path.join(train_dir, '*__horizontal_well.csv')))

    rows = []
    for wid in test_wells:
        if verbose: print(f'Processing {wid}...')
        hw_te, tw_te = load_well(wid, test_dir)
        tvt_phys = None; hw_tr = None; tw_tr = None
        if (not force_hidden) and wid in train_wids:
            try:
                hw_tr, tw_tr = load_well(wid, train_dir)
                hw_te['TVT_input'] = hw_tr['TVT_input'].values
                tvt_phys = tvt_from_contacts(hw_tr, tw_tr)
            except Exception as e:
                if verbose: print(f'  Physical model failed: {e}')
                tvt_phys = None
        try:
            tw_ref = tw_tr if tw_tr is not None else tw_te
            tvt_pf, info = run_pf_lik_ensemble_gated(hw_te, tw_ref, n_particles=500, n_seeds=n_seeds, scale=5.0)
            if verbose: print(f'  PF gated OK (seed_std={info["seed_std_mean"]:.2f} c={info["c"]:.3f})')
        except Exception as e:
            if verbose: print(f'  PF failed: {e}')
            last_known = hw_te['TVT_input'].dropna()
            last_val = float(last_known.iloc[-1]) if len(last_known) > 0 else 0.0
            tvt_pf = hw_te['TVT_input'].fillna(last_val).values.astype(float)

        ws = sample[sample['well'] == wid]
        for _, row in ws.iterrows():
            ridx = int(row['row_idx'])
            tvt_val = float(tvt_phys.iloc[ridx]) if tvt_phys is not None else float(tvt_pf[ridx])
            rows.append({'id': row['id'], 'tvt': tvt_val})
        if verbose: print(f'  Added {len(ws)} rows')
    return pd.DataFrame(rows)


def main():
    input_dir = find_input_dir()
    submission = run_predictions(input_dir, n_seeds=128, force_hidden=False)
    submission.to_csv('submission.csv', index=False)
    print(f'\nDone: {len(submission)} rows'); print(submission.head())


if __name__ == '__main__':
    main()
