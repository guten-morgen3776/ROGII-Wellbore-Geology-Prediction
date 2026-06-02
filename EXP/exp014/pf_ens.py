"""exp014: exp011 の PF(particle_filter)を忠実移植したアンサンブル版。

exp013(=exp007)の特徴量 `pf_ancc` は内蔵 numba の単発 PF(run_pf_ancc / _pf_ancc,
N=600・単一シード)で作られていた。これを exp011/predict_min.py の PF
(run_particle_filter / run_pf_lik_ensemble)に差し替える:
  - 初期分散 init_spread=2.0(exp011)← 内蔵版 IS=0.3
  - GR 欠損を補間してから尤度を毎ステップ適用(exp011)← 内蔵版は NaN ステップをスキップ
  - 128(既定は実行時間優先で 32)シードの尤度加重アンサンブル ← 内蔵版は単発

さらに、信頼度特徴として **per-point seed_std(シード間不一致, 尤度加重)** を返す。
返り値: eval 点ごとの (mean_tvt, post_std, seed_std)。

コア動力学/尤度/リサンプルのパラメータは exp011 と完全一致
(MOM=0.998, VN=0.002, PN=0.005, RP=0.1, RR=0.001, RESAMP=0.5, clip ±100)。
RNG は np.random.default_rng(seed) なのでシードごとに決定的・スレッド安全(再現可能)。
"""
import numpy as np
import pandas as pd

# --- exp011-faithful PF ensemble knobs (この4つだけ調整すればよい) ---
PF_ENS_N = 500          # 粒子数(exp011 と同じ)
PF_ENS_SEEDS = 64       # アンサンブルのシード数。32=高速/点推定はほぼ128と同等, 64=均衡(既定), 128=exp011完全一致
PF_ENS_SCALE = 5.0      # 尤度加重の温度(exp011 と同じ)
PF_ENS_IS = 2.0         # 初期分散(exp011=2.0; 内蔵版pf_ancc=0.3)


def _pf_sim(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, ls, ir, last_MD, tlo, thi, N, seed, init_spread):
    """exp011 run_particle_filter の1シード分(numpy, 不変量は外で計算済)。
    返り値: (res, pstd, log_lik) いずれも eval 点ごと(res=加重平均TVT, pstd=事後std)。"""
    rng = np.random.default_rng(seed)
    pos = ls + init_spread * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    n_ev = len(md_v)
    res = np.empty(n_ev); pstd = np.empty(n_ev)
    prev_MD = last_MD; log_lik = 0.0
    ar = np.arange(N) / N
    for i in range(n_ev):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tlo, thi)
        pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d * d, 600.)); lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum()); log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        n_eff = 1.0 / (w * w).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + ar), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
        tvt_par = pos - z_v[i]
        mean_i = float(np.dot(w, tvt_par)); res[i] = mean_i
        pstd[i] = float(np.dot(w, (tvt_par - mean_i) ** 2)) ** 0.5
        prev_MD = md_v[i]
    return res, pstd, log_lik


def run_pf_ancc_ens(hw, tw_tvt, tw_gr, N=PF_ENS_N, n_seeds=PF_ENS_SEEDS,
                    scale=PF_ENS_SCALE, init_spread=PF_ENS_IS):
    """pf_ancc を exp011 の尤度加重 PF アンサンブルに差し替え。
    tw_tvt は昇順、tw_gr は NaN 可(内部で平均充填)。
    返り値: eval 点ごとの (mean_tvt, post_std, seed_std) float32。"""
    ev_mask = hw['TVT_input'].isna().to_numpy()
    n_ev = int(ev_mask.sum())
    if n_ev == 0:
        return np.array([], np.float32), np.array([], np.float32), np.array([], np.float32)
    tw_tvt = np.asarray(tw_tvt, np.float64)
    tw_gr = np.asarray(tw_gr, np.float64)
    if np.isnan(tw_gr).any():
        tw_gr = np.where(np.isnan(tw_gr), np.nanmean(tw_gr), tw_gr)

    # --- 不変量(全シード共通)を1回だけ算出: exp011 run_particle_filter L70-107 相当 ---
    kn = hw[hw['TVT_input'].notna()]
    last = kn.iloc[-1]
    last_tvt = float(last['TVT_input']); last_Z = float(last['Z']); last_MD = float(last['MD'])
    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))
    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values); dz = np.diff(tail['Z'].values); dm = np.diff(tail['MD'].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    ls = last_tvt + last_Z
    md_v = hw['MD'].to_numpy(np.float64)[ev_mask]
    z_v = hw['Z'].to_numpy(np.float64)[ev_mask]
    gr_v = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).to_numpy(np.float64)[ev_mask]
    tlo = float(tw_tvt[0]) - 100.; thi = float(tw_tvt[-1]) + 100.

    preds = np.empty((n_seeds, n_ev)); pstds = np.empty((n_seeds, n_ev)); liks = np.empty(n_seeds)
    for s in range(n_seeds):
        r, ps, ll = _pf_sim(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, ls, ir, last_MD, tlo, thi, N, s, init_spread)
        preds[s] = r; pstds[s] = ps; liks[s] = ll

    wts = np.exp((liks - liks.max()) / scale); wts /= wts.sum()
    mean = (wts[:, None] * preds).sum(0)
    post_std = (wts[:, None] * pstds).sum(0)
    seed_std = np.sqrt(np.maximum((wts[:, None] * (preds - mean[None, :]) ** 2).sum(0), 0.0))
    return mean.astype(np.float32), post_std.astype(np.float32), seed_std.astype(np.float32)


# ----------------------------- smoke test -----------------------------
if __name__ == '__main__':
    import sys, glob, os
    base = os.path.join(os.path.dirname(__file__), '..', '..', 'input', 'train')
    wid = sys.argv[1] if len(sys.argv) > 1 else os.path.basename(
        sorted(glob.glob(os.path.join(base, '*__horizontal_well.csv')))[0]).split('__')[0]
    hw = pd.read_csv(os.path.join(base, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(base, f'{wid}__typewell.csv')).sort_values('TVT')
    tw_tvt = tw['TVT'].to_numpy(np.float32); tw_gr = tw['GR'].to_numpy(np.float32)
    n_ev = int(hw['TVT_input'].isna().sum())
    last_tvt = float(hw[hw['TVT_input'].notna()]['TVT_input'].iloc[-1])
    print(f'well={wid} n_ev={n_ev} last_tvt={last_tvt:.2f} tw_tvt=[{tw_tvt.min():.1f},{tw_tvt.max():.1f}]')

    mean, pstd, sstd = run_pf_ancc_ens(hw, tw_tvt, tw_gr, n_seeds=8)
    print(f'shapes mean/pstd/sstd: {mean.shape} {pstd.shape} {sstd.shape} (expect {n_ev})')
    assert mean.shape == (n_ev,) == pstd.shape == sstd.shape
    assert np.isfinite(mean).all() and np.isfinite(pstd).all() and np.isfinite(sstd).all(), 'non-finite!'
    assert (sstd >= 0).all() and (pstd >= 0).all(), 'negative std!'
    inrange = ((mean >= tw_tvt.min() - 150) & (mean <= tw_tvt.max() + 150)).mean()
    print(f'mean in typewell-range frac: {inrange:.3f} (expect ~1.0)')
    print(f'mean[:3]={mean[:3]}  (vs last_tvt={last_tvt:.2f}; start should be near it)')
    print(f'seed_std mean/max = {sstd.mean():.3f}/{sstd.max():.3f} ; post_std mean = {pstd.mean():.3f}')
    print(f'|mean[0]-last_tvt| = {abs(mean[0]-last_tvt):.3f} (start anchored near persistence)')

    # determinism: 同一シードで2回 → 完全一致(再現性)
    mean2, _, sstd2 = run_pf_ancc_ens(hw, tw_tvt, tw_gr, n_seeds=8)
    assert np.array_equal(mean, mean2) and np.array_equal(sstd, sstd2), 'NOT deterministic!'
    print('determinism: OK (2 runs identical)')

    # ground-truth があれば RMSE を参考表示
    if 'TVT' in hw.columns and hw['TVT'].notna().any():
        ev_mask = hw['TVT_input'].isna().to_numpy()
        ytrue = hw['TVT'].to_numpy(np.float64)[ev_mask]
        ok = np.isfinite(ytrue)
        if ok.any():
            rmse_pf = np.sqrt(np.mean((mean[ok] - ytrue[ok]) ** 2))
            rmse_pers = np.sqrt(np.mean((last_tvt - ytrue[ok]) ** 2))
            print(f'[ref] RMSE pf_ens={rmse_pf:.3f}  persistence={rmse_pers:.3f}  (1 well, s8)')
    print('SMOKE TEST PASSED')
