"""
exp199: 「長い GR 欠損ギャップの区間では PF は観測から信号を得ていないのでは?」
の検証用エンジン。exp011 predict_min.py の run_particle_filter を**ビット忠実に複製**し、
唯一 gap_min パラメータを追加:

    gap_min=None  → 完全に predict_min.py と同一(baseline)
    gap_min=L     → 元々GR欠損(NaN)かつ連続欠損長≥L の評価点では
                    尤度更新(重み再重み付け)をスキップし、遷移(predict)のみで通過。
                    = その区間は「補間ランプに対する尤度」を一切使わない。

baseline と gap_min 版の出力差 = ギャップ区間の(補間)観測が予測に与える寄与。
差≈0 なら「ギャップ区間は信号ゼロ」= ユーザ仮説が正しい。

集計の正しさ: gap_min=None は predict_min と厳密一致するはず(verify で確認)。
"""
import numpy as np
import pandas as pd


def _gap_skip_mask(gr_raw_ev, gap_min):
    """評価ゾーンの生GR(NaN=欠損)から、尤度をスキップすべき点の bool を返す。
    元々NaN かつ 連続欠損ラン長 >= gap_min の点を True。gap_min=None なら全 False。"""
    n = len(gr_raw_ev)
    skip = np.zeros(n, dtype=bool)
    if gap_min is None:
        return skip
    isnan = np.isnan(gr_raw_ev)
    i = 0
    while i < n:
        if isnan[i]:
            j = i
            while j < n and isnan[j]:
                j += 1
            if (j - i) >= gap_min:
                skip[i:j] = True
            i = j
        else:
            i += 1
    return skip


def run_particle_filter(hw, tw, n_particles=500, seed=42, gap_min=None):
    """predict_min.run_particle_filter の忠実複製 + gap_min スキップ。
    return: (predictions_array, total_log_likelihood)"""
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
    pos  = ls + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w    = np.ones(N) / N

    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float)
    z_v  = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]
    gr_raw_ev = hw.loc[ev.index, 'GR'].values.astype(float)   # 生GR(NaN=欠損)
    skip = _gap_skip_mask(gr_raw_ev, gap_min)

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

        if not skip[i]:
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


def run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=128, scale=5.0, gap_min=None):
    """128-seed lik-weighted PF ensemble(predict_min 忠実 + gap_min)。"""
    preds = []
    liks  = []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s, gap_min=gap_min)
        preds.append(p)
        liks.append(ll)
    liks   = np.array(liks)
    liks_n = liks - liks.max()
    weights = np.exp(liks_n / scale)
    weights /= weights.sum()
    return (weights[:, None] * np.stack(preds, 0)).sum(0)
