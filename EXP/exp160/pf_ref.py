"""
exp160 正準PF (reference) — exp011 run_particle_filter / run_pf_lik_ensemble と
**ビット一致**する numpy 実装。prep_well の dict を入力に取るだけで、
乱数の引き方・演算順序は exp011 と完全同一。

全高速化バリアントはこの run_ens の出力に対して
  max|pred_fast - pred_ref| < tol
を満たすこと(bit-exact 系)、もしくは pooled CV が一致すること(GPU float32 系)を検証する。
"""
import numpy as np
from pf_common import MOM, VN, PN, RP, RR, RESAMP


def run_pf_once(S, seed=42, n_particles=500):
    """単一 seed PF。exp011 run_particle_filter と同一。(res over eval, log_lik)。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    gs = S["gs"]
    lo, hi = S["lo"], S["hi"]
    N = n_particles
    rng = np.random.default_rng(seed)
    pos = (S["last_tvt"] + S["last_Z"]) + 2.0 * rng.standard_normal(N)
    rate = S["ir"] + 0.01 * rng.standard_normal(N)
    w = np.ones(N) / N

    n = len(md_v)
    res = np.empty(n)
    prev_MD = S["last_MD"]
    log_lik = 0.0
    for i in range(n):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d ** 2, 600.0))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        n_eff = 1.0 / (w ** 2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w)
            u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]
    return res, log_lik


def run_ens(S, n_seeds=128, n_particles=500, scale=5.0):
    """128-seed lik 重み付きアンサンブル。exp011 run_pf_lik_ensemble と同一。"""
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_pf_once(S, seed=s, n_particles=n_particles)
        preds.append(p)
        liks.append(ll)
    liks = np.array(liks)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    return (weights[:, None] * np.stack(preds, 0)).sum(0)
