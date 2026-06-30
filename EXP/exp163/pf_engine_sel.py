"""
exp163 ablation 用の高速 PF エンジン = exp160/pf_numba.py の **完全コピー** に
`init_spread` 引数を追加しただけ(selector の spread3=3.0 に合わせるため。exp160 は無改変)。

- アルゴリズムは exp160 numba_grid と同一(MOM/VN/PN/RP/RR/RESAMP, gaussian尤度, systematic resample)。
- run_store: 全 seed の個別予測(Sd,n) と個別 log-lik(Sd,) を返す(scale は事後に combine で適用)。
"""
import numpy as np
from numba import njit, prange

# exp011/exp160 と同一ハイパラ
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


@njit(cache=True, fastmath=False)
def _interp1(gg, v, vmin, step):
    n = len(gg) - 1
    t = (v - vmin) / step
    i = int(t)
    if i < 0:
        return gg[0]
    if i >= n:
        return gg[n]
    f = t - i
    return gg[i] * (1.0 - f) + gg[i + 1] * f


@njit(cache=True, fastmath=False)
def _systematic(w, N, u0):
    idx = np.empty(N, np.int64)
    ci = 0
    cums = np.cumsum(w)
    for j in range(N):
        u = u0 + j / N
        while ci < N - 1 and cums[ci] < u:
            ci += 1
        idx[j] = ci
    return idx


@njit(cache=True, fastmath=False)
def _pf_once(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
             gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, init_spread, out_pred):
    np.random.seed(int(seed))
    base = last_tvt + last_Z
    pos = base + init_spread * np.random.standard_normal(N)
    rate = ir + 0.01 * np.random.standard_normal(N)
    w = np.ones(N) / N
    n = len(md_v)
    prev_MD = last_MD
    log_lik = 0.0
    for i in range(n):
        dm = md_v[i] - prev_MD
        if dm < 1.0:
            dm = 1.0
        rate = MOM * rate + VN * np.random.standard_normal(N)
        pos = pos + rate * dm + PN * np.random.standard_normal(N)
        zi = z_v[i]
        ws = 0.0
        gri = gr_v[i]
        for j in range(N):
            tvt_j = pos[j] - zi
            if tvt_j < lo:
                tvt_j = lo
            elif tvt_j > hi:
                tvt_j = hi
            pos[j] = tvt_j + zi
            if use_grid:
                eg = _interp1(gg, tvt_j, vmin, step)
            else:
                eg = np.interp(tvt_j, tw_tvt, tw_gr)
            d = (gri - eg) / gs
            dd = d * d
            if dd > 600.0:
                dd = 600.0
            lk = np.exp(-0.5 * dd)
            if lk < 1e-300:
                lk = 1e-300
            w[j] = w[j] * lk
            ws += w[j]
        log_lik += np.log(ws if ws > 1e-300 else 1e-300)
        if ws > 0.0:
            for j in range(N):
                w[j] = w[j] / ws
        else:
            for j in range(N):
                w[j] = 1.0 / N
        s2 = 0.0
        for j in range(N):
            s2 += w[j] * w[j]
        if 1.0 / s2 < RESAMP * N:
            u0 = np.random.uniform(0.0, 1.0 / N)
            idx = _systematic(w, N, u0)
            posn = np.empty(N)
            raten = np.empty(N)
            rp = RP * np.random.standard_normal(N)
            rr = RR * np.random.standard_normal(N)
            for j in range(N):
                posn[j] = pos[idx[j]] + rp[j]
                raten[j] = rate[idx[j]] + rr[j]
            pos = posn
            rate = raten
            for j in range(N):
                w[j] = 1.0 / N
        tv = 0.0
        for j in range(N):
            tv += w[j] * (pos[j] - zi)
        out_pred[i] = tv
        prev_MD = md_v[i]
    return log_lik


@njit(parallel=True, cache=True, fastmath=False)
def _ens(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
         gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, init_spread, preds):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
                           gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s],
                           init_spread, preds[s])
    return liks


def _build_grid(tw_tvt, tw_gr, step=0.1):
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


def run_store(S, n_seeds=128, n_particles=500, init_spread=3.0, entropy=12345):
    """全 seed の個別予測(Sd,n) と log-lik(Sd,) を返す(grid=True)。scale は呼び出し側で combine。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N = n_seeds, n_particles
    gg, vmin, step = _build_grid(tw_tvt, tw_gr)
    preds = np.empty((Sd, len(md_v)))
    seeds = np.random.SeedSequence(entropy).generate_state(Sd).astype(np.int64)
    liks = _ens(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, True,
                S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                S["lo"], S["hi"], N, Sd, seeds, float(init_spread), preds)
    return preds, liks
