"""
exp212 MC-family engine — exp160 pf_numba(numba_grid)を忠実に拡張。GRID 補間(O(1))で
base が exp160 numba_grid=10.7248 を EXACT 再現(全変種 grid 共通=補間経路の交絡なし・高速)。
  - likelihood トグル: Gaussian(exp(-0.5*min(d^2,600))) / Cauchy(1/(1+d^2))  [scale=gs 共通, d=0で一致]
  - seed_root: RNG null floor 用(base_altseed)
  - run_ens_full → (preds[Sd,n], liks[Sd]); ensemble(mode): mean(lik加重 scale5) / argmax(across-seed MAP)
軸分解: base=Gaussian+mean / mc_cauchy=軸B / mc_argmax=A_lite(across-seed MAP, confound probe)
"""
import numpy as np
from numba import njit, prange
from pf_common import MOM, VN, PN, RP, RR, RESAMP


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
def _pf_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir,
             lo, hi, N, seed, use_cauchy, out_pred):
    np.random.seed(int(seed))
    base = last_tvt + last_Z
    pos = base + 2.0 * np.random.standard_normal(N)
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
        gri = gr_v[i]
        ws = 0.0
        for j in range(N):
            tvt_j = pos[j] - zi
            if tvt_j < lo:
                tvt_j = lo
            elif tvt_j > hi:
                tvt_j = hi
            pos[j] = tvt_j + zi
            eg = _interp1(gg, tvt_j, vmin, step)
            d = (gri - eg) / gs
            if use_cauchy == 1:
                lk = 1.0 / (1.0 + d * d)
            else:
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
def _ens(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z, last_MD, ir,
         lo, hi, N, Sd, seeds, use_cauchy, preds):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z,
                           last_MD, ir, lo, hi, N, seeds[s], use_cauchy, preds[s])
    return liks


def build_grid(tw_tvt, tw_gr, step=0.1):
    vmin = float(tw_tvt[0]); vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


def run_ens_full(S, n_seeds=128, n_particles=500, use_cauchy=0, seed_root=12345):
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    gg, vmin, step = build_grid(S["tw_tvt"], S["tw_gr"])
    Sd, N, n = n_seeds, n_particles, len(md_v)
    preds = np.empty((Sd, n))
    seeds = np.random.SeedSequence(seed_root).generate_state(Sd).astype(np.int64)
    liks = _ens(md_v, z_v, gr_v, gg, vmin, step, S["gs"], S["last_tvt"], S["last_Z"],
                S["last_MD"], S["ir"], S["lo"], S["hi"], N, Sd, seeds, use_cauchy, preds)
    return preds, liks


def ensemble(preds, liks, mode="mean", scale=5.0):
    if mode == "mean":
        w = np.exp((liks - liks.max()) / scale)
        w /= w.sum()
        return (w[:, None] * preds).sum(0)
    elif mode == "argmax":
        return preds[int(np.argmax(liks))]
    raise ValueError(mode)
