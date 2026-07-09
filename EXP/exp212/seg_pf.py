"""
exp212 軸C 単独 = C_segment_pf。
SMC 粒子フィルタ + 事後平均 + Gaussian(=base と同一の推論クラス/尤度/readout)だが、
**状態/dynamics だけ**を per-row momentum から「区分線形セグメント」に変更:
  各粒子 = (pos, r=per-length dip, md_rem=セグメント残長)。
  境界(md_rem<=0)で r'~N(r, sig_r^2)(persistence)・新セグメント長~LogNormal(mu_L,sig_L)。
  境界間は pos += r*dm (一定 r=区分線形)。emission/resample/ensemble は base と同一。
→ 軌道多様体(区分線形 vs momentum RW)だけを分離。SMC degeneracy 失敗モードは共有。
"""
import math
import numpy as np
from numba import njit, prange
from pf_common import RP, RR, RESAMP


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
             lo, hi, N, seed, mu_L, sig_L, sig_r, out_pred):
    np.random.seed(int(seed))
    base = last_tvt + last_Z
    pos = base + 2.0 * np.random.standard_normal(N)
    r = ir + 0.01 * np.random.standard_normal(N)
    md_rem = np.empty(N)
    for j in range(N):
        md_rem[j] = math.exp(mu_L + sig_L * np.random.standard_normal())
    w = np.ones(N) / N
    n = len(md_v)
    prev_MD = last_MD
    log_lik = 0.0
    for i in range(n):
        dm = md_v[i] - prev_MD
        if dm < 1.0:
            dm = 1.0
        zi = z_v[i]
        gri = gr_v[i]
        ws = 0.0
        for j in range(N):
            md_rem[j] -= dm
            if md_rem[j] <= 0.0:                       # 新セグメント: dip 再抽選(persistence)
                r[j] = r[j] + sig_r * np.random.standard_normal()
                md_rem[j] = math.exp(mu_L + sig_L * np.random.standard_normal())
            pos[j] = pos[j] + r[j] * dm                # 区分線形前進(一定 r)
            tvt_j = pos[j] - zi
            if tvt_j < lo:
                tvt_j = lo
            elif tvt_j > hi:
                tvt_j = hi
            pos[j] = tvt_j + zi
            eg = _interp1(gg, tvt_j, vmin, step)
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
            rn = np.empty(N)
            remn = np.empty(N)
            rp = RP * np.random.standard_normal(N)
            rr = RR * np.random.standard_normal(N)
            for j in range(N):
                posn[j] = pos[idx[j]] + rp[j]
                rn[j] = r[idx[j]] + rr[j]
                remn[j] = md_rem[idx[j]]
            pos = posn
            r = rn
            md_rem = remn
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
         lo, hi, N, Sd, seeds, mu_L, sig_L, sig_r, preds):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once(md_v, z_v, gr_v, gg, vmin, step, gs, last_tvt, last_Z,
                           last_MD, ir, lo, hi, N, seeds[s], mu_L, sig_L, sig_r, preds[s])
    return liks


def run(S, n_seeds=128, n_particles=500, scale=5.0,
        mu_L=math.log(40.0), sig_L=0.6, sig_r=0.01):
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    vmin = float(tw_tvt[0]); vmax = float(tw_tvt[-1]); step = 0.1
    gg = np.interp(np.arange(vmin, vmax + step, step), tw_tvt, tw_gr).astype(np.float64)
    Sd, N, n = n_seeds, n_particles, len(md_v)
    preds = np.empty((Sd, n))
    seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64)
    liks = _ens(md_v, z_v, gr_v, gg, vmin, step, S["gs"], S["last_tvt"], S["last_Z"],
                S["last_MD"], S["ir"], S["lo"], S["hi"], N, Sd, seeds, mu_L, sig_L, sig_r, preds)
    w = np.exp((liks - liks.max()) / scale)
    w /= w.sum()
    return (w[:, None] * preds).sum(0)
