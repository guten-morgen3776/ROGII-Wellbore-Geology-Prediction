"""
exp200 エンジン: exp160 pf_numba.py(numba_grid, CPU最速7.46x)を土台に
  (1) gap-mask: skip[i]=1 の評価点で尤度更新(重み再重み付け+loglik加算)をスキップ(遷移のみ通過)
  (2) per-seed の preds(Sd,n)/liks(Sd,) を露出(アンサンブルseed選択の調査用)
を追加。skip 全0 の baseline は exp160 run_ens とビット一致(verify で確認)。

seed は exp160 同様 SeedSequence(12345) で良分散(連番相関バグ回避)。
"""
import numpy as np
from numba import njit, prange
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'exp160'))
from pf_common import MOM, VN, PN, RP, RR, RESAMP  # exp011同一ハイパラ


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
def _pf_once(md_v, z_v, gr_v, skip, tw_tvt, tw_gr, gg, vmin, step, use_grid,
             gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, out_pred):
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
        do_lik = (skip[i] == 0)
        ws = 0.0
        gri = gr_v[i]
        for j in range(N):
            tvt_j = pos[j] - zi
            if tvt_j < lo:
                tvt_j = lo
            elif tvt_j > hi:
                tvt_j = hi
            pos[j] = tvt_j + zi          # clip は常に適用(遷移の一部)
            if do_lik:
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
        if do_lik:
            log_lik += np.log(ws if ws > 1e-300 else 1e-300)
            if ws > 0.0:
                for j in range(N):
                    w[j] = w[j] / ws
            else:
                for j in range(N):
                    w[j] = 1.0 / N
        # ESS + resample は常に評価(skip 点では w 不変なので発散seedの状態はそのまま遷移)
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
def _ens(md_v, z_v, gr_v, skip, tw_tvt, tw_gr, gg, vmin, step, use_grid,
         gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, preds):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once(md_v, z_v, gr_v, skip, tw_tvt, tw_gr, gg, vmin, step, use_grid,
                           gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s], preds[s])
    return liks


def _build_grid(tw_tvt, tw_gr, step=0.1):
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


def run_full(S, skip=None, n_seeds=128, n_particles=500, scale=5.0, grid=True):
    """per-seed preds/liks/weights と blend を返す。skip=None なら baseline。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N, n = n_seeds, n_particles, len(md_v)
    if skip is None:
        skip = np.zeros(n, dtype=np.int8)
    else:
        skip = skip.astype(np.int8)
    if grid:
        gg, vmin, step = _build_grid(tw_tvt, tw_gr)
    else:
        gg, vmin, step = np.zeros(2), 0.0, 1.0
    preds = np.empty((Sd, n))
    seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64)
    liks = _ens(md_v, z_v, gr_v, skip, tw_tvt, tw_gr, gg, vmin, step, grid,
                S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                S["lo"], S["hi"], N, Sd, seeds, preds)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    blend = (weights[:, None] * preds).sum(0)
    return dict(blend=blend, preds=preds, liks=liks, weights=weights)


def run_ens(S, n_seeds=128, n_particles=500, scale=5.0, grid=True):
    """exp160 互換(blendのみ)。"""
    return run_full(S, None, n_seeds, n_particles, scale, grid)["blend"]


def build_skip(gr_raw_ev, gap_min):
    """元々GR欠損(NaN)かつ連続欠損長>=gap_min の点を skip=1。gap_min=None→全0。"""
    n = len(gr_raw_ev)
    skip = np.zeros(n, dtype=np.int8)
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
                skip[i:j] = 1
            i = j
        else:
            i += 1
    return skip
