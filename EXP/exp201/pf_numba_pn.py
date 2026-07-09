"""
exp201: exp160 の numba_grid PF を「process noise スケール」を実行時ノブ化した版。

exp160/pf_numba.py と_数値的に同一_(RNG 呼び出しの順序・回数は不変)。唯一の違いは
状態遷移＋リサンプル・ラフニングのガウス雑音 (VN, PN, RP, RR) を引数で受け取る点。
  pn_mult=1.0 かつ base 定数 → exp160 numba_grid と bit 一致 (アンカー: full773 pooled=10.7248)。

「process noise スケール」の定義(この実験のノブ):
  VN … rate(dip 速度)遷移雑音   rate = MOM*rate + VN*randn
  PN … pos(構造位置)遷移雑音    pos  = pos + rate*dm + PN*randn
  RP … resample 時の pos ラフニング
  RR … resample 時の rate ラフニング
これら 4 つを単一係数 pn_mult で一律スケール = 「PF を stiff(pn_mult<1)/soft(>1) にする」。
  ※ init spread(2.0, 0.01)・MOM(momentum)・RESAMP(閾値) は雑音スケールでないため不変。

exp160 と同様、ノート内 njit は cache 不可だが .py 側は cache=True で可。
"""
import os
import sys
import numpy as np
from numba import njit, prange

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "exp160"))
from pf_common import MOM, VN, PN, RP, RR, RESAMP  # noqa: base 定数 (exp011=exp160 正準)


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
             gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, out_pred,
             mom, vn, pn, rp, rr, resamp):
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
        rate = mom * rate + vn * np.random.standard_normal(N)
        pos = pos + rate * dm + pn * np.random.standard_normal(N)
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
        if 1.0 / s2 < resamp * N:
            u0 = np.random.uniform(0.0, 1.0 / N)
            idx = _systematic(w, N, u0)
            posn = np.empty(N)
            raten = np.empty(N)
            rpj = rp * np.random.standard_normal(N)
            rrj = rr * np.random.standard_normal(N)
            for j in range(N):
                posn[j] = pos[idx[j]] + rpj[j]
                raten[j] = rate[idx[j]] + rrj[j]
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
         gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, preds,
         mom, vn, pn, rp, rr, resamp):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
                           gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s],
                           preds[s], mom, vn, pn, rp, rr, resamp)
    return liks


def _build_grid(tw_tvt, tw_gr, step=0.1):
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


def run_ens(S, n_seeds=128, n_particles=500, scale=5.0, grid=True,
            pn_mult=1.0, seed_root=12345):
    """process noise を pn_mult 倍した PF アンサンブル予測 (eval ゾーン全点)。

    pn_mult は VN, PN, RP, RR を一律スケール。pn_mult=1.0 で exp160 numba_grid と一致。
    seed_root を変えれば seed 系列も変えられる (既定は exp160 と同じ 12345 = seed 共通)。
    """
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N, n = n_seeds, n_particles, len(md_v)
    if grid:
        gg, vmin, step = _build_grid(tw_tvt, tw_gr)
    else:
        gg, vmin, step = np.zeros(2), 0.0, 1.0
    preds = np.empty((Sd, n))
    seeds = np.random.SeedSequence(seed_root).generate_state(Sd).astype(np.int64)
    liks = _ens(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, grid,
                S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                S["lo"], S["hi"], N, Sd, seeds, preds,
                MOM, VN * pn_mult, PN * pn_mult, RP * pn_mult, RR * pn_mult, RESAMP)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    return (weights[:, None] * preds).sum(0)
