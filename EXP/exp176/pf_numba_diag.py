"""
exp176 — exp160 の numba_grid PF に per-step 診断出力(std/neff/avg_lik)を追加した版。

目的: likpf(4スケール予測)と PF診断(disagree/width/neff/loglik) を **1回の PF 実行**から取り出す。

厳守事項:
  - カーネル `_pf_once_diag` の **RNG 呼び出し順は exp160 `_pf_once` と厳密に同一**
    (init: pos=base+2*randn, rate=ir+0.01*randn / step: rate更新 randn, pos更新 randn,
     resample時: uniform, RP*randn, RR*randn)。診断量(std/neff/lik)は RNG を一切消費しないので、
     preds/liks は exp160 `run_ens` と bit 一致する(parity_test.py で確認)。
  - 診断の定義は exp144 `augment_feats.pf_run_ensemble` と一致:
     lik_s[i]   = avg_lk = ws (正規化前の w_prev*lk の和)
     std_s[i]   = 正規化後(post-lik, pre-resample)の w による tvt_now の加重標準偏差
     neff_s[i]  = 1/sum(w^2)  (同上の点)
     pred_s[i]  = resample 後の (w*(pos-z)).sum()  [exp160 out_pred と同一]
  - seed 集約は softmax(liks/scale)。likpf は scale∈{3,5,8,12}、診断は scale=5(exp144 と同一)。

exp160 からの流用: _interp1 / _systematic / _build_grid / prep_well(pf_common) / MOM..RESAMP。
"""
import numpy as np
from numba import njit, prange
import sys, os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "EXP" / "exp160"))
from pf_common import MOM, VN, PN, RP, RR, RESAMP  # noqa: E402  (exp011 と同一ハイパラ)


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
def _pf_once_diag(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
                  gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed,
                  out_pred, out_std, out_neff, out_lik):
    """exp160 _pf_once に out_std/out_neff/out_lik の per-step 出力を追加(RNG順は不変)。"""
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
        # avg_lk = ws (w_prev は正規化済 → ws = sum_j w_prev[j]*lk[j])
        out_lik[i] = ws if ws > 1e-300 else 1e-300
        log_lik += np.log(ws if ws > 1e-300 else 1e-300)
        if ws > 0.0:
            for j in range(N):
                w[j] = w[j] / ws
        else:
            for j in range(N):
                w[j] = 1.0 / N
        # --- 診断: 正規化後・resample前 の w/pos で std, neff を計算(exp144 と同一) ---
        m = 0.0
        for j in range(N):
            m += w[j] * (pos[j] - zi)
        v2 = 0.0
        s2 = 0.0
        for j in range(N):
            tvt_now = pos[j] - zi
            diff = tvt_now - m
            v2 += w[j] * diff * diff
            s2 += w[j] * w[j]
        out_std[i] = np.sqrt(v2 if v2 > 0.0 else 0.0)
        out_neff[i] = 1.0 / s2 if s2 > 0.0 else float(N)
        # ESS resample(exp160 と同一; neff = 1/s2)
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
def _ens_diag(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
              gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds,
              preds, stds, neffs, liks_step):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once_diag(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
                                gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s],
                                preds[s], stds[s], neffs[s], liks_step[s])
    return liks


def _build_grid(tw_tvt, tw_gr, step=0.1):
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


def run_ens_multi(S, n_seeds=128, n_particles=500, scales=(3.0, 5.0, 8.0, 12.0),
                  diag_scale=5.0, grid=True, seed_seq=12345):
    """1回のPF実行から likpf(各scale) と 診断(diag_scaleで集約) を返す。

    returns dict:
      likpf: {scale: pred[n]}          # softmax(liks/scale) で seed 集約した ens 予測
      ens_pred: pred[n]                # diag_scale での ens 予測(C較正の基準)
      disagree/width/neff/loglik: [n]  # diag_scale で seed 集約した診断
    """
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N, n = n_seeds, n_particles, len(md_v)
    if grid:
        gg, vmin, step = _build_grid(tw_tvt, tw_gr)
    else:
        gg, vmin, step = np.zeros(2), 0.0, 1.0
    preds = np.empty((Sd, n))
    stds = np.empty((Sd, n))
    neffs = np.empty((Sd, n))
    liks_step = np.empty((Sd, n))
    # exp160 と同一: numpy SeedSequence で良分散 seed を供給(numba MT の連番相関回避)
    seeds = np.random.SeedSequence(seed_seq).generate_state(Sd).astype(np.int64)
    liks = _ens_diag(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, grid,
                     S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                     S["lo"], S["hi"], N, Sd, seeds, preds, stds, neffs, liks_step)

    def _W(scale):
        wq = np.exp((liks - liks.max()) / scale)
        return wq / wq.sum()

    likpf = {}
    for sc in scales:
        W = _W(sc)
        likpf[float(sc)] = (W[:, None] * preds).sum(0)

    Wd = _W(diag_scale)
    ens_pred = (Wd[:, None] * preds).sum(0)
    disagree = np.sqrt(np.maximum((Wd[:, None] * (preds - ens_pred[None, :]) ** 2).sum(0), 0.0))
    width = (Wd[:, None] * stds).sum(0)
    neff = (Wd[:, None] * neffs).sum(0)
    loglik = (Wd[:, None] * np.log(np.maximum(liks_step, 1e-300))).sum(0)
    return dict(likpf=likpf, ens_pred=ens_pred,
                disagree=disagree, width=width, neff=neff, loglik=loglik)


def run_ens(S, n_seeds=128, n_particles=500, scale=5.0, grid=False, seed_seq=12345):
    """exp160 run_ens と同じ返り値(単一scaleの ens 予測)。parity 検証用。"""
    r = run_ens_multi(S, n_seeds=n_seeds, n_particles=n_particles,
                      scales=(scale,), diag_scale=scale, grid=grid, seed_seq=seed_seq)
    return r["likpf"][float(scale)]
