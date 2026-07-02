"""
exp173 Plan A: exp160 numba_grid PF に「GR非依存の大域事前(level prior)」を重み乗算で追加。

- ベースは EXP/exp160/pf_numba.py と完全同一(同ハイパラ・同 RNG 系列・同 systematic resample)。
- 追加は per-step 重み更新に **level prior** 一項のみ:
    e = |tvt_j - anchor|,  ae = e - M(margin)
    ae>0 のとき  plk = exp(-0.5*(ae/S)^2)   を w[j] に乗算
  anchor = last_tvt(PS時点TVT = flat-TVT 持続性)。M以内は無罰(=易井/dip井を壊さない soft-bound)、
  M超過で持続性へ引き戻す ⇒ [[exp171]] E帯 impotent drift(良い事前を捨てる漂流)を的に。
- **bit-parity**: prior_on==0 のとき重み式は基線の `w[j]=w[j]*lk` を厳密実行(plk を一切触らない)
  ⇒ RNG 消費・resample 判定・出力すべて exp160 とビット一致。

注意(CLAUDE.md): .py 側なので @njit(cache=True) は可(no-locator は .ipynb セルのみ)。
"""
import numpy as np
from numba import njit, prange
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp160"))
from pf_common import MOM, VN, PN, RP, RR, RESAMP  # noqa: E402  (exp160 と同一ハイパラ)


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
             prior_on, pM, pS):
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
            # --- level prior(GR非依存): prior_on==0 では一切触らず基線とビット一致 ---
            if prior_on == 1:
                e = tvt_j - last_tvt
                if e < 0.0:
                    e = -e
                ae = e - pM
                if ae > 0.0:
                    q = ae / pS
                    dq = q * q
                    if dq > 600.0:
                        dq = 600.0
                    plk = np.exp(-0.5 * dq)
                    if plk < 1e-300:
                        plk = 1e-300
                    w[j] = w[j] * plk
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
         gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, preds,
         prior_on, pM, pS):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, use_grid,
                           gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s], preds[s],
                           prior_on, pM, pS)
    return liks


def _build_grid(tw_tvt, tw_gr, step=0.1):
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tw_tvt, tw_gr).astype(np.float64)
    return gg, vmin, step


def _run_raw(S, n_seeds, n_particles, grid, prior_on, pM, pS):
    """内部: per-seed preds(Sd,n) と lik を返す(重み集約前)。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    Sd, N, n = n_seeds, n_particles, len(md_v)
    if grid:
        gg, vmin, step = _build_grid(tw_tvt, tw_gr)
    else:
        gg, vmin, step = np.zeros(2), 0.0, 1.0
    preds = np.empty((Sd, n))
    seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64)
    po = np.int64(1 if prior_on else 0)
    liks = _ens(md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, grid,
                S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                S["lo"], S["hi"], N, Sd, seeds, preds,
                po, float(pM), float(pS))
    return preds, liks


def run_ens(S, n_seeds=128, n_particles=500, scale=5.0, grid=True,
            prior_on=False, pM=0.0, pS=1.0):
    """prior_on=False で exp160 numba_grid とビット一致。True で level prior 有効。"""
    preds, liks = _run_raw(S, n_seeds, n_particles, grid, prior_on, pM, pS)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    return (weights[:, None] * preds).sum(0)


def run_ens_diag(S, n_seeds=128, n_particles=500, scale=5.0, grid=True,
                 prior_on=False, pM=0.0, pS=1.0):
    """pred に加え、legal な発散信号 seed_disagreement(=各点でのseed間std を eval点平均)を返す。
       ゲート(易井=収束=低disagreement / 漂流井=高disagreement)に使う。true 不使用。"""
    preds, liks = _run_raw(S, n_seeds, n_particles, grid, prior_on, pM, pS)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    pred = (weights[:, None] * preds).sum(0)
    seed_disagree = float(preds.std(axis=0).mean())      # 非加重 seed 間ばらつき
    return pred, seed_disagree
