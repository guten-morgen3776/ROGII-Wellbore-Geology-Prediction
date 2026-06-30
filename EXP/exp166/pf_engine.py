"""
exp165 統一 PF エンジン = exp160/pf_numba.py(numba_grid)を **完全に内包**し、
3つの「軸」をフラグで切替えられるよう拡張しただけ。base パス(全フラグ既定)は
exp160 pf_numba.run_ens と **ビット一致**(同一 RNG 系列・同一 grid 補間)するよう設計。

切替え軸(これ以外は exp011/exp160 と同一: MOM/VN/PN/RP/RR/RESAMP・systematic resample・lik集約):
  1. likelihood kernel   : kernel=0 gaussian `exp(-0.5*min(d^2,600))` (base)
                           kernel=1 Student-t `(1+d^2/nu)^(-(nu+1)/2)`   (exp159 t8: nu=8)
  2. likelihood reference: ref=0 typewell grid (base)
                           ref=1 combined  `eg = w*GR_build(tvt)+(1-w)*GR_tw(tvt)`  (exp132 ramp)
                             build grid が覆う [a0,a1] かつ per-eval-point 重み w_steps[i]>0 のときだけ blend
  3. proposal(dip)       : prop=0 gaussian-momentum `rate = MOM*rate + VN*N(0,1)` (base)
                           prop=1 KDE-bank          `rate = mom*rate + innov[rand]`, clip[rate_lo-.05,rate_hi+.05] (exp149 kde_heavy)

base パス(kernel=0, ref=0, prop=0, init_spread=2.0)は exp160 pf_numba と RNG draw 順まで一致。
各変種は base と **同一 seed 集合**(SeedSequence(12345))で走らせるので per-seed でも paired。
"""
import numpy as np
from numba import njit, prange

# exp011/exp160 と同一ハイパラ
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


@njit(cache=True, fastmath=False)
def _interp1(gg, v, vmin, step):
    """等間隔グリッド gg(vmin から step刻み)を O(1) 線形補間。範囲外は端値(np.interp と同挙動)。"""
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
def _pf_once(md_v, z_v, gr_v,
             gg, vmin, step,                                  # typewell grid
             ggb, vminb, stepb, a0b, a1b, has_build, w_steps,  # build grid + ramp (ref=1)
             kernel, nu,                                       # likelihood kernel
             prop, innov, mom_kde, rlo, rhi,                   # proposal
             gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seed, init_spread, out_pred):
    np.random.seed(int(seed))
    base = last_tvt + last_Z
    pos = base + init_spread * np.random.standard_normal(N)
    rate = ir + 0.01 * np.random.standard_normal(N)
    w = np.ones(N) / N
    n = len(md_v)
    prev_MD = last_MD
    log_lik = 0.0
    nb = len(innov)
    for i in range(n):
        dm = md_v[i] - prev_MD
        if dm < 1.0:
            dm = 1.0
        # ---- proposal (dip rate) ----
        if prop == 0:                                          # base: gaussian momentum
            rate = MOM * rate + VN * np.random.standard_normal(N)
        else:                                                  # exp149: KDE-bank innovation + dip cap
            idxs = np.random.randint(0, nb, N)
            for j in range(N):
                rj = mom_kde * rate[j] + innov[idxs[j]]
                if rj < rlo:
                    rj = rlo
                elif rj > rhi:
                    rj = rhi
                rate[j] = rj
        pos = pos + rate * dm + PN * np.random.standard_normal(N)
        zi = z_v[i]
        gri = gr_v[i]
        wi = w_steps[i]
        ws = 0.0
        for j in range(N):
            tvt_j = pos[j] - zi
            if tvt_j < lo:
                tvt_j = lo
            elif tvt_j > hi:
                tvt_j = hi
            pos[j] = tvt_j + zi
            eg = _interp1(gg, tvt_j, vmin, step)
            if has_build and wi > 0.0 and tvt_j >= a0b and tvt_j <= a1b:
                egb = _interp1(ggb, tvt_j, vminb, stepb)
                eg = wi * egb + (1.0 - wi) * eg
            d = (gri - eg) / gs
            if kernel == 0:                                    # gaussian
                dd = d * d
                if dd > 600.0:
                    dd = 600.0
                lk = np.exp(-0.5 * dd)
            else:                                              # Student-t
                lk = (1.0 + d * d / nu) ** (-(nu + 1.0) / 2.0)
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
def _ens(md_v, z_v, gr_v, gg, vmin, step,
         ggb, vminb, stepb, a0b, a1b, has_build, w_steps,
         kernel, nu, prop, innov, mom_kde, rlo, rhi,
         gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, Sd, seeds, init_spread, preds):
    liks = np.empty(Sd)
    for s in prange(Sd):
        liks[s] = _pf_once(md_v, z_v, gr_v, gg, vmin, step,
                           ggb, vminb, stepb, a0b, a1b, has_build, w_steps,
                           kernel, nu, prop, innov, mom_kde, rlo, rhi,
                           gs, last_tvt, last_Z, last_MD, ir, lo, hi, N, seeds[s],
                           init_spread, preds[s])
    return liks


def _build_grid(tvt, gr, step=0.1):
    vmin = float(tvt[0])
    vmax = float(tvt[-1])
    xs = np.arange(vmin, vmax + step, step)
    gg = np.interp(xs, tvt, gr).astype(np.float64)
    return gg, vmin, step


# variant 名 -> (kernel, nu, prop, ref)
VARIANTS = {
    'base':     (0, 8.0, 0, 0),   # exp160 numba_grid base
    't8':       (1, 8.0, 0, 0),   # exp159 Student-t nu=8
    'combined': (0, 8.0, 0, 1),   # exp132 ramp (own-build x typewell)
    'kde':      (0, 8.0, 1, 0),   # exp149 kde_heavy (gaussian kernel, KDE proposal)
}


def run_store(S, variant, seeds, n_particles=500, init_spread=2.0, build=None, kde=None):
    """variant の全 seed 個別予測(Sd,n)と log-lik(Sd,)を返す。seeds は事前生成した seed 配列。

    build: ref=1 用 dict(ggb,vminb,stepb,a0b,a1b) または None
    kde  : prop=1 用 dict(innov,mom,rate_lo,rate_hi) または None
    """
    kernel, nu, prop, ref = VARIANTS[variant]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    if "gg" in S:
        gg, vmin, step = S["gg"], S["vmin"], S["step"]
    else:
        gg, vmin, step = _build_grid(S["tw_tvt"], S["tw_gr"])
    Sd, N, n = len(seeds), n_particles, len(md_v)

    # build reference (ref=1)
    if ref == 1 and build is not None and build.get("has_build", False):
        ggb, vminb, stepb = build["ggb"], build["vminb"], build["stepb"]
        a0b, a1b, has_build = build["a0b"], build["a1b"], True
        w_steps = build["w_steps"]
    else:
        ggb, vminb, stepb = np.zeros(2), 0.0, 1.0
        a0b, a1b, has_build = 0.0, -1.0, False
        w_steps = np.zeros(n)

    # KDE proposal (prop=1)
    if prop == 1 and kde is not None:
        innov = kde["innov"].astype(np.float64)
        mom_kde = float(kde["mom"]); rlo = float(kde["rate_lo"]) - 0.05; rhi = float(kde["rate_hi"]) + 0.05
    else:
        innov = np.zeros(1); mom_kde = MOM; rlo = -1e9; rhi = 1e9

    preds = np.empty((Sd, n))
    liks = _ens(md_v, z_v, gr_v, gg, vmin, step,
                ggb, vminb, stepb, float(a0b), float(a1b), has_build, w_steps,
                int(kernel), float(nu), int(prop), innov, mom_kde, rlo, rhi,
                S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
                S["lo"], S["hi"], N, Sd, seeds, float(init_spread), preds)
    return preds, liks


def combine(preds, liks, scale=5.0):
    """lik 加重 seed アンサンブル(deploy と同一 softmax)。"""
    lk = liks - liks.max()
    w = np.exp(lk / float(scale))
    w /= w.sum()
    return w @ preds
