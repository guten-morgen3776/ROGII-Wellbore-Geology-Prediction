"""
exp165 検証用 numpy ツイン = pf_engine.py(numba)の **数値ミラー**。
numba の `np.random.seed`/`standard_normal`/`uniform`/`randint` は numpy の **legacy 全域 MT**
(`np.random.seed` + `np.random.standard_normal` ...)と同系列なので、RNG draw 順を完全に揃えれば
numba 版と **ビット一致** するはず。これにより「numba が意図した数式を実装しているか」を可読な
numpy コードで照合する(parity gold standard)。grid 補間も _interp1 を toward-zero 切り捨てで厳密ミラー。
"""
import numpy as np

MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


def grid_interp(gg, v, vmin, step):
    """pf_engine._interp1 のベクトル化ミラー(int() = toward-zero 切り捨て、端は端値クランプ)。"""
    n = len(gg) - 1
    t = (v - vmin) / step
    i = t.astype(np.int64)                      # toward-zero (== C int())
    out = np.empty_like(v, dtype=np.float64)
    lo_m = i < 0
    hi_m = i >= n
    mid = ~(lo_m | hi_m)
    out[lo_m] = gg[0]
    out[hi_m] = gg[n]
    ii = i[mid]
    f = t[mid] - ii
    out[mid] = gg[ii] * (1.0 - f) + gg[ii + 1] * f
    return out


def run_pf(variant, S, seed, n_particles=500, init_spread=2.0, build=None, kde=None,
           VARIANTS=None):
    from pf_engine import VARIANTS as VMAP, _build_grid
    kernel, nu, prop, ref = VMAP[variant]
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    gg, vmin, step = (S["gg"], S["vmin"], S["step"]) if "gg" in S else _build_grid(S["tw_tvt"], S["tw_gr"])
    lo, hi = S["lo"], S["hi"]
    gs, last_tvt, last_Z, last_MD, ir = S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"]
    N = n_particles
    n = len(md_v)

    # build ref
    has_build = ref == 1 and build is not None and build.get("has_build", False)
    if has_build:
        ggb, vminb, stepb = build["ggb"], build["vminb"], build["stepb"]
        a0b, a1b = build["a0b"], build["a1b"]
        w_steps = build["w_steps"]
    else:
        w_steps = np.zeros(n)

    # kde proposal
    if prop == 1 and kde is not None:
        innov = kde["innov"].astype(np.float64); nb = len(innov)
        mom_kde = float(kde["mom"]); rlo = float(kde["rate_lo"]) - 0.05; rhi = float(kde["rate_hi"]) + 0.05

    np.random.seed(int(seed))
    pos = last_tvt + last_Z + init_spread * np.random.standard_normal(N)
    rate = ir + 0.01 * np.random.standard_normal(N)
    w = np.ones(N) / N
    res = np.empty(n)
    prev_MD = last_MD
    log_lik = 0.0
    for i in range(n):
        dm = max(md_v[i] - prev_MD, 1.0)
        if prop == 0:
            rate = MOM * rate + VN * np.random.standard_normal(N)
        else:
            idxs = np.random.randint(0, nb, N)
            rate = mom_kde * rate + innov[idxs]
            rate = np.clip(rate, rlo, rhi)
        pos = pos + rate * dm + PN * np.random.standard_normal(N)
        zi = z_v[i]
        tvt_p = np.clip(pos - zi, lo, hi)
        pos = tvt_p + zi
        eg = grid_interp(gg, tvt_p, vmin, step)
        if has_build and w_steps[i] > 0.0:
            cov = (tvt_p >= a0b) & (tvt_p <= a1b)
            egb = grid_interp(ggb, tvt_p, vminb, stepb)
            wi = w_steps[i]
            eg = np.where(cov, wi * egb + (1.0 - wi) * eg, eg)
        d = (gr_v[i] - eg) / gs
        if kernel == 0:
            lk = np.exp(-0.5 * np.minimum(d * d, 600.0))
        else:
            lk = (1.0 + d * d / nu) ** (-(nu + 1.0) / 2.0)
        lk = np.maximum(lk, 1e-300)
        ws_pre = float((w * lk).sum())
        log_lik += np.log(max(ws_pre, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w ** 2).sum() < RESAMP * N:
            cum = np.cumsum(w)
            u0 = np.random.uniform(0.0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * np.random.standard_normal(N)
            rate = rate[idx] + RR * np.random.standard_normal(N)
            w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - zi))
        prev_MD = md_v[i]
    return res, log_lik
