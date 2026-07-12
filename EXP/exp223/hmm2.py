"""
exp223: 公開NB "rogii-hmm-smoother-grandmaster" の HMM スムーサーを忠実移植。

厳密2次 HMM forward-backward over joint state (TVT位置, dip-rate)。
PF(exp160)と運動モデル(mom/persistence + GR emission)は同一だが、
粒子サンプリング→格子上の厳密marginalizationにした「PFの厳密・双方向版」。

_hmm2_fb / run_hmm2 / prefix_stats は公開NB(cell-4, cell-2)から逐語コピー。
唯一の差: マルチプロセス well並列と衝突しないよう numba スレッドは runner 側で 1 に固定。
"""
import numpy as np
from numba import njit, prange


def prefix_stats(hw, tw_tvt, tw_gr, tail_n=30):
    # Affine GR calibration a,b (gr_h ~ a*gr_tw + b), residual sigma, tail U-rate.
    kn = hw[hw["TVT_input"].notna()]
    kgr = kn["GR"].to_numpy(float)
    ktvt = kn["TVT_input"].to_numpy(float)
    tw_at_k = np.interp(ktvt, tw_tvt, tw_gr)
    v = np.isfinite(kgr) & np.isfinite(tw_at_k)
    if v.sum() >= 20 and np.std(tw_at_k[v]) > 1e-6:
        a, b = np.polyfit(tw_at_k[v], kgr[v], 1)
    else:
        a, b = 1.0, float(np.nanmean(kgr) - np.nanmean(tw_at_k)) if v.any() else 0.0
    res = kgr[v] - (a * tw_at_k[v] + b)
    sig = float(np.clip(1.4826 * np.median(np.abs(res - np.median(res))), 8.0, 60.0)) if v.sum() > 20 else 30.0
    # tail U-rate (dU/dMD) like the PF's ir
    tail = kn.tail(tail_n)
    dt = np.diff(tail["TVT_input"].values); dz = np.diff(tail["Z"].values); dm = np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    return float(a), float(b), sig, ir


@njit(cache=True, nogil=True, parallel=True)
def _hmm2_fb(em, dm, dz, sp, rates, sig_r, sig_p, start_p, start_sig,
             r0, r0_sig, lam, mom):
    T, P = em.shape
    R = len(rates)
    sr = rates[1] - rates[0]
    NEG = np.float32(-1e18)
    alpha = np.full((T, P, R), NEG, np.float32)

    # ---- init distribution over (p, r)
    prev = np.full((P, R), NEG, np.float32)
    for p in range(P):
        dpos = (p - start_p) * sp
        lp0 = -0.5 * (dpos / start_sig) ** 2
        if lp0 < -60.0:
            continue
        for r in range(R):
            dr = (rates[r] - r0) / r0_sig
            prev[p, r] = np.float32(lp0 - 0.5 * dr * dr)

    tmp = np.empty((P, R), np.float32)
    cur = np.empty((P, R), np.float32)

    for t in range(T):
        sgr = sig_r * np.sqrt(dm[t])
        v_r = (sgr / sr) ** 2               # rate diffusion variance in cells^2
        # OU rate kernel per source rate r
        lrk = np.empty((R, 3))
        for r in range(R):
            m_r = -(1.0 - mom) * rates[r] * dm[t] / sr   # mean move in cells
            pp = 0.5 * (v_r + m_r)
            pm = 0.5 * (v_r - m_r)
            if pp < 1e-12: pp = 1e-12
            if pm < 1e-12: pm = 1e-12
            tot = pp + pm
            if tot > 0.9:
                pp *= 0.9 / tot; pm *= 0.9 / tot
            lrk[r, 0] = np.log(pm); lrk[r, 1] = np.log(1.0 - pp - pm); lrk[r, 2] = np.log(pp)
        # step 1: mix rates
        for p in prange(P):
            for r2 in range(R):
                m2 = NEG
                k0 = r2 - 1 if r2 - 1 >= 0 else 0
                k1 = r2 + 1 if r2 + 1 <= R - 1 else R - 1
                for r in range(k0, k1 + 1):
                    v = prev[p, r] + lrk[r, r2 - r + 1]
                    if v > m2: m2 = v
                if m2 > NEG / 2:
                    ss = 0.0
                    for r in range(k0, k1 + 1):
                        ss += np.exp(prev[p, r] + lrk[r, r2 - r + 1] - m2)
                    tmp[p, r2] = np.float32(m2 + np.log(ss))
                else:
                    tmp[p, r2] = NEG
        # step 2: position shift conditioned on rate
        spe = sig_p if sig_p > 0.35 * sp else 0.35 * sp
        for r2 in range(R):
            mu = rates[r2] * dm[t] - dz[t]          # expected dTVT (ft)
            b0 = int(np.floor(mu / sp + 0.5))       # nearest cell shift
            lp = np.empty(5)
            for k in range(5):
                d = (b0 - 2 + k) * sp - mu
                lp[k] = -0.5 * (d / spe) ** 2
            mx = lp[0]
            for k in range(1, 5):
                if lp[k] > mx: mx = lp[k]
            s = 0.0
            for k in range(5): s += np.exp(lp[k] - mx)
            lz = mx + np.log(s)
            for k in range(5): lp[k] -= lz
            for p2 in prange(P):
                m2 = NEG
                for k in range(5):
                    p1 = p2 - (b0 - 2 + k)
                    if p1 < 0 or p1 >= P: continue
                    v = tmp[p1, r2] + lp[k]
                    if v > m2: m2 = v
                if m2 > NEG / 2:
                    ss = 0.0
                    for k in range(5):
                        p1 = p2 - (b0 - 2 + k)
                        if p1 < 0 or p1 >= P: continue
                        ss += np.exp(tmp[p1, r2] + lp[k] - m2)
                    cur[p2, r2] = np.float32(m2 + np.log(ss) + lam * em[t, p2])
                else:
                    cur[p2, r2] = NEG
        for p in range(P):
            for r in range(R):
                alpha[t, p, r] = cur[p, r]
                prev[p, r] = cur[p, r]

    # loglik
    mx = np.float32(NEG)
    for p in range(P):
        for r in range(R):
            if alpha[T - 1, p, r] > mx: mx = alpha[T - 1, p, r]
    ss = 0.0
    for p in range(P):
        for r in range(R):
            ss += np.exp(alpha[T - 1, p, r] - mx)
    loglik = float(mx) + np.log(ss)

    # ---- backward pass
    post_p = np.zeros((T, P))
    bnxt = np.zeros((P, R), np.float32)
    mx = NEG
    for p in range(P):
        for r in range(R):
            v = alpha[T - 1, p, r] + bnxt[p, r]
            if v > mx: mx = v
    ss = 0.0
    for p in range(P):
        acc = 0.0
        for r in range(R):
            acc += np.exp(alpha[T - 1, p, r] + bnxt[p, r] - mx)
        post_p[T - 1, p] = acc
        ss += acc
    for p in range(P):
        post_p[T - 1, p] /= ss

    bcur = np.empty((P, R), np.float32)
    btmp = np.empty((P, R), np.float32)
    for t in range(T - 1, 0, -1):
        sgr = sig_r * np.sqrt(dm[t])
        v_r = (sgr / sr) ** 2
        lrk = np.empty((R, 3))
        for r in range(R):
            m_r = -(1.0 - mom) * rates[r] * dm[t] / sr
            pp = 0.5 * (v_r + m_r)
            pm = 0.5 * (v_r - m_r)
            if pp < 1e-12: pp = 1e-12
            if pm < 1e-12: pm = 1e-12
            tot = pp + pm
            if tot > 0.9:
                pp *= 0.9 / tot; pm *= 0.9 / tot
            lrk[r, 0] = np.log(pm); lrk[r, 1] = np.log(1.0 - pp - pm); lrk[r, 2] = np.log(pp)
        spe = sig_p if sig_p > 0.35 * sp else 0.35 * sp
        for r2 in range(R):
            mu = rates[r2] * dm[t] - dz[t]
            b0 = int(np.floor(mu / sp + 0.5))
            lp = np.empty(5)
            for k in range(5):
                d = (b0 - 2 + k) * sp - mu
                lp[k] = -0.5 * (d / spe) ** 2
            mx = lp[0]
            for k in range(1, 5):
                if lp[k] > mx: mx = lp[k]
            s = 0.0
            for k in range(5): s += np.exp(lp[k] - mx)
            lz = mx + np.log(s)
            for k in range(5): lp[k] -= lz
            for p1 in prange(P):
                m2 = NEG
                for k in range(5):
                    p2 = p1 + (b0 - 2 + k)
                    if p2 < 0 or p2 >= P: continue
                    v = lp[k] + lam * em[t, p2] + bnxt[p2, r2]
                    if v > m2: m2 = v
                if m2 > NEG / 2:
                    ss = 0.0
                    for k in range(5):
                        p2 = p1 + (b0 - 2 + k)
                        if p2 < 0 or p2 >= P: continue
                        ss += np.exp(lp[k] + lam * em[t, p2] + bnxt[p2, r2] - m2)
                    btmp[p1, r2] = np.float32(m2 + np.log(ss))
                else:
                    btmp[p1, r2] = NEG
        for p in prange(P):
            for r in range(R):
                m2 = NEG
                k0 = r - 1 if r - 1 >= 0 else 0
                k1 = r + 1 if r + 1 <= R - 1 else R - 1
                for r2 in range(k0, k1 + 1):
                    v = lrk[r, r2 - r + 1] + btmp[p, r2]
                    if v > m2: m2 = v
                if m2 > NEG / 2:
                    ss = 0.0
                    for r2 in range(k0, k1 + 1):
                        ss += np.exp(lrk[r, r2 - r + 1] + btmp[p, r2] - m2)
                    bcur[p, r] = np.float32(m2 + np.log(ss))
                else:
                    bcur[p, r] = NEG
        mx = NEG
        for p in range(P):
            for r in range(R):
                v = alpha[t - 1, p, r] + bcur[p, r]
                if v > mx: mx = v
        ss = 0.0
        for p in range(P):
            acc = 0.0
            for r in range(R):
                acc += np.exp(alpha[t - 1, p, r] + bcur[p, r] - mx)
            post_p[t - 1, p] = acc
            ss += acc
        for p in range(P):
            post_p[t - 1, p] /= ss
        for p in range(P):
            for r in range(R):
                bnxt[p, r] = bcur[p, r]
    return post_p, loglik


def run_hmm2(hw, tw, step=0.5, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02,
             df=4.0, emission="gauss", lam=1.0, sigma_mode="std", start_sig=0.75,
             r0_sig=0.01, band_pad=100.0, mom=0.998, rate_center="zero", return_post=False):
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].ffill().bfill().to_numpy(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    out = hw["TVT_input"].to_numpy(float).copy()
    if len(ev) == 0:
        return dict(pred=out, loglik=0.0)

    a, b, gs_mad, ir = prefix_stats(hw, tw_tvt, tw_gr)
    if sigma_mode == "std":
        tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10., 60.))
        a_use, b_use = 1.0, 0.0
    else:
        gs = gs_mad
        a_use, b_use = a, b

    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"])
    gmin = max(tw_tvt.min() - 40.0, last_tvt - band_pad)
    gmax = min(tw_tvt.max() + 40.0, last_tvt + band_pad)
    grid = np.arange(gmin, gmax + step, step)
    gr_grid = a_use * np.interp(grid, tw_tvt, tw_gr) + b_use

    md = ev["MD"].to_numpy(float)
    z = ev["Z"].to_numpy(float)
    gr = hw["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(float)[ev.index]
    dm = np.maximum(np.diff(np.concatenate([[float(last["MD"])], md])), 1.0)
    dz = np.diff(np.concatenate([[float(last["Z"])], z]))

    zsc = (gr[:, None] - gr_grid[None, :]) / gs
    if emission == "t":
        em = (-0.5 * (df + 1.0) * np.log1p(zsc ** 2 / df)).astype(np.float32)
    else:
        em = (-0.5 * np.minimum(zsc ** 2, 600.0)).astype(np.float32)

    if rate_center == "zero":
        span = max(rate_span, abs(ir) + 0.04)
        rates = np.linspace(-span, span, n_rates)
    else:
        span = rate_span
        rates = ir + np.linspace(-span, span, n_rates)
    start_p = float((last_tvt - gmin) / step)

    post_p, loglik = _hmm2_fb(em, dm.astype(np.float64), dz.astype(np.float64), float(step),
                              rates.astype(np.float64), float(sig_r), float(sig_p),
                              start_p, float(start_sig), float(ir), float(r0_sig), float(lam), float(mom))
    mean = post_p @ grid
    var = post_p @ (grid ** 2) - mean ** 2
    std = np.sqrt(np.maximum(var, 0.0))
    out[ev.index] = mean
    res = dict(pred=out, std_eval=std, loglik=float(loglik), ev_index=ev.index.values,
               grid=grid, mean_eval=mean)
    if return_post:
        res["post"] = post_p
        res["md_eval"] = md
    return res
