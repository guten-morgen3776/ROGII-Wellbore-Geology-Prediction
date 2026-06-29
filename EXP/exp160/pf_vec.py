"""
変種1: seed-vectorized numpy PF。
128 seed を (Sd, N) の 2D 配列にまとめ、伝播・GR補間・尤度・重み更新を
全 seed 一括で行う。exp011 は seed を Python ループで 128 回回すが、ここでは
1 step あたり numpy 呼び出しが 128→1 に減る(特に np.interp が Sd*N を1回)。

2 モード:
  bitexact=True : 各 seed 専用 PCG64 ストリーム(default_rng(s))を維持し、
                  exp011 と全く同じ順序で乱数を引く → 出力ビット一致。
                  RNG は seed 毎呼び出しのままだが、重い per-particle 演算は一括化。
  bitexact=False: 単一 generator から (Sd,N) を一括ドロー → 乱数列は exp011 と異なるが
                  ハイパラ同一の等価 PF。RNG 呼び出しも 128→1 で更に高速。CV で同等性検証。
"""
import numpy as np
from pf_common import MOM, VN, PN, RP, RR, RESAMP


def _interp2d(x2d, xp, fp):
    """(Sd,N) を共有テーブル (xp,fp) で線形補間。flatten して 1回の np.interp。"""
    return np.interp(x2d.ravel(), xp, fp).reshape(x2d.shape)


def run_filter(S, n_seeds=128, n_particles=500, seed0=0, bitexact=True, seeds=None):
    """returns preds (Sd, n_eval), log_lik (Sd,).
    seeds: 各 seed の default_rng シード列(None なら range(seed0, seed0+Sd) = exp011 と同じ 0..127)。
           SeedSequence で良分散させた列を渡すと bitexact のまま別のアンサンブル実現になる。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    gs, lo, hi = S["gs"], S["lo"], S["hi"]
    Sd, N = n_seeds, n_particles
    n = len(md_v)
    base = S["last_tvt"] + S["last_Z"]
    ar = np.arange(N) / N
    if seeds is None:
        seeds = [seed0 + s for s in range(Sd)]

    if bitexact:
        rngs = [np.random.default_rng(int(seeds[s])) for s in range(Sd)]
        def randn():  # (Sd,N), per-seed stream order == exp011
            return np.stack([g.standard_normal(N) for g in rngs])
        pos = base + 2.0 * randn()
        rate = S["ir"] + 0.01 * randn()
    else:
        rng = np.random.default_rng(seed0)
        randn = lambda: rng.standard_normal((Sd, N))
        pos = base + 2.0 * randn()
        rate = S["ir"] + 0.01 * randn()

    w = np.ones((Sd, N)) / N
    preds = np.empty((Sd, n))
    log_lik = np.zeros(Sd)
    prev_MD = S["last_MD"]

    for i in range(n):
        dm = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * randn()
        pos = pos + rate * dm + PN * randn()
        tvt_p = np.clip(pos - z_v[i], lo, hi)
        pos = tvt_p + z_v[i]

        eg = _interp2d(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        lk = np.maximum(np.exp(-0.5 * np.minimum(d ** 2, 600.0)), 1e-300)
        avg_lk = (w * lk).sum(1)                                  # (Sd,)
        log_lik += np.log(np.maximum(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum(1, keepdims=True)
        w = np.where(ws > 0, w / ws, 1.0 / N)

        n_eff = 1.0 / (w ** 2).sum(1)                            # (Sd,)
        mask = n_eff < RESAMP * N
        if mask.any():
            if bitexact:
                for s in np.nonzero(mask)[0]:
                    cum = np.cumsum(w[s])
                    u0 = rngs[s].uniform(0, 1.0 / N)
                    idx = np.clip(np.searchsorted(cum, u0 + ar), 0, N - 1)
                    pos[s] = pos[s][idx] + RP * rngs[s].standard_normal(N)
                    rate[s] = rate[s][idx] + RR * rngs[s].standard_normal(N)
                    w[s] = 1.0 / N
            else:
                u0 = rng.uniform(0, 1.0 / N, size=Sd)
                pn = rng.standard_normal((Sd, N))
                rn = rng.standard_normal((Sd, N))
                for s in np.nonzero(mask)[0]:
                    cum = np.cumsum(w[s])
                    idx = np.clip(np.searchsorted(cum, u0[s] + ar), 0, N - 1)
                    pos[s] = pos[s][idx] + RP * pn[s]
                    rate[s] = rate[s][idx] + RR * rn[s]
                    w[s] = 1.0 / N

        preds[:, i] = (w * (pos - z_v[i])).sum(1)
        prev_MD = md_v[i]

    return preds, log_lik


def run_ens(S, n_seeds=128, n_particles=500, scale=5.0, bitexact=True, seeds=None):
    preds, liks = run_filter(S, n_seeds=n_seeds, n_particles=n_particles, bitexact=bitexact, seeds=seeds)
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    return (weights[:, None] * preds).sum(0)
