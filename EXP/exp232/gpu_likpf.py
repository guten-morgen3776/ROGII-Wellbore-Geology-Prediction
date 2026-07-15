"""
exp232 — exp180 の CUDA PF(numba.cuda fused kernel)から likpf(4 scale)を取り出す薄いラッパ。

exp176 は likpf を exp160 正準PF(CPU numba grid, 128seed×500粒子, spread2.0)で作った。
本モジュールは **同じ likpf を exp180 の GPU カーネルで作る**。合成式は exp176
`pf_numba_diag.run_ens_multi` と **完全に同一**:

    W(scale) = softmax(liks / scale)            # liks = seed ごとの総 loglik
    likpf[scale] = Σ_s W(scale)[s] * preds[s]   # preds[s] = seed s の eval ゾーン予測(絶対TVT)

pf_cuda.run_ens_cuda(..., return_parts=True) が (ens_pred, preds[n_seeds,n], liks[n_seeds]) を
返すので、**カーネル/ホストコードを1行も複製せず** に multi-scale 化できる。

CPU(exp160) との差は exp180 が文書化した3点のみ:
  - RNG      : xoroshiro128p(GPU) vs Mersenne Twister(numba CPU)  ← exp186 で「CVシフトの主因」
  - 粒子数   : TPB=512(2の冪に丸め) vs 500
  - 精度     : prec="f32"(pos のみ f64) vs 全 f64
物理ハイパラ(MOM/VN/PN/RP/RR/RESAMP=pf_common, init_spread=2.0)と prep は 1ビットも変えていない。

per-well(batched でない)を使う理由: run_ens_cuda は井ごとに rng_seed=12345 から states を作る
= exp160 の `SeedSequence(12345)` per-well と同じ「井ごと同一 seed 集合」の決定的挙動。
batched 版は井ごとに別 substream になるため、exp176 との対応が per-well の方が素直。
速度も 384ms/well × 773 ≈ 5 分で十分(exp180 実測)。
"""
import numpy as np

import pf_cuda as PC

SCALES = (3.0, 5.0, 8.0, 12.0)
N_SEEDS = 128
DIAG_SCALE = 5.0


def likpf_from_parts(preds, liks, scales=SCALES):
    """exp176 pf_numba_diag.run_ens_multi の _W()/likpf と同一の合成。

    preds: (n_seeds, n) 各 seed の絶対TVT予測 / liks: (n_seeds,) 各 seed の総 loglik
    returns {float(scale): pred(n,)}
    """
    ln = liks - liks.max()
    out = {}
    for sc in scales:
        w = np.exp(ln / float(sc))
        w = w / w.sum()
        out[float(sc)] = (w[:, None] * preds).sum(0)
    return out


def run_likpf_cuda(S, n_seeds=N_SEEDS, scales=SCALES, prec="f32", rng_seed=12345):
    """1井分の likpf(4 scale, 絶対TVT)を GPU で計算。returns {scale: pred(n,)}"""
    _, preds, liks = PC.run_ens_cuda(S, n_seeds=n_seeds, scale=DIAG_SCALE, prec=prec,
                                     rng_seed=rng_seed, return_parts=True)
    return likpf_from_parts(np.asarray(preds, np.float64), np.asarray(liks, np.float64), scales)


def build_likpf_all(wells, prep_fn, n_seeds=N_SEEDS, scales=SCALES, prec="f32",
                    rng_seed=12345, log_every=50, logger=print):
    """773井分の likpf を GPU で計算。

    prep_fn(wid) -> S(dict) or None   (= exp160 pf_common.prep_well)
    returns {wid: {"md_since": (n,), "likpf": {scale: (n,)}, "last_tvt": float}}
    """
    import time
    t0 = time.time()
    out = {}
    for k, wid in enumerate(wells):
        S = prep_fn(wid)
        if S is None:
            continue
        lp = run_likpf_cuda(S, n_seeds=n_seeds, scales=scales, prec=prec, rng_seed=rng_seed)
        out[wid] = dict(
            md_since=(np.asarray(S["md_v"], np.float64) - float(S["last_MD"])),
            likpf={sc: v.astype(np.float32) for sc, v in lp.items()},
            last_tvt=float(S["last_tvt"]),
        )
        if log_every and (k + 1) % log_every == 0:
            el = time.time() - t0
            logger(f"[gpu-likpf] {k+1}/{len(wells)}  {el:.0f}s  "
                   f"({1000*el/(k+1):.0f} ms/well, ETA {el/(k+1)*(len(wells)-k-1):.0f}s)")
    logger(f"[gpu-likpf] done {len(out)}/{len(wells)} wells in {time.time()-t0:.0f}s")
    return out
