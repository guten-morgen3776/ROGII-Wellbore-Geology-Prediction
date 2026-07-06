"""
CUDASIM でカーネル論理を検証(ローカル Mac に実 CUDA が無いため)。

  NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 python test_cudasim.py

3本:
  A) systematic-resample の scan+二分探索 が numpy searchsorted(cumsum) と一致(GPU 固有の新規ロジック)
  B) block_sum が numpy 和と一致
  C) full pf_kernel を実 well(小 TPB)で回して finite / sane を確認(index/race/shared の smoke)
"""
import os
import sys
import math
import numpy as np

assert os.environ.get("NUMBA_ENABLE_CUDASIM") == "1", "run with NUMBA_ENABLE_CUDASIM=1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pf_cuda as P
from numba import cuda, float32

TPB = P.TPB
print(f"[cfg] CUDASIM TPB={TPB}")


# ---- A) scan + binsearch resample ------------------------------------------
@cuda.jit
def _resample_kernel(w_in, u0_in, idx_out):
    s = cuda.blockIdx.x
    j = cuda.threadIdx.x
    buf = cuda.shared.array(TPB, dtype=float32)
    buf[j] = w_in[s, j]
    cuda.syncthreads()
    dstep = 1
    while dstep < TPB:
        if j >= dstep:
            t = buf[j - dstep]
        else:
            t = 0.0
        cuda.syncthreads()
        buf[j] += t
        cuda.syncthreads()
        dstep *= 2
    u = u0_in[s] + float32(j) / TPB
    lo_i = 0
    hi_i = TPB - 1
    while lo_i < hi_i:
        mid = (lo_i + hi_i) // 2
        if buf[mid] < u:
            lo_i = mid + 1
        else:
            hi_i = mid
    idx_out[s, j] = lo_i


def test_resample():
    rng = np.random.default_rng(0)
    B = 3
    w = rng.random((B, TPB)).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    u0 = (rng.random(B) / TPB).astype(np.float32)
    idx = np.zeros((B, TPB), np.int64)
    _resample_kernel[B, TPB](w, u0, idx)
    ok = True
    for s in range(B):
        cum = np.cumsum(w[s].astype(np.float64))
        u = u0[s] + np.arange(TPB) / TPB
        ref = np.clip(np.searchsorted(cum, u, side="left"), 0, TPB - 1)
        # fp32 scan vs fp64 cumsum で境界が ±1 ずれる粒子は許容(祖先が隣で数値挙動同等)
        diff = np.abs(idx[s] - ref)
        mism = int((diff > 1).sum())
        exact = int((diff == 0).sum())
        print(f"  [A] block {s}: exact={exact}/{TPB} |Δ|>1={mism}")
        if mism > 0:
            ok = False
    print(f"[A] scan+binsearch == searchsorted : {'PASS' if ok else 'FAIL'}")
    return ok


# ---- B) block_sum ----------------------------------------------------------
@cuda.jit
def _sum_kernel(v_in, out):
    s = cuda.blockIdx.x
    j = cuda.threadIdx.x
    buf = cuda.shared.array(TPB, dtype=float32)
    r = P._block_sum(v_in[s, j], buf)
    if j == 0:
        out[s] = r


def test_blocksum():
    rng = np.random.default_rng(1)
    B = 4
    v = rng.standard_normal((B, TPB)).astype(np.float32)
    out = np.zeros(B, np.float32)
    _sum_kernel[B, TPB](v, out)
    ref = v.astype(np.float64).sum(1)
    err = np.abs(out.astype(np.float64) - ref).max()
    print(f"[B] block_sum max|Δ| vs numpy = {err:.3e} : {'PASS' if err < 1e-2 else 'FAIL'}")
    return err < 1e-2


# ---- C) full pf_kernel smoke on a real well --------------------------------
def test_full_well():
    from pf_common import prep_well, list_train_wells
    wid = list_train_wells()[0]
    S = prep_well(wid)
    if S is None:
        print("[C] SKIP (no eval zone)")
        return True
    # tiny: few eval steps, few seeds (CUDASIM は遅い)
    S = dict(S)
    k = min(12, len(S["md_v"]))
    for key in ("md_v", "z_v", "gr_v", "true"):
        if S[key] is not None:
            S[key] = S[key][:k]
    for prec in ("f64", "f32"):
        out, preds, liks = P.run_ens_cuda(S, n_seeds=2, prec=prec, return_parts=True)
        finite = np.isfinite(out).all() and np.isfinite(liks).all()
        # eval ゾーンは TVT≈一定 → base_tvt 近傍にいるはず
        near = np.abs(out - S["last_tvt"]).max()
        print(f"  [C] {prec}: out finite={finite} n={len(out)} max|out-last_tvt|={near:.2f} "
              f"liks={np.round(liks,2)}")
        if not finite:
            print(f"[C] FAIL ({prec} not finite)")
            return False
    print("[C] full pf_kernel smoke : PASS")
    return True


if __name__ == "__main__":
    print("=" * 60)
    a = test_resample()
    b = test_blocksum()
    c = test_full_well()
    print("=" * 60)
    print("ALL:", "PASS" if (a and b and c) else "FAIL")
    sys.exit(0 if (a and b and c) else 1)
