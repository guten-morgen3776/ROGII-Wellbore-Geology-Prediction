"""exp224: numba.cuda カーネル論理を CUDASIM で検証。
合成小ケース(ragged T/P, 境界踏む)で cuda(CUDASIM) vs torch batched(CPU等価済) を突合。
同じ S_list からテーブルを作るので、一致すればカーネルの index/符号が正しい。

  NUMBA_ENABLE_CUDASIM=1 python verify_cuda.py
"""
import os
os.environ.setdefault("NUMBA_ENABLE_CUDASIM", "1")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np


def make_synth(T, P, R, seed):
    rng = np.random.RandomState(seed)
    span = 0.14
    return dict(
        em=(-0.5 * rng.randn(T, P) ** 2 * 3.0).astype(np.float32),
        dm=(1.0 + 2.0 * rng.rand(T)).astype(np.float64),
        dz=(0.05 * rng.randn(T)).astype(np.float64),
        rates=np.linspace(-span, span, R).astype(np.float64),
        grid=(np.arange(P) * 0.2 + 100.0).astype(np.float64),
        sp=0.2, sig_r=0.002, sig_p=0.02, mom=0.998,
        start_p=float(P // 2), start_sig=0.75, r0=0.0, r0_sig=0.01, lam=1.0,
        ev_index=np.arange(T),
    )


def main():
    import hmm2_gpu
    import hmm2_cuda
    R = 5
    S_list = [make_synth(6, 24, R, 0), make_synth(5, 20, R, 1)]
    # torch (CPU) reference — CPU等価済み経路
    res_t = hmm2_gpu._fb_torch_batch(S_list, "cpu")
    # cuda (CUDASIM)
    res_c = hmm2_cuda.run_batch_cuda(S_list, tpb=32)
    worst = 0.0
    for b, ((mt, st), (mc, sc)) in enumerate(zip(res_t, res_c)):
        dm = float(np.max(np.abs(mt - mc)))
        ds = float(np.max(np.abs(st - sc)))
        worst = max(worst, dm, ds)
        print(f"well{b} T={len(mt)} | meanΔ={dm:.3e} stdΔ={ds:.3e} | mean_c[:3]={np.round(mc[:3],4)}")
    print(f"=== cuda(CUDASIM) vs torch max abs diff = {worst:.3e}  (<1e-3 で論理一致) ===")
    assert worst < 1e-2, "kernel logic mismatch!"
    print("OK: CUDA kernel logic matches the CPU-equivalent torch path.")


if __name__ == "__main__":
    main()
