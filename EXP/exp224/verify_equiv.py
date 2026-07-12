"""exp224: GPU(torch) HMM が CPU(numba) hmm2 と CV等価かを数井で検証。"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp160")))
from pf_common import list_train_wells, load_well, train_dir  # noqa
import hmm2_cpu
import hmm2_gpu

CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
           sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    base = train_dir()
    wells = list_train_wells()
    # 大小混ぜる: 先頭数井 + 長い井
    picks = wells[:n]
    print(f"device={dev}  wells={picks}")
    tot_absdiff = 0.0
    for w in picks:
        hw, tw = load_well(w, base)
        ev = hw["TVT_input"].isna().to_numpy()
        true = hw["TVT"].to_numpy(float)[ev]
        t0 = time.time()
        rc = hmm2_cpu.run_hmm2(hw, tw, **CFG)
        cpu_p = rc["pred"][ev]; tc = time.time() - t0
        t0 = time.time()
        rg = hmm2_gpu.run_hmm2_gpu(hw, tw, device=dev, **CFG)
        gpu_p = rg["pred"][ev]; tg = time.time() - t0
        mad = float(np.max(np.abs(cpu_p - gpu_p)))
        tot_absdiff = max(tot_absdiff, mad)
        print(f"  {w}: T={ev.sum():5d} | maxΔ={mad:.4e} | RMSE cpu={rmse(true,cpu_p):.4f} gpu={rmse(true,gpu_p):.4f} "
              f"| t cpu={tc:.1f}s gpu={tg:.1f}s")
    print(f"=== max abs diff over wells = {tot_absdiff:.4e} (許容 <~1e-2 ft で CV等価) ===")


if __name__ == "__main__":
    main()
