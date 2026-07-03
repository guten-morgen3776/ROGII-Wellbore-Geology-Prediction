"""
exp176 parity/sanity: (1) likpf(exp176) == exp160 run_ens (bit一致), (2) 診断の健全性, (3) 速度。
Run: EXP/exp008/.venv/bin/python EXP/exp176/parity_test.py
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.pop(v, None)  # numba prange は全コア使わせる
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EXP" / "exp160"))
sys.path.insert(0, str(ROOT / "EXP" / "exp176"))
import pf_common as C          # noqa: E402
import pf_numba as PN160       # noqa: E402  (exp160 canonical)
import pf_numba_diag as PD     # noqa: E402  (exp176 with diagnostics)


def main():
    wells = C.list_train_wells()
    # 易しい井と難しい発散井(00e12e8b は exp160 で発散例)を混ぜる
    picks = [w for w in ["00e12e8b"] if w in wells][:1] + wells[:5]
    picks = list(dict.fromkeys(picks))

    # JIT 暖機(コンパイル時間を計測から除外)
    S0 = C.prep_well(picks[0])
    _ = PN160.run_ens(S0, n_seeds=8, n_particles=64, grid=True)
    _ = PD.run_ens(S0, n_seeds=8, n_particles=64, grid=True)
    print("[warmup] JIT done\n", flush=True)

    max_diff_all = 0.0
    for wid in picks:
        S = C.prep_well(wid)
        if S is None:
            print(f"{wid}: prep None (skip)"); continue
        n = S["n"]

        t0 = time.time()
        p160 = PN160.run_ens(S, n_seeds=128, n_particles=500, scale=5.0, grid=True)
        t160 = time.time() - t0

        t0 = time.time()
        r = PD.run_ens_multi(S, n_seeds=128, n_particles=500,
                             scales=(3.0, 5.0, 8.0, 12.0), diag_scale=5.0, grid=True)
        tdiag = time.time() - t0

        # likpf@scale5 が exp160 run_ens(scale5) と一致するか
        p176_s5 = r["likpf"][5.0]
        md = np.max(np.abs(p160 - p176_s5))
        max_diff_all = max(max_diff_all, md)

        # 診断の健全性
        dg, wd, nf, ll = r["disagree"], r["width"], r["neff"], r["loglik"]
        rmse_s5 = np.sqrt(np.mean((r["ens_pred"] - S["true"]) ** 2)) if S["true"] is not None else float("nan")
        print(f"{wid}: n={n:5d}  max|likpf_s5 - exp160|={md:.2e}  "
              f"pf_rmse(s5)={rmse_s5:6.3f}  t160={t160:5.2f}s t_diag={tdiag:5.2f}s", flush=True)
        print(f"        disagree[{dg.min():.2f},{dg.max():.2f}] width[{wd.min():.2f},{wd.max():.2f}] "
              f"neff[{nf.min():.1f},{nf.max():.1f}] loglik[{ll.min():.2f},{ll.max():.2f}] "
              f"finite={np.all(np.isfinite(dg)) and np.all(np.isfinite(wd)) and np.all(np.isfinite(nf)) and np.all(np.isfinite(ll))}",
              flush=True)
        # likpf 各scaleの相互差(scaleで予測が変わることの確認)
        s3, s5, s8, s12 = (r["likpf"][k] for k in (3.0, 5.0, 8.0, 12.0))
        print(f"        likpf spread scale3vs12 max|Δ|={np.max(np.abs(s3 - s12)):.3f}", flush=True)

    print(f"\n[PARITY] global max|likpf_s5 - exp160 run_ens| = {max_diff_all:.3e}  "
          f"({'BIT-MATCH' if max_diff_all < 1e-9 else 'MISMATCH!'})", flush=True)


if __name__ == "__main__":
    main()
