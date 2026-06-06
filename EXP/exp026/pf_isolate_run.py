"""
exp026: 兄弟プールの『純効果』を全773で測る。
  A = 再グリッドのみ(assigned を 0.5ft 格子に内挿, 兄弟なし)  ← pf_regrid_tw.npz
  C = プール(A + 周辺同群井で端延長)                          ← pf_pooled_tw.npz
両者とも同じ再グリッド基底なので、C-A は『周辺typewellを足したことの純効果』のみ。
同一 seed。C-A≈0 なら『周辺typewellプールはPFに無意味』が確定。
"""
from __future__ import annotations
import sys, glob, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EXP" / "exp011"))
from predict_min import run_pf_lik_ensemble  # noqa

INPUT = ROOT / "input"
OUT = Path(__file__).resolve().parent
N_SEEDS = 32
_A = _C = None


def _init():
    global _A, _C
    _A = np.load(OUT / "pf_regrid_tw.npz")
    _C = np.load(OUT / "pf_pooled_tw.npz")


def work(w):
    hw = pd.read_csv(INPUT / "train" / f"{w}__horizontal_well.csv")
    ev = hw["TVT_input"].isna().values & np.isfinite(hw["TVT"].values)
    if ev.sum() < 10:
        return None
    true = hw["TVT"].values[ev].astype(float)
    a = _A[w]; c = _C[w]
    twA = pd.DataFrame({"TVT": a[0], "GR": a[1]})
    twC = pd.DataFrame({"TVT": c[0], "GR": c[1]})
    pa = run_pf_lik_ensemble(hw, twA, n_particles=500, n_seeds=N_SEEDS)
    pc = run_pf_lik_ensemble(hw, twC, n_particles=500, n_seeds=N_SEEDS)
    ra = float(np.sqrt(np.mean((pa[ev] - true) ** 2)))
    rc = float(np.sqrt(np.mean((pc[ev] - true) ** 2)))
    return dict(case=w, n=int(ev.sum()), rmse_A=ra, rmse_C=rc,
                sse_A=float(np.sum((pa[ev] - true) ** 2)),
                sse_C=float(np.sum((pc[ev] - true) ** 2)), delta=rc - ra)


def main():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    wells = [os.path.basename(f).split("__")[0] for f in files]
    rows = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        for i, r in enumerate(ex.map(work, wells, chunksize=4)):
            if r:
                rows.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(wells)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pf_isolate_cv.csv", index=False)
    pA = np.sqrt(df.sse_A.sum() / df.n.sum())
    pC = np.sqrt(df.sse_C.sum() / df.n.sum())
    print("\n" + "=" * 60)
    print(f"全 {len(df)} 井  兄弟プール純効果 (同一再グリッド基底, n_seeds={N_SEEDS})")
    print(f"  A 再グリッドのみ : pooled RMSE = {pA:.4f}")
    print(f"  C プール(端延長) : pooled RMSE = {pC:.4f}")
    print(f"  Δ(C - A) = {pC - pA:+.5f}  ← 周辺typewellを足した純効果")
    print(f"  per-well |Δ|>0.001 の井数 = {int((df.delta.abs()>0.001).sum())}/{len(df)}")
    print(f"  per-well |Δ|>0.01  の井数 = {int((df.delta.abs()>0.01).sum())}/{len(df)}")
    print(f"  per-well delta: max|Δ|={df.delta.abs().max():.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
