"""
exp026: PF を「assigned typewell」と「周辺(同群近傍)プール typewell」で回し、
全773 honest CV(eval ゾーン true TVT への pooled RMSE)を比較する。

同一 seed(0..n_seeds-1)で両者を回すので delta は低分散。
構造的予測: プールは深側(eval側)を延ばせないので 772/773 は入力同一 → delta=0 のはず。
これを実測で確認する。

並列: ProcessPoolExecutor(8) で井ごとに分散。pooled 型は pf_pooled_tw.npz から読む。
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

_POOLED = None


def _init():
    global _POOLED
    _POOLED = np.load(OUT / "pf_pooled_tw.npz")


def _rmse_sse(pred, true):
    d = pred - true
    return float(np.sqrt(np.mean(d * d))), float(np.sum(d * d)), len(d)


def work(w):
    hw = pd.read_csv(INPUT / "train" / f"{w}__horizontal_well.csv")
    tw = pd.read_csv(INPUT / "train" / f"{w}__typewell.csv")
    ev = hw["TVT_input"].isna().values & np.isfinite(hw["TVT"].values)
    if ev.sum() < 10:
        return None
    true = hw["TVT"].values[ev].astype(float)
    # assigned
    pa = run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=N_SEEDS)
    ra, sa, n = _rmse_sse(pa[ev], true)
    # pooled
    arr = _POOLED[w]
    tw_p = pd.DataFrame({"TVT": arr[0], "GR": arr[1]})
    pp = run_pf_lik_ensemble(hw, tw_p, n_particles=500, n_seeds=N_SEEDS)
    rp, sp, _ = _rmse_sse(pp[ev], true)
    return dict(case=w, n=n, rmse_assigned=ra, rmse_pooled=rp,
                sse_assigned=sa, sse_pooled=sp, delta=rp - ra)


def main():
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    wells = [os.path.basename(f).split("__")[0] for f in files]
    rows = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init) as ex:
        for i, r in enumerate(ex.map(work, wells, chunksize=4)):
            if r:
                rows.append(r)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(wells)} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pf_pooled_cv.csv", index=False)
    pooled_a = np.sqrt(df.sse_assigned.sum() / df.n.sum())
    pooled_p = np.sqrt(df.sse_pooled.sum() / df.n.sum())
    print("\n" + "=" * 60)
    print(f"全 {len(df)} 井 honest CV (n_seeds={N_SEEDS})")
    print(f"  PF assigned typewell : pooled RMSE = {pooled_a:.4f}")
    print(f"  PF pooled   typewell : pooled RMSE = {pooled_p:.4f}")
    print(f"  Δ(pooled - assigned) = {pooled_p - pooled_a:+.4f}")
    print(f"  |Δ|>0.01 の井数 = {int((df.delta.abs() > 0.01).sum())}/{len(df)}")
    print(f"  per-well delta: mean={df.delta.mean():+.4f}  "
          f"min={df.delta.min():+.3f}  max={df.delta.max():+.3f}")
    big = df[df.delta.abs() > 0.01].sort_values("delta")
    if len(big):
        print("\n  入力が変わった井(|Δ|>0.01):")
        print(big[["case", "n", "rmse_assigned", "rmse_pooled", "delta"]].to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
