"""
exp140 — rebuild the 56-dim SCA-U2Net feature matrices for all 773 train wells
using THIS zip's feature builder (utils.build_well_features, refactored signature
with explicit imputers + seed_multiplier=8).

We do NOT reuse exp137's cache: the shipped weights differ (all 5 folds + norm
stats), and the feature builder itself was refactored (different signature/consts),
so features are not byte-identical. Faithful, leak-aware (is_train=True => self_wid
excluded in the spatial imputers, matching how the author trained).

Output: EXP/exp140/features_cache.pkl
"""
import os, sys, time, traceback
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE / "src"))
import utils  # noqa: E402

TRAIN_DIR = ROOT / "input" / "train"
CACHE = HERE / "features_cache.pkl"
N_JOBS = 8


def _build_one_safe(hw_path, tw_path, fi, di):
    try:
        return utils.build_well_features(hw_path, tw_path, is_train=True,
                                         fi_imputer=fi, di_imputer=di)
    except Exception:
        print(f"\n[ERROR] feature build failed for {hw_path}")
        traceback.print_exc()
        return None


def main():
    print("=" * 70)
    print(" exp140 SCA-U2Net feature rebuild (773 train wells, this-zip builder)")
    print("=" * 70)
    hw_paths = sorted(TRAIN_DIR.glob("*__horizontal_well.csv"))
    all_wids = [p.stem.replace("__horizontal_well", "") for p in hw_paths]
    print(f"[feat] {len(all_wids)} horizontal wells found in {TRAIN_DIR}")

    t0 = time.time()
    print("[feat] building spatial imputers (FormationPlaneKNN + DenseANCCImputer) ...")
    fi = utils.FormationPlaneKNN(all_wids, TRAIN_DIR)
    di = utils.DenseANCCImputer(all_wids, TRAIN_DIR)
    print(f"[feat] imputers built in {time.time()-t0:.0f}s")

    # Warm up numba JIT in parent so workers don't all recompile.
    utils.warm_up_jit_compilers()

    args = []
    for hw_p in hw_paths:
        wid = hw_p.stem.replace("__horizontal_well", "")
        tw_p = TRAIN_DIR / f"{wid}__typewell.csv"
        if tw_p.exists():
            args.append((str(hw_p), str(tw_p)))
    print(f"[feat] building features for {len(args)} wells (n_jobs={N_JOBS}, processes) ...")

    t1 = time.time()
    from joblib import Parallel, delayed
    gen = Parallel(n_jobs=N_JOBS, return_as="generator", prefer="processes")(
        delayed(_build_one_safe)(hp, tp, fi, di) for hp, tp in args
    )
    results = []
    done = 0
    for res in gen:
        done += 1
        if res is not None:
            results.append(res)
        if done % 50 == 0:
            print(f"  [feat] {done}/{len(args)} processed, {len(results)} valid "
                  f"({time.time()-t1:.0f}s)", flush=True)

    print(f"[feat] built {len(results)}/{len(args)} wells in {time.time()-t1:.0f}s")
    n_eval = sum(d["n_eval"] for d in results)
    print(f"[feat] total eval points: {n_eval:,}")
    joblib.dump(results, CACHE, compress=3)
    print(f"[feat] cached -> {CACHE}  ({CACHE.stat().st_size/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
