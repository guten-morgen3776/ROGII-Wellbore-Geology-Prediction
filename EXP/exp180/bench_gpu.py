"""
exp180 GPU ベンチ: exp160(numba_grid CPU)vs exp180(CUDA)を **同一 well・同一 prep** で
773 坑道の推論時間で比較する。CUDA が無い環境(ローカル Mac)では CUDA 部を自動 skip。

  python bench_gpu.py --wells 40                 # 40 井で速度+CV(素早い確認)
  python bench_gpu.py --wells 0                  # full 773(採否判断=CLAUDE.md 鉄則)
  python bench_gpu.py --wells 0 --engines cuda,cuda_batched,numba

出力: results を stdout + bench_gpu_results.json。CV は各エンジンで pooled RMSE を出す
(exp160 と seed 実現帯 ±0.35ft 内なら等価)。persist=15.9099 で集計健全性も検算。
"""
import os
import sys
import time
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, "..", "exp160"))
for p in (HERE, EXP160):
    if p not in sys.path:
        sys.path.insert(0, p)

from pf_common import prep_well, list_train_wells, pooled_rmse  # noqa: E402
import pf_cuda  # noqa: E402


def prep_all(limit):
    wells = list_train_wells()
    if limit:
        wells = wells[:limit]
    preps = {}
    for w in wells:
        S = prep_well(w)
        if S is not None and S["true"] is not None:
            preps[w] = S
    return preps


def _cv(preds, preps):
    rmse, n = pooled_rmse(preds, preps)
    # persistence 集計健全性(full773 なら 15.9099 と一致するはず)
    sse = ne = 0.0
    for w, S in preps.items():
        sse += float(np.sum((S["true"] - S["last_tvt"]) ** 2)); ne += len(S["true"])
    return rmse, float(np.sqrt(sse / ne)), n


def bench_numba(preps):
    import pf_numba
    wells = list(preps.keys())
    pf_numba.run_ens(preps[wells[0]], n_seeds=128, grid=True)  # JIT 暖機(計測外)
    t0 = time.perf_counter()
    preds = {w: pf_numba.run_ens(preps[w], n_seeds=128, grid=True) for w in wells}
    return time.perf_counter() - t0, preds


def bench_cuda(preps, prec):
    wells = list(preps.keys())
    pf_cuda.run_ens_cuda(preps[wells[0]], n_seeds=128, prec=prec)  # compile 暖機(計測外)
    t0 = time.perf_counter()
    preds = {w: pf_cuda.run_ens_cuda(preps[w], n_seeds=128, prec=prec) for w in wells}
    return time.perf_counter() - t0, preds


def bench_cuda_batched(preps, prec):
    wells = list(preps.keys())
    pf_cuda.run_ens_cuda_batched({wells[0]: preps[wells[0]]}, [wells[0]], prec=prec)  # 暖機
    t0 = time.perf_counter()
    preds = pf_cuda.run_ens_cuda_batched(preps, wells, prec=prec)
    return time.perf_counter() - t0, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", type=int, default=40, help="0=full 773")
    ap.add_argument("--engines", default="numba,cuda,cuda_batched")
    ap.add_argument("--prec", default="f32", choices=["f32", "f64"])
    args = ap.parse_args()

    print(f"[env] cuda_available={pf_cuda.cuda_available()}  TPB={pf_cuda.TPB}")
    preps = prep_all(args.wells)
    W = len(preps)
    npts = sum(len(S["true"]) for S in preps.values())
    print(f"[data] wells={W}  eval_pts={npts}")

    engines = args.engines.split(",")
    results = []
    for eng in engines:
        try:
            if eng == "numba":
                dt, preds = bench_numba(preps)
            elif eng == "cuda":
                if not pf_cuda.cuda_available():
                    print(f"[{eng}] SKIP (no CUDA)"); continue
                dt, preds = bench_cuda(preps, args.prec)
            elif eng == "cuda_batched":
                if not pf_cuda.cuda_available():
                    print(f"[{eng}] SKIP (no CUDA)"); continue
                dt, preds = bench_cuda_batched(preps, args.prec)
            else:
                print(f"[{eng}] unknown"); continue
        except Exception as e:
            print(f"[{eng}] FAILED: {e!r}"); continue
        rmse, persist, n = _cv(preds, preps)
        rec = dict(engine=eng, wells=W, eval_pts=n, time_s=dt, per_well_ms=1e3 * dt / W,
                   pooled_rmse=rmse, pooled_persist=persist, prec=args.prec)
        results.append(rec)
        print(f"[{eng:14s}] {dt:8.2f}s  ({1e3*dt/W:7.1f} ms/well)  "
              f"pooled_rmse={rmse:.4f}  persist={persist:.4f}")

    if results and "numba" in [r["engine"] for r in results]:
        base = next(r for r in results if r["engine"] == "numba")["time_s"]
        for r in results:
            r["speedup_vs_numba"] = base / r["time_s"]
            print(f"  {r['engine']:14s} speedup vs numba(exp160) = {r['speedup_vs_numba']:.2f}x")

    with open(os.path.join(HERE, "bench_gpu_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
