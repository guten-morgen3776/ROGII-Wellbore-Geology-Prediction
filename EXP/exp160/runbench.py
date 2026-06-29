"""
exp160 統一ベンチ。全 PF 実装を同一 well 集合・同一 prep で計測し、
正準 ref に対する正当性(max|diff|)と速度(倍率)を出す。

  python runbench.py <method> [--seeds 128] [--wells 12] [--np 500] [--save-ref]

method: ref | vec | numba | numba_grid | torch
  ref         : exp011 ビット一致 numpy (基準)
  vec         : seed-vectorized numpy (bit-exact 設計)
  numba       : numba njit 単一seed + prange seed並列 (bit-exact 設計)
  numba_grid  : numba + O(1) 等間隔グリッド補間 (≈, grid 解像度依存)
  torch       : GPU(MPS/CUDA)/CPU seed×粒子バッチ (float32, ≈ CV)

--save-ref で ref の予測を ref_preds.npz に保存。他 method はそれと比較。
"""
import os, sys, json, argparse, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench import prep_wells, run_serial, compare, save_preds, load_preds, default_wells  # noqa


def get_ens(method, seeds, npart):
    if method == "ref":
        import pf_ref
        return lambda S: pf_ref.run_ens(S, n_seeds=seeds, n_particles=npart)
    if method == "vec":
        import pf_vec
        return lambda S: pf_vec.run_ens(S, n_seeds=seeds, n_particles=npart, bitexact=True)
    if method == "vec_fast":
        import pf_vec
        return lambda S: pf_vec.run_ens(S, n_seeds=seeds, n_particles=npart, bitexact=False)
    if method == "numba":
        import pf_numba
        return lambda S: pf_numba.run_ens(S, n_seeds=seeds, n_particles=npart, grid=False)
    if method == "numba_grid":
        import pf_numba
        return lambda S: pf_numba.run_ens(S, n_seeds=seeds, n_particles=npart, grid=True)
    if method == "torch":
        import pf_torch
        return lambda S: pf_torch.run_ens(S, n_seeds=seeds, n_particles=npart)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--wells", type=int, default=12)
    ap.add_argument("--np", dest="npart", type=int, default=500)
    ap.add_argument("--save-ref", action="store_true")
    args = ap.parse_args()

    preps = prep_wells(default_wells(args.wells))
    ens = get_ens(args.method, args.seeds, args.npart)
    warmup = args.method.startswith("numba") or args.method == "torch"
    r = run_serial(ens, preps, warmup=warmup)

    print(f"=== exp160 bench | method={args.method} | wells={len(preps)} "
          f"seeds={args.seeds} np={args.npart} ===")
    print(f"time   : {r['time']:.2f}s   ({r['time']/len(preps):.2f}s/well)")
    print(f"rmse   : {r['rmse']:.4f}   ({r['n_pts']} eval pts)")

    ref_path = os.path.join(HERE, "ref_preds.npz")
    if args.method == "ref" and args.save_ref:
        save_preds(ref_path, r["preds"])
        with open(os.path.join(HERE, "ref_meta.json"), "w") as f:
            json.dump(dict(time=r["time"], rmse=r["rmse"], n_pts=r["n_pts"],
                           wells=len(preps), seeds=args.seeds, npart=args.npart), f, indent=2)
        print(f"saved ref -> {ref_path}")
    elif os.path.exists(ref_path):
        cmp = compare(load_preds(ref_path), r["preds"])
        print(f"max|diff vs ref| : {cmp['max_abs']:.3e}   "
              f"({'BIT-EXACT' if cmp['max_abs'] < 1e-9 else ('CLOSE' if cmp['max_abs'] < 1e-2 else 'DIVERGES')})")
        print(f"worst wells: {[(k, round(v,2)) for k,v in cmp['worst']]}")
        meta = json.load(open(os.path.join(HERE, "ref_meta.json")))
        print(f"speedup vs ref : {meta['time']/r['time']:.2f}x   (ref {meta['time']:.2f}s)")
        print(f"rmse delta vs ref: {r['rmse']-meta['rmse']:+.4f}")
    print(f"[env] python={platform.python_version()} method={args.method}")

    # 結果を JSONL に追記(プロット/集計用)
    rec = dict(method=args.method, time=r["time"], rmse=r["rmse"],
               n_pts=r["n_pts"], wells=len(preps), seeds=args.seeds, npart=args.npart)
    if os.path.exists(os.path.join(HERE, "ref_meta.json")) and args.method != "ref":
        meta = json.load(open(os.path.join(HERE, "ref_meta.json")))
        cmp = compare(load_preds(os.path.join(HERE, "ref_preds.npz")), r["preds"])
        rec["speedup"] = meta["time"] / r["time"]
        rec["max_abs_diff"] = cmp["max_abs"]
        rec["rmse_delta"] = r["rmse"] - meta["rmse"]
    rec["threads"] = os.environ.get("NUMBA_NUM_THREADS", "")
    rec["device"] = os.environ.get("EXP160_DEVICE", "")
    with open(os.path.join(HERE, "results.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
