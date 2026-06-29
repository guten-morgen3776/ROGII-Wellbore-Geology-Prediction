"""
exp160 full-773 honest CV 検証(CLAUDE.md 鉄則: 採否は必ず 773 フルで)。
高速バリアントの pooled CV が正準 PF と等価かを確認 + persistence の集計健全性チェック
(flat persistence pooled が exp001 の 15.9099 と一致すれば集計=公式773CV と同一)。

  python run773.py numba_grid          # 1プロセス all-core prange (~30-40分)
  python run773.py vec --procs 8       # 8プロセス multiproc, bit-exact == exp011 (~20分)

出力: cv773_<method>.csv (per-well sse), 末尾に pooled PF/persist を print。
"""
import os, sys, time, json, glob
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')   # multiproc 時の BLAS oversubscribe 防止
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pf_common import prep_well, list_train_wells  # noqa


def _one(args):
    wid, method, seeds, npart = args
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    t = S["true"]
    if method == "vec":
        import pf_vec
        pred = pf_vec.run_ens(S, n_seeds=seeds, n_particles=npart, bitexact=True)
    elif method == "vec_ss":
        # numpy PCG だが numba と同じ SeedSequence 分散シードを使う(seed選択 vs RNG型 の切り分け)
        import pf_vec
        ss = np.random.SeedSequence(12345).generate_state(seeds).astype(np.int64)
        pred = pf_vec.run_ens(S, n_seeds=seeds, n_particles=npart, bitexact=True, seeds=ss)
    elif method == "numba_grid":
        import pf_numba
        pred = pf_numba.run_ens(S, n_seeds=seeds, n_particles=npart, grid=True)
    elif method == "numba":
        import pf_numba
        pred = pf_numba.run_ens(S, n_seeds=seeds, n_particles=npart, grid=False)
    else:
        raise ValueError(method)
    pf_sse = float(np.sum((t - pred) ** 2))
    per_sse = float(np.sum((t - S["last_tvt"]) ** 2))   # flat persistence anchor
    return wid, len(t), pf_sse, per_sse


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--np", dest="npart", type=int, default=500)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]
    tasks = [(w, args.method, args.seeds, args.npart) for w in wells]

    t0 = time.time()
    rows = []
    if args.procs > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(_one, tasks, chunksize=2)):
                if r:
                    rows.append(r)
                if (i + 1) % 50 == 0:
                    sys.stderr.write(f"{i+1}/{len(tasks)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()
    else:
        for i, tk in enumerate(tasks):
            r = _one(tk)
            if r:
                rows.append(r)
            if (i + 1) % 50 == 0:
                sys.stderr.write(f"{i+1}/{len(tasks)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    dt = time.time() - t0
    wid = np.array([r[0] for r in rows])
    n = np.array([r[1] for r in rows])
    pf_sse = np.array([r[2] for r in rows])
    per_sse = np.array([r[3] for r in rows])
    pooled_pf = float(np.sqrt(pf_sse.sum() / n.sum()))
    pooled_per = float(np.sqrt(per_sse.sum() / n.sum()))

    out = os.path.join(HERE, f"cv773_{args.method}.csv")
    import csv
    with open(out, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["wid", "n", "pf_sse", "per_sse"])
        for r in rows:
            wr.writerow(r)
    summ = dict(method=args.method, wells=len(rows), seeds=args.seeds, npart=args.npart,
                pooled_pf=pooled_pf, pooled_persist=pooled_per, time_s=dt, procs=args.procs)
    with open(os.path.join(HERE, f"cv773_{args.method}.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"=== exp160 full-773 | method={args.method} | wells={len(rows)} seeds={args.seeds} ===")
    print(f"pooled PF      : {pooled_pf:.4f}")
    print(f"pooled persist : {pooled_per:.4f}   (exp001 公式=15.9099 と一致なら集計健全)")
    print(f"time           : {dt:.0f}s  ({args.procs} procs)")


if __name__ == "__main__":
    main()
