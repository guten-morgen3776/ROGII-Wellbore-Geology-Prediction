"""
exp193 full-773 honest CV runner(CLAUDE.md 鉄則: 採否は必ず 773 フル)。

  python run193.py base --procs 8                 # baseline sanity(=exp011 bit一致: pooled 11.0791 / persist 15.9099)
  python run193.py mom0.95 --procs 8              # 候補
  python run193.py --verify                        # base cfg が pf_vec bitexact と max|Δ|≈0 か(3井)

出力: cv773_<cfg>.csv (wid,n,pf_sse,per_sse) + cv773_<cfg>.json(pooled)。
per-well SSE を残すので config 間の diffuse/thin-tail 差分解析に使う(analyze.py)。
"""
import os
import sys
import csv
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pf_common193 import prep_well193, list_train_wells  # noqa: E402
import pf_motion  # noqa: E402


def _one(args):
    wid, cfg_name, seeds, npart = args
    S = prep_well193(wid)
    if S is None or S["true"] is None:
        return None
    cfg = pf_motion.CFGS[cfg_name]
    pred = pf_motion.run_ens(S, cfg, n_seeds=seeds, n_particles=npart)
    t = S["true"]
    pf_sse = float(np.sum((t - pred) ** 2))
    per_sse = float(np.sum((t - S["last_tvt"]) ** 2))
    return wid, len(t), pf_sse, per_sse


def verify():
    """base cfg が pf_vec bitexact と一致するか(先頭3井、max|Δ|)。"""
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "exp160")))
    import pf_vec
    wells = list_train_wells()[:3]
    worst = 0.0
    for wid in wells:
        S = prep_well193(wid)
        if S is None:
            continue
        a = pf_motion.run_ens(S, pf_motion.CFGS["base"], n_seeds=16, n_particles=500)
        b = pf_vec.run_ens(S, n_seeds=16, n_particles=500, bitexact=True)
        d = float(np.max(np.abs(a - b)))
        worst = max(worst, d)
        print(f"  {wid}: max|Δ|={d:.3e}")
    print(f"=== base vs pf_vec bitexact: worst max|Δ| = {worst:.3e} "
          f"({'OK bit一致' if worst < 1e-9 else 'MISMATCH'}) ===")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", nargs="?", default=None)
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--np", dest="npart", type=int, default=500)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.verify:
        verify()
        return
    if args.cfg is None or args.cfg not in pf_motion.CFGS:
        raise SystemExit(f"cfg must be one of: {list(pf_motion.CFGS)}")

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]
    tasks = [(w, args.cfg, args.seeds, args.npart) for w in wells]

    t0 = time.time()
    rows = []
    if args.procs > 1:
        for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                   'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ.setdefault(_v, '1')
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
    n = np.array([r[1] for r in rows])
    pf_sse = np.array([r[2] for r in rows])
    per_sse = np.array([r[3] for r in rows])
    pooled_pf = float(np.sqrt(pf_sse.sum() / n.sum()))
    pooled_per = float(np.sqrt(per_sse.sum() / n.sum()))

    with open(os.path.join(HERE, f"cv773_{args.cfg}.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["wid", "n", "pf_sse", "per_sse"])
        wr.writerows(rows)
    with open(os.path.join(HERE, f"cv773_{args.cfg}.json"), "w") as f:
        json.dump(dict(cfg=args.cfg, params=pf_motion.CFGS[args.cfg], wells=len(rows),
                       seeds=args.seeds, npart=args.npart, pooled_pf=pooled_pf,
                       pooled_persist=pooled_per, time_s=dt), f, indent=2)
    print(f"=== exp193 | cfg={args.cfg} | wells={len(rows)} seeds={args.seeds} ===")
    print(f"pooled PF      : {pooled_pf:.4f}")
    print(f"pooled persist : {pooled_per:.4f}   (15.9099 と一致なら集計健全)")
    print(f"time           : {dt:.0f}s  ({args.procs} procs)")


if __name__ == "__main__":
    main()
