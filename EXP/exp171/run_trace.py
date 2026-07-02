"""
exp171 — 773 井 全評価点の per-step PF トレースを収集。

  python run_trace.py            # full 773 (1プロセス all-core prange, ~25-35分)
  python run_trace.py --limit 12 # smoke

出力(exp171/ 直下):
  - traces_steps.parquet   … per-step 全診断量(3.78M 行, float32)。列は pf_trace.STEP_COLS + wix,i
  - wells_meta.csv         … per-well スカラ(wid,n,rmse,persist_rmse,gs,ir,last_tvt,w_eff, 井index wix)
  - trace_summary.json     … pooled PF / persist(=15.9099 なら集計健全)/ 実行時間

CLAUDE.md 鉄則: pooled PF が exp160 numba_grid(10.7248)と一致 & persist=15.9099 を検算。
"""
import os
import sys
import time
import json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "exp160"))
sys.path.insert(0, _EXP160)

from pf_common import prep_well, list_train_wells  # noqa: E402
from pf_trace import trace_well, STEP_COLS, META_COLS  # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(_HERE, "traces_steps.parquet"))
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    schema = pa.schema(
        [("wix", pa.int16()), ("i", pa.int32())]
        + [(c, pa.float32()) for c in STEP_COLS]
    )
    writer = pq.ParquetWriter(args.out, schema, compression="zstd")

    meta_rows = []
    sse_pf = sse_per = 0.0
    ntot = 0
    t0 = time.time()
    # JIT 暖機(最初の井のコンパイル時間を計測から除外)
    S0 = prep_well(wells[0])
    if S0 is not None and S0.get("true") is not None:
        _ = trace_well(S0)
    for wix, wid in enumerate(wells):
        S = prep_well(wid)
        if S is None or S.get("true") is None:
            continue
        r = trace_well(S)
        n = r["n"]
        cols = {"wix": np.full(n, wix, np.int16),
                "i": np.arange(n, dtype=np.int32)}
        for c in STEP_COLS:
            cols[c] = np.asarray(r[c], np.float32)
        writer.write_table(pa.table(cols, schema=schema))

        meta_rows.append([wix] + [r[k] for k in META_COLS])
        sse_pf += float(np.sum(r["err"] ** 2))
        sse_per += float(np.sum(r["persist_err"] ** 2))
        ntot += n
        if (wix + 1) % 50 == 0:
            el = time.time() - t0
            sys.stderr.write(
                f"{wix+1}/{len(wells)} {el:.0f}s  pooled_pf~{np.sqrt(sse_pf/ntot):.3f}\n")
            sys.stderr.flush()
    writer.close()

    # per-well meta
    import csv
    meta_path = os.path.join(_HERE, "wells_meta.csv")
    with open(meta_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["wix"] + META_COLS)
        wr.writerows(meta_rows)

    pooled_pf = float(np.sqrt(sse_pf / ntot))
    pooled_per = float(np.sqrt(sse_per / ntot))
    dt = time.time() - t0
    summ = dict(wells=len(meta_rows), eval_points=ntot,
                pooled_pf=pooled_pf, pooled_persist=pooled_per,
                exp160_ref_pooled_pf=10.724824898303185, time_s=dt)
    with open(os.path.join(_HERE, "trace_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"=== exp171 trace | wells={len(meta_rows)} pts={ntot} ===")
    print(f"pooled PF      : {pooled_pf:.4f}   (exp160 numba_grid=10.7248 と一致なら bit-faithful)")
    print(f"pooled persist : {pooled_per:.4f}   (exp001 公式=15.9099 と一致なら集計健全)")
    print(f"time           : {dt:.0f}s  -> {args.out}")


if __name__ == "__main__":
    main()
