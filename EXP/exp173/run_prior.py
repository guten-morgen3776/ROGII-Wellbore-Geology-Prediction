"""exp173 Plan A: level prior のスイープを honest CV で走らせ per-well SSE を記録。
   --limit N で先頭N井(smoke), 0 で 773 フル。settings は下の SETTINGS を編集。

   出力: prior_sse_<tag>.csv (wid,n,per_sse, base_sse, <setting>_sse ...)
"""
import os, sys, time, argparse, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
from pf_common import prep_well, list_train_wells  # noqa
import pf_numba_prior as pf  # noqa

# (name, pM, pS)  ※ base は別途 prior_off で必ず計算
SETTINGS = [
    ("M40S15", 40.0, 15.0),
    ("M40S30", 40.0, 30.0),
    ("M70S15", 70.0, 15.0),
    ("M70S30", 70.0, 30.0),
    ("M110S30", 110.0, 30.0),
    ("M150S30", 150.0, 30.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--tag", default="smoke")
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    cols = ["base"] + [s[0] for s in SETTINGS]
    rows = []
    t0 = time.time()
    for i, w in enumerate(wells):
        S = prep_well(w)
        if S is None or S["true"] is None:
            continue
        t = S["true"]
        rec = dict(wid=w, n=len(t), per_sse=float(np.sum((t - S["last_tvt"]) ** 2)))
        p = pf.run_ens(S, grid=True, prior_on=False)
        rec["base"] = float(np.sum((t - p) ** 2))
        for name, pM, pS in SETTINGS:
            p = pf.run_ens(S, grid=True, prior_on=True, pM=pM, pS=pS)
            rec[name] = float(np.sum((t - p) ** 2))
        rows.append(rec)
        if (i + 1) % 25 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    out = os.path.join(HERE, f"prior_sse_{args.tag}.csv")
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["wid", "n", "per_sse"] + cols)
        for r in rows:
            wr.writerow([r["wid"], r["n"], r["per_sse"]] + [r[c] for c in cols])

    # pooled 概要
    n = np.array([r["n"] for r in rows], float)
    per = np.array([r["per_sse"] for r in rows], float)
    print(f"=== exp173 prior sweep | wells={len(rows)} | {time.time()-t0:.0f}s ===")
    print(f"persistence pooled : {np.sqrt(per.sum()/n.sum()):.4f}  (773なら15.9099一致で集計健全)")
    base = np.array([r["base"] for r in rows], float)
    base_pool = np.sqrt(base.sum()/n.sum())
    print(f"base(prior off)    : {base_pool:.4f}")
    # 易井(base rmse<4) の no-harm 指標
    base_rmse = np.sqrt(base / n)
    easy = base_rmse < 4.0
    for c in cols[1:]:
        v = np.array([r[c] for r in rows], float)
        pool = np.sqrt(v.sum()/n.sum())
        d_easy = float((v[easy] - base[easy]).sum())
        n_worse = int((v > base + 1e-6).sum())
        worst = float((v - base).max())
        bestwin = float((v - base).min())
        print(f"{c:>9}: pooled {pool:.4f} (Δ{pool-base_pool:+.4f}) | easy_dSSE {d_easy:+.0f} "
              f"| #worse {n_worse}/{len(rows)} | worst +{worst:.0f} best {bestwin:.0f}")


if __name__ == "__main__":
    main()
