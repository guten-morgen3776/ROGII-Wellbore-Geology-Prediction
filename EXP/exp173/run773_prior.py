"""exp173 Plan A 本番: 773 honest CV。
   各井で base(prior off, diag付き)+ 指定 prior 設定を走らせ per-well SSE と
   legal 発散信号 seed_disagree(base由来)を記録 → 一律事前 & ゲート事前の両方を解析可能に。

   出力: prior773.csv (wid,n,per_sse,seed_disagree, base_sse, <setting>_sse...)
   使い方: python run773_prior.py --limit 0        # 773フル
"""
import os, sys, time, argparse, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
from pf_common import prep_well, list_train_wells  # noqa
import pf_numba_prior as pf  # noqa

# smoke60 結論: 一律に no-harm 甘点なし(M40攻め=易害/M70+=無利得)。攻めをゲートで飼い慣らす方針。
SETTINGS = [
    ("M40S15", 40.0, 15.0),   # smoke 最良(-0.17) だが一律だと易害 → ゲート本命
    ("M40S20", 40.0, 20.0),
    ("M55S20", 55.0, 20.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="773")
    args = ap.parse_args()
    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]
    names = [s[0] for s in SETTINGS]

    rows = []
    t0 = time.time()
    for i, w in enumerate(wells):
        S = prep_well(w)
        if S is None or S["true"] is None:
            continue
        t = S["true"]
        rec = dict(wid=w, n=len(t), per_sse=float(np.sum((t - S["last_tvt"]) ** 2)))
        p, sd = pf.run_ens_diag(S, grid=True, prior_on=False)
        rec["base_sse"] = float(np.sum((t - p) ** 2))
        rec["seed_disagree"] = sd
        # 代替ゲート信号(legal): base PF 予測の持続性からの逸脱(=PFが「この井はドリフトする」と判断した度合)
        rec["base_exc"] = float(np.mean(np.abs(p - S["last_tvt"])))
        for name, pM, pS in SETTINGS:
            p = pf.run_ens(S, grid=True, prior_on=True, pM=pM, pS=pS)
            rec[name + "_sse"] = float(np.sum((t - p) ** 2))
        rows.append(rec)
        if (i + 1) % 50 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    out = os.path.join(HERE, f"prior{args.tag}.csv")
    cols = ["wid", "n", "per_sse", "seed_disagree", "base_exc", "base_sse"] + [n + "_sse" for n in names]
    with open(out, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(cols)
        for r in rows:
            wr.writerow([r[c] for c in cols])

    n = np.array([r["n"] for r in rows], float)
    per = np.array([r["per_sse"] for r in rows], float)
    base = np.array([r["base_sse"] for r in rows], float)
    print(f"=== exp173 773 | wells={len(rows)} | {time.time()-t0:.0f}s ===")
    print(f"persistence pooled : {np.sqrt(per.sum()/n.sum()):.4f}  (15.9099一致で集計健全)")
    print(f"base(prior off)    : {np.sqrt(base.sum()/n.sum()):.4f}  (exp160=10.7248一致でparity)")
    for name in names:
        v = np.array([r[name + "_sse"] for r in rows], float)
        print(f"{name:>9} uniform: {np.sqrt(v.sum()/n.sum()):.4f}")


if __name__ == "__main__":
    main()
