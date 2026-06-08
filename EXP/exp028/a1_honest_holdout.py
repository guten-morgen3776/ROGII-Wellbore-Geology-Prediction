"""
ADVERSARIAL A1 — honest grouped holdout + extrapolation strata.

D1 補正のパラメータ(shrink lambda, |bk| cap 定数, r2_kn gate)を train fold で選び、
holdout fold に適用。pooled RMSE が rawUK(無補正) を leak-free に下回るか?
- typewell_groups.csv の split=='train' で grouped 5-fold(同型井は同fold)。
- cap は eval真値を使わない leak-free 定数(true_dip ではなく固定ft/ft)。
- 外挿strata: bbox_out_frac 高位(LB相当)で別途集計。
判定: holdout で改善が出ない/外挿strataで悪化 -> refuted=true(救えない)。
"""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
with open(HERE / "a1_perpoint.pkl", "rb") as fh:
    PP = pickle.load(fh)
R = pd.read_csv(HERE / "exp028_decompose.csv").set_index("wid")
grp = pd.read_csv(HERE.parents[1] / "EDA" / "typewell_groups.csv")
grp = grp[grp.split == "train"].set_index("case")  # case == wid


def apply_corr(rec, lam, cap, gate_r2):
    bk = rec["bk"]
    if rec["r2_kn"] < gate_r2:
        bk = 0.0
    bk = np.clip(bk * lam, -cap, cap)  # leak-free cap (fixed ft/ft)
    return rec["base_err"] + bk * rec["se"]


def pooled_from_resids(resids):
    sse = sum((r ** 2).sum() for r in resids)
    n = sum(len(r) for r in resids)
    return np.sqrt(sse / n)


wids = [w for w in PP if w in grp.index]
gid = {w: grp.loc[w, "typewell_group"] for w in wids}

# grouped 5-fold
uniq = sorted(set(gid.values()))
rng = np.random.RandomState(0)
rng.shuffle(uniq)
folds = {g: i % 5 for i, g in enumerate(uniq)}
fold_of = {w: folds[gid[w]] for w in wids}

LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]
CAPS = [0.002, 0.004, 0.008, 100.0]
GATES = [0.0, 0.5, 0.8]

# honest: pick best (lam,cap,gate) on train of each fold, apply to holdout
hold_base, hold_corr = [], []
chosen = []
for k in range(5):
    tr = [w for w in wids if fold_of[w] != k]
    te = [w for w in wids if fold_of[w] == k]
    best, bestp = None, 1e9
    for lam in LAMS:
        for cap in CAPS:
            for g in GATES:
                resids = [apply_corr(PP[w], lam, cap, g) for w in tr]
                p = pooled_from_resids(resids)
                if p < bestp:
                    bestp, best = p, (lam, cap, g)
    chosen.append(best)
    lam, cap, g = best
    hold_base += [PP[w]["base_err"] for w in te]
    hold_corr += [apply_corr(PP[w], lam, cap, g) for w in te]

print("[honest grouped 5-fold holdout]  (params tuned on train, applied to holdout)")
print(f"  chosen params per fold: {chosen}")
pb = pooled_from_resids(hold_base); pc = pooled_from_resids(hold_corr)
print(f"  holdout pooled  base(rawUK)={pb:.3f}   D1-tuned={pc:.3f}   delta={pc-pb:+.3f}")
print(f"  -> {'IMPROVES (claim reducible)' if pc < pb - 0.01 else 'NO improvement / WORSE (claim refuted)'}")

# extrapolation strata: bbox_out_frac (LB lives here)
bof = R["bbox_out_frac"].to_dict()
vals = np.array([bof.get(w, 0) for w in wids])
hi = np.median(vals)
print(f"\n[extrapolation strata]  bbox_out_frac median={hi:.3f}")
for lab, mask in [("LOW bbox_out (interior)", vals <= hi), ("HIGH bbox_out (extrap, LB-like)", vals > hi)]:
    sub = [wids[i] for i in range(len(wids)) if mask[i]]
    # honest: use the fold-chosen params for each well's holdout fold
    base = [PP[w]["base_err"] for w in sub]
    corr = []
    for w in sub:
        lam, cap, g = chosen[fold_of[w]]
        corr.append(apply_corr(PP[w], lam, cap, g))
    pbs = pooled_from_resids(base); pcs = pooled_from_resids(corr)
    print(f"  {lab:34s} n={len(sub):3d}  base={pbs:7.3f}  D1={pcs:7.3f}  delta={pcs-pbs:+.3f}")

# Also: oracle best-fixed-params (cheat, upper bound on what tuning could ever give, NO holdout)
print("\n[oracle upper bound: best single (lam,cap,gate) on ALL wells, in-sample]")
allw = wids
best, bestp = None, 1e9
for lam in LAMS:
    for cap in CAPS:
        for g in GATES:
            p = pooled_from_resids([apply_corr(PP[w], lam, cap, g) for w in allw])
            if p < bestp:
                bestp, best = p, (lam, cap, g)
b0 = pooled_from_resids([PP[w]["base_err"] for w in allw])
print(f"  base={b0:.3f}  oracle-best={bestp:.3f} @ {best}  delta={bestp-b0:+.3f}")
print("  (oracle picks lam=0 i.e. NO correction -> nothing beats not correcting)" if best[0] == 0 else "")
