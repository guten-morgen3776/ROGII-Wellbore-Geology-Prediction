"""
exp152 data-structure detour: typewell-GROUP common-datum pooling for the dominant
between-well LEVEL OFFSET.

Seed (from workflow): exp112 established that wells sharing a typewell form a compact
field sharing a COMMON BOTTOM TVT DATUM. Test: can a leak-free group-level estimate
(from OTHER wells in the group only) reduce the dominant between-well error?

All on honest 773-well OOF via shared harness (delta space, persistence=15.9099).
Result: NO-GO. Residual per-well level offsets do NOT pool by group.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H
import numpy as np, pandas as pd
from scipy.stats import spearmanr

D = H.load()
well, group, target = D["well"], D["group"], D["target"]
dz, md = D["dz"], D["md_since"]
assert abs(H.rmse(np.zeros_like(target), target) - 15.9099) < 1e-3
base = 0.65 * D["proj_aug"] + 0.35 * D["u2net_ks"]  # headline blend 7.977
print("groups:", len(pd.unique(group)), "| base blend RMSE:", round(H.rmse(base, target), 4))


def per_well_offset(pred):
    e = pred - target
    df = pd.DataFrame({"w": well, "g": group, "e": e})
    pw = df.groupby(["g", "w"])["e"].mean().reset_index()
    return pw


# (1) Is the residual offset correlated WITHIN a group? (leave-one-out group mean)
print("\n=== (1) LOO-group-mean predicts own residual offset? ===")
for name in ["proj_aug", "blend", "u2net_ks", "hgb_top50"]:
    pw = per_well_offset(D[name])
    gsum = pw.groupby("g")["e"].transform("sum")
    gcnt = pw.groupby("g")["e"].transform("count")
    loo = (gsum - pw["e"]) / (gcnt - 1)
    m = gcnt > 1
    c = np.corrcoef(pw["e"][m], loo[m])[0, 1]
    r2 = 1 - np.sum((pw["e"][m] - loo[m]) ** 2) / np.sum(pw["e"][m] ** 2)
    print(f"  {name:10s} corr_LOOgrp {c:+.3f}  leakfree_R2 {r2:+.3f}")
# persistence (offset == raw missed level)
pw = per_well_offset(np.zeros_like(target))
gsum = pw.groupby("g")["e"].transform("sum"); gcnt = pw.groupby("g")["e"].transform("count")
loo = (gsum - pw["e"]) / (gcnt - 1); m = gcnt > 1
print(f"  {'persist':10s} corr_LOOgrp {np.corrcoef(pw['e'][m], loo[m])[0,1]:+.3f}")

# (2) Apply leak-free shrink of each well's predicted LEVEL toward its group level.
print("\n=== (2) Shrink well level toward group level (leak-free) ===")
df = pd.DataFrame({"w": well, "g": group, "p": base})
pw = df.groupby(["g", "w"])["p"].mean().reset_index()
gsum = pw.groupby("g")["p"].transform("sum"); gcnt = pw.groupby("g")["p"].transform("count")
loo = (gsum - pw["p"]) / (gcnt - 1)
loomap = dict(zip(pw["w"], loo)); ownmap = dict(zip(pw["w"], pw["p"])); cntmap = dict(zip(pw["w"], gcnt))
loo_arr = np.array([loomap[w] for w in well]); own_arr = np.array([ownmap[w] for w in well])
multi = np.array([cntmap[w] > 1 for w in well])
for a in [0.0, 0.05, 0.1, 0.2, 0.5]:
    corr = np.where(multi, a * (loo_arr - own_arr), 0.0)
    print(f"  alpha {a:4}: rmse {H.rmse(base + corr, target):.4f}")

# (3) Any leak-free geometric predictor of the residual offset within group?
print("\n=== (3) within-group offset vs leak-free geometry ===")
e = base - target
dfo = pd.DataFrame({"w": well, "g": group, "e": e, "dz": dz, "md": md})
pwo = dfo.groupby(["g", "w"]).agg(off=("e", "mean"), n=("e", "size"),
                                  dz=("dz", "mean"), md=("md", "max")).reset_index()
pwo["off_c"] = pwo["off"] - pwo.groupby("g")["off"].transform("mean")
m = pwo["n"] > 1
for col in ["dz", "md"]:
    cc = pwo[col] - pwo.groupby("g")[col].transform("mean")
    print(f"  within-group spearman(offset, {col}): {spearmanr(pwo['off_c'][m], cc[m]).statistic:+.3f}")

print("\nCONCLUSION: group-datum pooling is NO-GO. Residual per-well level offset is "
      "idiosyncratic (corr_LOOgrp~0, leakfree_R2<0); shrinking toward group level only "
      "hurts (each well sits at a different slice on the regional dip). The shared common "
      "datum is already carried by the typewell reference inside every arm; the residual "
      "is the irreducible cross-well surface mismatch (exp105/106/141).")
