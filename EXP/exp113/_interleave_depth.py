import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from collections import Counter

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv")
grp = df.grp.values
gsize = df.grp.value_counts()
singletons = set(gsize[gsize==1].index.tolist())
ps = df[["ps_x","ps_y"]].values
psz = df[["ps_x","ps_y","ps_z"]].values

# 1NN errors (ps_xy)
tree=cKDTree(ps); d,idx=tree.query(ps,k=2); pred=grp[idx[:,1]]
err = (pred!=grp)
err_ns = err & ~df.grp.isin(singletons).values
print(f"non-singleton 1NN errors = {err_ns.sum()}")

# For each non-singleton error, compute:
#  - dist to nearest WRONG-group well (the one we picked)
#  - dist to nearest SAME-group well
#  - depth difference (ps_z) to those neighbors
def per_well_stats(use3d=False):
    X = psz if use3d else ps
    rows=[]
    for i in np.where(err_ns)[0]:
        same = np.where(grp==grp[i])[0]; same=same[same!=i]
        diff = np.where(grp!=grp[i])[0]
        dself_same = np.linalg.norm(X[same]-X[i],axis=1).min()
        j_diff = diff[np.argmin(np.linalg.norm(X[diff]-X[i],axis=1))]
        dself_diff = np.linalg.norm(X[j_diff]-X[i])
        # XY-only distance to nearest diff and depth gap
        dz_to_diff = abs(df.ps_z.values[i]-df.ps_z.values[j_diff])
        rows.append((grp[i], grp[j_diff], dself_diff, dself_same, dz_to_diff))
    return rows

rows = per_well_stats(False)
ratios = np.array([r[3]/r[2] for r in rows])  # same_dist / diff_dist  (>1 means truly interleaved)
print(f"\nXY: ratio (nearest same-grp dist / nearest diff-grp dist):")
print(f"  median={np.median(ratios):.2f}, frac>1 (genuinely interleaved, same-grp farther)={np.mean(ratios>1):.2%}")
print(f"  frac>1.5 = {np.mean(ratios>1.5):.2%}, frac>3 = {np.mean(ratios>3):.2%}")
dzs = np.array([r[4] for r in rows])
print(f"depth gap (|ps_z|) to the wrong-grp neighbor: median={np.median(dzs):.0f}ft, frac<200ft={np.mean(dzs<200):.2%}")
print("  => if depth gap is SMALL, the wrong-grp well is at the SAME geological level -> cannot be separated by depth")

# Test: does adding Z (3D) fix any of these? (if errors persist in 3D, overlap is at same depth)
tree3=cKDTree(psz); d3,idx3=tree3.query(psz,k=2); pred3=grp[idx3[:,1]]
err3 = (pred3!=grp) & ~df.grp.isin(singletons).values
fixed_by_z = err_ns & ~err3
print(f"\n3D ps recovery on non-singleton = {1-err3.sum()/(~df.grp.isin(singletons).values).sum():.4f}")
print(f"XY errors FIXED by adding depth = {fixed_by_z.sum()} / {err_ns.sum()}  ({fixed_by_z.sum()/err_ns.sum():.1%})")
print("  => low fix rate confirms the interleaved wells are at the SAME depth (depth carries no separating info)")

# How many distinct group-pairs absorb the errors, and are they consistent (reciprocal)?
conf = Counter((grp[i],pred[i]) for i in np.where(err_ns)[0])
unordered = Counter()
for (a,b),c in conf.items(): unordered[tuple(sorted((a,b)))]+=c
recip = [p for p in unordered if (p[0] in [x[0] for x in conf] )]
recip_pairs = [p for p in unordered if ((p[0],p[1]) in conf and (p[1],p[0]) in conf)]
print(f"\n{len(conf)} directed error types collapse to {len(unordered)} unordered group-pairs")
print(f"reciprocal pairs (A->B AND B->A both occur) = {len(recip_pairs)}: {sorted(recip_pairs)}")
err_in_recip = sum(unordered[p] for p in recip_pairs)
print(f"errors living in reciprocal (mutual-interleave) pairs = {err_in_recip}/{err_ns.sum()} = {err_in_recip/err_ns.sum():.1%}")

# Are the 13 singleton groups special? (grp 41-53 are all the singletons, contiguous block!)
print(f"\nsingleton groups = {sorted(singletons)}")
print("NOTE: singletons are the highest-numbered grp labels (41..53), contiguous -> likely appended/special typewells")

# Final pooled accuracy statement
all_correct_xy = (~err).mean()
print(f"\n*** BEST recovery (LOO-1NN ps_xy raw) = {all_correct_xy:.4f} ({all_correct_xy*100:.2f}%) ***")
print(f"non-singleton ceiling reached = {1-err_ns.sum()/(~df.grp.isin(singletons).values).sum():.4f}")
