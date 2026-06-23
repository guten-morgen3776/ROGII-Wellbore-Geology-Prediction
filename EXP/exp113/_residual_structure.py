import numpy as np, pandas as pd
from scipy.spatial import ConvexHull, Delaunay
from collections import defaultdict, Counter

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv")
N = len(df)
print(f"N wells={N}, groups={df.grp.nunique()}")

# group sizes
gsize = df.grp.value_counts()
print("group size distribution:")
print(gsize.describe())
singletons = gsize[gsize==1].index.tolist()
print(f"singleton groups: {len(singletons)} -> {sorted(singletons)}")

# ---- Feature anchors ----
def anchor(name):
    return df[[f"{name}_x", f"{name}_y"]].values
ps = df[["ps_x","ps_y"]].values
mid = df[["x_mid","y_mid"]].values
heel = df[["x_heel","y_heel"]].values
psz = df[["ps_x","ps_y","ps_z"]].values
grp = df.grp.values

# ---- LOO 1NN on ps_xy (the 90.9% method) ----
from scipy.spatial import cKDTree
def loo_1nn(X, grp):
    tree = cKDTree(X)
    # query 2 nearest (self + nearest other)
    d,idx = tree.query(X, k=2)
    pred = grp[idx[:,1]]
    return pred

pred = loo_1nn(ps, grp)
correct = pred==grp
print(f"\nLOO-1NN ps_xy recovery = {correct.mean():.4f}")
errors = np.where(~correct)[0]
print(f"# errors = {len(errors)}")
# remove singletons (structurally unrecoverable)
nonsing = ~df.grp.isin(singletons).values
print(f"recovery on non-singleton = {correct[nonsing].mean():.4f}")

# Identify the residual errors that are NOT singletons
err_nonsing = [i for i in errors if grp[i] not in singletons]
print(f"non-singleton errors = {len(err_nonsing)}")

# ---- (1) Spatially overlapping group PAIRS ----
# For each well, find its nearest OTHER-group neighbor; record (own_grp, neighbor_grp)
tree = cKDTree(ps)
d,idx = tree.query(ps, k=10)  # 10 nearest
# For misclassified wells, the predicted (wrong) group:
print("\n=== Confusion among errors (own_grp -> assigned/nearest wrong grp) ===")
conf = Counter()
for i in err_nonsing:
    conf[(grp[i], pred[i])] += 1
# show pairs sorted by count
for (a,b),c in sorted(conf.items(), key=lambda x:-x[1]):
    print(f"  grp{a} -> grp{b}: {c}")

# Symmetric pair structure: are errors reciprocal (A->B and B->A)?
print("\n=== Reciprocal pair check (interleaving) ===")
pairset = defaultdict(int)
for (a,b),c in conf.items():
    key = tuple(sorted((a,b)))
    pairset[key]+=c
recip=[]
for (a,b),c in conf.items():
    if (b,a) in conf:
        recip.append((a,b))
print(f"reciprocal directed pairs: {sorted(set(tuple(sorted(p)) for p in recip))}")
print("\ntop combined unordered pairs (sum both directions):")
for (a,b),c in sorted(pairset.items(), key=lambda x:-x[1])[:15]:
    print(f"  {{{a},{b}}}: {c} errors")

# ---- How concentrated? entropy of error pairs ----
total_err = len(err_nonsing)
pair_counts = np.array(sorted(pairset.values(), reverse=True))
print(f"\ntotal non-singleton errors={total_err}, distinct unordered pairs={len(pairset)}")
print(f"top pair share={pair_counts[0]/total_err:.2%}, top3={pair_counts[:3].sum()/total_err:.2%}, top5={pair_counts[:5].sum()/total_err:.2%}")
