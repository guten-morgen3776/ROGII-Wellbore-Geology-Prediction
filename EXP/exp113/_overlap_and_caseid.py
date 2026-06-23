import numpy as np, pandas as pd
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from collections import defaultdict, Counter
from itertools import combinations

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv")
grp = df.grp.values
gsize = df.grp.value_counts()
singletons = set(gsize[gsize==1].index.tolist())
ps = df[["ps_x","ps_y"]].values
psz = df[["ps_x","ps_y","ps_z"]].values
mid = df[["x_mid","y_mid"]].values

# ============ (1) SPATIAL OVERLAP: group A wells inside group B convex hull at SAME depth ============
# Build per-group point clouds (use full trajectory: heel, mid, toe, ps) in XY
def grp_pts_xy(g):
    sub = df[df.grp==g]
    pts=[]
    for col in [("x_heel","y_heel"),("x_mid","y_mid"),("x_toe","y_toe"),("ps_x","ps_y")]:
        pts.append(sub[[col[0],col[1]]].values)
    return np.vstack(pts)

groups = [g for g in sorted(df.grp.unique()) if g not in singletons]
# depth (z_mid) per group range
def grp_z(g):
    sub=df[df.grp==g]
    return sub.z_mid.min(), sub.z_mid.max()

print("=== Pairwise XY convex-hull OVERLAP + depth overlap (non-singleton groups) ===")
overlap_pairs=[]
hulls={}
for g in groups:
    pts=grp_pts_xy(g)
    if len(pts)>=3:
        try: hulls[g]=Delaunay(pts)
        except: hulls[g]=None
    else: hulls[g]=None

for a,b in combinations(groups,2):
    # how many of group a's PS points fall inside group b's XY hull, and vice versa
    cnt_ab=cnt_ba=0
    if hulls[b] is not None:
        cnt_ab = (hulls[b].find_simplex(df[df.grp==a][["ps_x","ps_y"]].values)>=0).sum()
    if hulls[a] is not None:
        cnt_ba = (hulls[a].find_simplex(df[df.grp==b][["ps_x","ps_y"]].values)>=0).sum()
    if cnt_ab+cnt_ba>0:
        za=grp_z(a); zb=grp_z(b)
        zov = max(0, min(za[1],zb[1])-max(za[0],zb[0]))
        overlap_pairs.append((a,b,cnt_ab,cnt_ba,zov,za,zb))

overlap_pairs.sort(key=lambda x:-(x[2]+x[3]))
print(f"{'pair':>12} {'a_in_b':>7} {'b_in_a':>7} {'z_overlap_ft':>12}  z_a            z_b")
for a,b,ab,ba,zov,za,zb in overlap_pairs[:25]:
    print(f"  {{{a:>2},{b:>2}}}   {ab:>7} {ba:>7} {zov:>12.0f}  ({za[0]:.0f},{za[1]:.0f})  ({zb[0]:.0f},{zb[1]:.0f})")

# Cross reference: which overlap pairs are ALSO the error pairs?
error_pairs = {(1,7),(3,13),(13,16),(9,26),(3,6),(11,14),(0,30),(15,40),(28,36),(1,13),(14,37)}
error_pairs = set(tuple(sorted(p)) for p in error_pairs)
ov_pairset = set(tuple(sorted((a,b))) for a,b,ab,ba,zov,za,zb in overlap_pairs if ab+ba>=1)
print(f"\nerror pairs that ALSO show XY hull embedding + depth: ")
for p in sorted(error_pairs):
    in_ov = p in ov_pairset
    # find z overlap
    zo=None
    for a,b,ab,ba,zov,za,zb in overlap_pairs:
        if tuple(sorted((a,b)))==p: zo=zov
    print(f"  {p}: hull_overlap={in_ov} z_overlap_ft={zo}")

# ============ (2) case-id hex correlation with residual ============
print("\n=== (2) case-id structure ===")
# Is case a hex string? sort order, prefix grouping?
df['case_int'] = df['case'].apply(lambda s: int(s,16))
# does case correlate with grp at all?
# Spearman between case_int rank and grp
from scipy.stats import spearmanr
rho,p = spearmanr(df.case_int, df.grp)
print(f"spearman(case_int, grp) = {rho:.3f} (p={p:.3g})")
# Are wells in same group contiguous in case_int order?
order = df.sort_values('case_int').reset_index()
# count runs: consecutive same-grp
runs=1
for i in range(1,len(order)):
    if order.grp[i]!=order.grp[i-1]: runs+=1
print(f"runs of same-grp in case_int order = {runs} (random expectation ~ {773*(1-1/54):.0f}, perfect blocks=54)")

# residual flag: was this well a 1NN error?
tree=cKDTree(ps); d,idx=tree.query(ps,k=2); pred=grp[idx[:,1]]
df['resid'] = (pred!=grp).astype(int)
# does case_int prefix (first hex digit/byte) correlate with resid?
df['case_hi'] = df['case'].str[:2]
print("\nresid rate by first byte of case (top by count):")
tb = df.groupby('case_hi').agg(n=('resid','size'), resid=('resid','mean'))
print(tb.sort_values('n',ascending=False).head(8).to_string())
print(f"overall resid rate = {df.resid.mean():.3f}")

# correlate other numeric columns with resid
print("\n=== correlation of available columns with residual flag ===")
numcols=['lat_len','azimuth','tvt_min','tvt_max','gr_mean','tw_span','tw_n','tw_gr_mean','ps_z','n','n_eval']
for c in numcols:
    if c in df:
        r=np.corrcoef(df[c].fillna(df[c].median()), df.resid)[0,1]
        print(f"  corr(resid, {c}) = {r:+.3f}")
