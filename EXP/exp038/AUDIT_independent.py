"""
INDEPENDENT audit of the tamed-dense stack-blend gain claim.
Written from scratch — does NOT import exp038's tame_dense.py.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
CAP = 100.0
BLEND_L = 40000.0

# ---------------------------------------------------------------- load
z = np.load(ROOT / "EXP/exp034/exp034_components.npz", allow_pickle=True)
sel = z["sel_delta"].astype(np.float64)
uk = z["uk_delta"].astype(np.float64)
y_npz = z["target"].astype(np.float64)
well_npz = z["well"].astype(str)

d = pd.read_parquet(ROOT / "EXP/exp038/method_preds.parquet")
y_pq = d["target"].to_numpy(np.float64)
well_pq = d["well"].to_numpy().astype(str)
dd = d["m__tvt_dense50_d"].to_numpy(np.float64)
cloud = d["m__cloud_comb_d"].to_numpy(np.float64)
dense_rmse = d["dense_rmse"].to_numpy(np.float64)
dxy = d["dxy"].to_numpy(np.float64)

# ---------------------------------------------------------------- STEP 1: alignment
print("="*70)
print("STEP 1: ROW ALIGNMENT")
print("="*70)
print(f"  npz rows={len(y_npz)}  parquet rows={len(y_pq)}")
print(f"  well arrays identical : {np.array_equal(well_npz, well_pq)}")
# target dtype is float32 in both sources -> compare with tolerance after f64 cast
tgt_exact = np.array_equal(y_npz, y_pq)
tgt_close = np.allclose(y_npz, y_pq, atol=1e-6, rtol=0)
print(f"  target arrays exact   : {tgt_exact}")
print(f"  target arrays allclose: {tgt_close}  (max abs diff={np.max(np.abs(y_npz-y_pq)):.2e})")
y = y_pq  # use parquet target as the canonical
assert np.array_equal(well_npz, well_pq)
well = well_pq

# ---------------------------------------------------------------- helpers
def pooled(delta):
    delta = np.asarray(delta, np.float64)
    return float(np.sqrt(np.mean((delta - y) ** 2)))

print(f"\n  flat persistence pooled = {pooled(np.zeros_like(y)):.4f}  (checksum 15.9099)")

# ---------------------------------------------------------------- taming
damp = np.clip(1.0 - (dense_rmse - 3.0) / 20.0, 0.2, 1.0)
blend = np.exp(-dxy / BLEND_L)
tamed = damp * blend * np.clip(dd, -CAP, CAP)
print(f"  raw dense50 pooled      = {pooled(dd):.4f}")
print(f"  tamed dense pooled      = {pooled(tamed):.4f}")

# ---------------------------------------------------------------- groups
gdf = pd.read_csv(ROOT / "EDA/typewell_groups.csv").drop_duplicates("case")
gmap = gdf.set_index("case")["typewell_group"]
grp = pd.Series(well).map(gmap).fillna(-1).to_numpy()
n_unmapped = int((grp == -1).sum())
print(f"\n  rows mapped to a group  : {(grp!=-1).sum()}  unmapped: {n_unmapped}")
print(f"  unique wells in data    : {pd.unique(well).size}")
print(f"  unique groups present   : {pd.unique(grp[grp!=-1]).size}")

# ---------------------------------------------------------------- CV machinery
def grouped_cv_lstsq(X, splitter, ridge=0.0):
    """no-intercept LS (optionally ridge) combiner, pooled OOF RMSE."""
    X = X if X.ndim > 1 else X.reshape(-1, 1)
    oof = np.zeros_like(y)
    for tr, va in splitter:
        Xt = X[tr]
        if ridge > 0:
            A = Xt.T @ Xt + ridge * np.eye(Xt.shape[1])
            coef = np.linalg.solve(A, Xt.T @ y[tr])
        else:
            coef, *_ = np.linalg.lstsq(Xt, y[tr], rcond=None)
        oof[va] = X[va] @ coef
    return pooled(oof)

def insample(X):
    X = X if X.ndim > 1 else X.reshape(-1, 1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return pooled(X @ coef), coef

# default 5-fold GroupKFold (matches exp038)
gkf5 = list(GroupKFold(n_splits=5).split(np.zeros((len(y),1)), y, groups=grp))

base = np.c_[sel, uk]
Xbase = base
Xtamed = np.c_[sel, uk, tamed]
Xraw = np.c_[sel, uk, dd]
Xcloud = np.c_[sel, uk, cloud]
Xcomb = np.c_[sel, uk, cloud, tamed]

# ---------------------------------------------------------------- STEP 2: reproduce headline
print("\n" + "="*70)
print("STEP 2: REPRODUCE HEADLINE (5-fold GroupKFold over typewell_group)")
print("="*70)
b = grouped_cv_lstsq(Xbase, gkf5)
t = grouped_cv_lstsq(Xtamed, gkf5)
r = grouped_cv_lstsq(Xraw, gkf5)
c = grouped_cv_lstsq(Xcloud, gkf5)
cc = grouped_cv_lstsq(Xcomb, gkf5)
print(f"  lin2 base [sel,uk]            {b:.4f}   (claim 8.612)")
print(f"  lin2 + tamed dense           {t:.4f}   (claim 8.573)  gain={t-b:+.4f} (claim -0.039)")
print(f"  lin2 + raw dense             {r:.4f}                 gain={r-b:+.4f} (claim -0.024)")
print(f"  lin2 + cloud_comb            {c:.4f}                 gain={c-b:+.4f}")
print(f"  lin2 + cloud + tamed dense   {cc:.4f}                 gain={cc-b:+.4f}")

# ---------------------------------------------------------------- STEP 3: robustness
print("\n" + "="*70)
print("STEP 3: ROBUSTNESS — vary CV; report gain (tamed) spread")
print("="*70)

gains = []
def report(label, splitter, ridge=0.0):
    bb = grouped_cv_lstsq(Xbase, splitter, ridge)
    tt = grouped_cv_lstsq(Xtamed, splitter, ridge)
    g = tt - bb
    gains.append(g)
    print(f"  {label:42s} base={bb:.4f} tamed={tt:.4f} gain={g:+.4f}")
    return g

# n_splits sweep with GroupKFold
for ns in [3, 5, 10]:
    sp = list(GroupKFold(n_splits=ns).split(np.zeros((len(y),1)), y, groups=grp))
    report(f"GroupKFold n_splits={ns}", sp)

# KFold-by-group with shuffling & different group orderings (random_state)
unique_groups = np.array(sorted(pd.unique(grp[grp!=-1])))
def kfold_by_group(n_splits, seed):
    """assign each group to a fold via shuffled KFold over the GROUP ids."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for gtr_idx, gva_idx in kf.split(unique_groups):
        gtr = set(unique_groups[gtr_idx].tolist())
        gva = set(unique_groups[gva_idx].tolist())
        tr = np.where(np.isin(grp, list(gtr)))[0]
        va = np.where(np.isin(grp, list(gva)))[0]
        splits.append((tr, va))
    return splits

for seed in [0, 1, 7, 42, 123]:
    sp = kfold_by_group(5, seed)
    report(f"KFold-by-group n=5 shuffle seed={seed}", sp)

# n=10 shuffled group kfold too
for seed in [0, 42]:
    sp = kfold_by_group(10, seed)
    report(f"KFold-by-group n=10 shuffle seed={seed}", sp)

# small ridge
for rg in [1e-3, 1e-2, 1e-1]:
    report(f"GroupKFold n=5 + ridge={rg:g}", gkf5, ridge=rg)

gains = np.array(gains)
print(f"\n  GAIN SUMMARY across {len(gains)} CV variants:")
print(f"    mean={gains.mean():+.4f}  median={np.median(gains):+.4f}")
print(f"    min ={gains.min():+.4f}  max={gains.max():+.4f}  std={gains.std():.4f}")
print(f"    all negative (improving)? {bool((gains<0).all())}")

# in-sample upper bound
isb, _ = insample(Xbase)
ist, ct = insample(Xtamed)
print(f"\n  IN-SAMPLE (no CV) upper bound:")
print(f"    base={isb:.4f} tamed={ist:.4f} gain={ist-isb:+.4f}  coef={ct}")

# ---------------------------------------------------------------- STEP 4: leak audit
print("\n" + "="*70)
print("STEP 4: LEAK AUDIT — typewell duplication micro-leak")
print("="*70)

# How many distinct wells per group? how big are groups?
gw = pd.DataFrame({"well": well, "grp": grp}).drop_duplicates()
sizes = gw[gw.grp!=-1].groupby("grp")["well"].nunique()
print(f"  groups: {len(sizes)}  wells/group: min={sizes.min()} median={sizes.median():.0f} "
      f"max={sizes.max()} mean={sizes.mean():.1f}")
print(f"  singleton groups (1 well): {(sizes==1).sum()}")

# The micro-leak relevant to the OFFSET deltas: deltas are LOO (self well excluded)
# but a duplicate well sharing the same typewell could leak into another fold.
# For the COMBINER fit, what matters is whether a row's group appears in BOTH
# train and val. Grouped CV by construction prevents that. Verify:
leak_rows = 0
for tr, va in gkf5:
    gtr = set(grp[tr].tolist()); gva = set(grp[va].tolist())
    leak_rows += len(gtr & gva)
print(f"  grouped CV: #group-ids appearing in both train&val (should be 0): {leak_rows}")

# But: do the DELTAS themselves carry cross-group leakage? The offset predictors
# (uk/dense/cloud) use spatially-near OFFSET wells. If a near offset well is in a
# different typewell_group, the delta for a val row was computed using info that
# is in the combiner's TRAIN fold. That is a *feature-construction* leak, not a
# combiner-fit leak, and it is IDENTICAL for base and for tamed-dense -> it
# cannot manufacture a *differential* gain. Quantify how isolated groups are
# spatially is out of scope (no XY here), but note the logic.

# Sanity: is the gain driven by a handful of groups? Per-group delta-SSE of
# adding tamed dense, using the FULL-fit coefficients (in-sample) decomposition.
_, ct = insample(Xtamed)
_, cb = insample(Xbase)
pred_t = Xtamed @ ct
pred_b = Xbase @ cb
se_t = (pred_t - y)**2
se_b = (pred_b - y)**2
dfres = pd.DataFrame({"grp": grp, "se_t": se_t, "se_b": se_b})
g_sse = dfres[dfres.grp!=-1].groupby("grp").agg(n=("se_t","size"),
                                                sse_t=("se_t","sum"),
                                                sse_b=("se_b","sum"))
g_sse["d_sse"] = g_sse["sse_t"] - g_sse["sse_b"]  # negative = tamed helps
tot_n = g_sse["n"].sum()
# contribution of each group to the pooled-MSE change
g_sse["dMSE_contrib"] = g_sse["d_sse"]/tot_n
g_sse = g_sse.sort_values("dMSE_contrib")
print("\n  Per-group in-sample MSE contribution of tamed dense (most-helped first):")
print(g_sse.head(6)[["n","dMSE_contrib"]].to_string())
print("  (most-hurt):")
print(g_sse.tail(4)[["n","dMSE_contrib"]].to_string())
helped = (g_sse["d_sse"]<0).sum(); hurt = (g_sse["d_sse"]>0).sum()
print(f"  groups helped={helped}  hurt={hurt}")
top1_frac = g_sse["dMSE_contrib"].iloc[0] / g_sse["dMSE_contrib"].sum()
print(f"  fraction of total in-sample MSE-gain from single most-helped group: {top1_frac:.2%}")

# ---------------------------------------------------------------- coefficient on tamed
print("\n" + "="*70)
print("STEP 5: combiner coefficient on tamed dense (is it tiny?)")
print("="*70)
for nm, X in [("base[sel,uk]", Xbase), ("+tamed", Xtamed), ("+raw", Xraw), ("+cloud", Xcloud)]:
    rm, coef = insample(X)
    print(f"  {nm:14s} coef={np.round(coef,4)}  insample={rm:.4f}")
