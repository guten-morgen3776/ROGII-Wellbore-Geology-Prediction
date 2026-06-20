#!/usr/bin/env python3
"""Probe the 3 discrepancies vs prior agent's report."""
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

m = pd.read_csv("merged.csv")
easy = pd.read_csv("easy_overmove.csv")

def std(x):
    x = np.asarray(x, float); return (x - np.nanmean(x)) / np.nanstd(x)

# ----------------------------------------------------------------------
# DISCREPANCY 1: the +0.412 "prelim artifact"
# Prior: prelim used "original linear-polyfit residualization"; agent says
# they "reproduced +0.412 exactly". My linfit gave -0.068. Find +0.412.
# ----------------------------------------------------------------------
print("=" * 70)
print("DISCREP 1: hunting for frac_ambig partial = +0.412")
print("=" * 70)
sd = m.dropna(subset=["frac_ambig", "frac_seed_div", "persist_rmse", "pos_range_eval", "pos_lin_resid"])

def resid_linfit(y, x):
    b = np.polyfit(x, y, 1); return y - np.polyval(b, x)

# variant A: residualize on persist_rmse only (what I did)
ra = resid_linfit(sd.frac_ambig.values, sd.persist_rmse.values)
rd = resid_linfit(sd.frac_seed_div.values, sd.persist_rmse.values)
print(f"A) linfit resid on persist (pearson)    = {np.corrcoef(ra,rd)[0,1]:.4f}")

# variant B: multivariate partial via OLS controlling persist+pos_range+pos_lin
def partial_ols(target, given, df, y="frac_seed_div"):
    X = np.column_stack([np.ones(len(df))] + [std(df[g].values) for g in given])
    bt,*_ = np.linalg.lstsq(X, std(df[target].values), rcond=None)
    by,*_ = np.linalg.lstsq(X, std(df[y].values), rcond=None)
    return np.corrcoef(std(df[target].values)-X@bt, std(df[y].values)-X@by)[0,1]
print(f"B) OLS partial | persist                 = {partial_ols('frac_ambig',['persist_rmse'],sd):.4f}")
print(f"C) OLS partial | persist,posrange,poslin = {partial_ols('frac_ambig',['persist_rmse','pos_range_eval','pos_lin_resid'],sd):.4f}")

# variant D: standardized beta coefficient (not partial corr) in full model
allc = ["persist_rmse","pos_range_eval","pos_lin_resid","gr_match_oracle","frac_ambig","frac_argmax_far"]
X = np.column_stack([np.ones(len(sd))]+[std(sd[c].values) for c in allc])
beta,*_ = np.linalg.lstsq(X, std(sd.frac_seed_div.values), rcond=None)
for c,b in zip(allc, beta[1:]):
    print(f"   std beta {c:18s} = {b:+.4f}")

# variant E: regression coefficient on RAW (un-standardized) frac_ambig in
# a 2-var model {persist, frac_ambig} -- could be large because frac_ambig tiny variance
Xr = np.column_stack([np.ones(len(sd)), sd.persist_rmse.values, sd.frac_ambig.values])
br,*_ = np.linalg.lstsq(Xr, sd.frac_seed_div.values, rcond=None)
print(f"E) raw coef frac_ambig in {{persist,fa}} = {br[2]:+.4f}")

# variant F: partial *correlation* of frac_ambig & div given persist, but using
# the SAME polyfit-residual but on standardized cols (maybe sign flips w/ direction)
print(f"F) spearman(fa,div)                      = {stats.spearmanr(sd.frac_ambig,sd.frac_seed_div)[0]:+.4f}")

# ----------------------------------------------------------------------
# DISCREPANCY 2: overmove vs frac_argmax_far
# Prior 0.251, mine 0.058. Check easy-only vs all 310, vs spearman/pearson.
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("DISCREP 2: overmove vs frac_argmax_far")
print("=" * 70)
om = easy.merge(m[["wid","frac_argmax_far","persist_rmse"]], on="wid", how="left").dropna(subset=["overmove","frac_argmax_far"])
print(f"all 310 spearman  = {stats.spearmanr(om.overmove, om.frac_argmax_far)[0]:.4f}")
print(f"all 310 pearson   = {np.corrcoef(om.overmove, om.frac_argmax_far)[0,1]:.4f}")
ome = om[om.grp=="easy"]
print(f"easy only spearman= {stats.spearmanr(ome.overmove, ome.frac_argmax_far)[0]:.4f}")
print(f"easy only pearson = {np.corrcoef(ome.overmove, ome.frac_argmax_far)[0,1]:.4f}")
# maybe they meant move_pred not overmove
print(f"all 310 spearman move_pred vs argmax_far = {stats.spearmanr(om.move_pred, om.frac_argmax_far)[0]:.4f}")

# ----------------------------------------------------------------------
# DISCREPANCY 3: LMG persist_rmse alone = 76.8%? vs my alone/full = 86.9%
# Compute true LMG (Shapley over orderings).
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("DISCREP 3: LMG / Shapley R2 decomposition")
print("=" * 70)
sub = m.dropna(subset=["frac_seed_div"]+allc)
y = std(sub.frac_seed_div.values)
def r2(cols):
    if not cols: return 0.0
    X = np.column_stack([np.ones(len(sub))]+[std(sub[c].values) for c in cols])
    b,*_ = np.linalg.lstsq(X,y,rcond=None)
    p=X@b; return 1-np.sum((y-p)**2)/np.sum((y-np.mean(y))**2)

def lmg(predictors):
    import math
    p=len(predictors); contrib={c:0.0 for c in predictors}
    for c in predictors:
        rest=[x for x in predictors if x!=c]
        for k in range(len(rest)+1):
            for S in combinations(rest,k):
                w = math.factorial(len(S))*math.factorial(p-len(S)-1)/math.factorial(p)
                contrib[c]+= w*(r2(list(S)+[c])-r2(list(S)))
    return contrib
lmg6 = lmg(allc)
tot = sum(lmg6.values())
print(f"LMG total = {tot:.4f}")
diff_grp = sum(lmg6[c] for c in ["persist_rmse","pos_range_eval","pos_lin_resid"])
gr_grp   = sum(lmg6[c] for c in ["gr_match_oracle","frac_ambig","frac_argmax_far"])
print(f"LMG difficulty group = {100*diff_grp/tot:.1f}%  (prior 92.3)")
print(f"LMG GR group         = {100*gr_grp/tot:.1f}%  (prior 7.7)")
print(f"LMG persist_rmse alone = {100*lmg6['persist_rmse']/tot:.1f}%  (prior 76.8)")
for c in allc:
    print(f"   LMG {c:18s} = {100*lmg6[c]/tot:.1f}%")
