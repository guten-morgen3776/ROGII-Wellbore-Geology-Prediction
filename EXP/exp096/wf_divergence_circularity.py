#!/usr/bin/env python
"""exp096 - divergence_circularity
Critically assess the dominant correlate frac_seed_div.
(a) Circularity risk: frac_seed_div and pf_rmse both derive from the SAME 32 seeds.
    Is the link partly mechanical? The ensemble is LIKELIHOOD-WEIGHTED so good seeds
    can dominate. Test empirically whether high frac_seed_div forces high pf_rmse,
    or whether some high-divergence wells still have low pf_rmse.
(b) Is divergence a ROOT cause or a MEDIATOR of M1/M2? What predicts frac_seed_div?
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
N = len(df)
print(f"N wells = {N}")

# ---- sanity: pooled metrics (weight by n_eval) ----
def pooled_rmse(rmse_col):
    w = df["n_eval"].values
    return np.sqrt(np.sum(w * df[rmse_col].values**2) / np.sum(w))
print(f"pooled persist = {pooled_rmse('persist_rmse'):.4f}  pooled PF = {pooled_rmse('pf_rmse'):.4f}")

pf = df["pf_rmse"].values
fd = df["frac_seed_div"].values

print("\n=== overall corr pf ~ frac_seed_div ===")
print(f"pearson  = {pearsonr(pf, fd)[0]:.4f}")
print(f"spearman = {spearmanr(pf, fd)[0]:.4f}")

# distribution of frac_seed_div
print("\n=== frac_seed_div distribution ===")
for thr in [0.0, 0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999]:
    print(f"  frac_seed_div > {thr:5.3f} : {(fd>thr).sum():4d} wells")
print(f"  frac_seed_div == 0 exactly : {(fd==0).sum()} wells")
print(f"  frac_seed_div == 1 exactly : {(fd==1).sum()} wells")

# -------------------------------------------------------------------
# (a) CIRCULARITY / MECHANICAL LINK TEST
# -------------------------------------------------------------------
print("\n" + "="*70)
print("(a) CIRCULARITY: does high frac_seed_div FORCE high pf_rmse?")
print("="*70)

def grp(mask, label):
    sub = df[mask]
    if len(sub)==0:
        print(f"  {label}: n=0")
        return
    print(f"  {label}: n={len(sub):4d}  pf_rmse mean={sub['pf_rmse'].mean():7.3f} "
          f"median={sub['pf_rmse'].median():7.3f} min={sub['pf_rmse'].min():6.3f} "
          f"max={sub['pf_rmse'].max():7.3f}  frac(pf<8)={ (sub['pf_rmse']<8).mean():.3f}")

grp(fd==0,        "div==0          ")
grp((fd>0)&(fd<=0.25), "0<div<=0.25    ")
grp((fd>0.25)&(fd<=0.5), "0.25<div<=0.5 ")
grp(fd>0.5,       "div>0.5         ")
grp(fd>0.75,      "div>0.75        ")
grp(fd>=0.999,    "div>=0.999 (all)")

# KEY: among high-divergence wells, do some still have LOW pf_rmse?
hi = fd > 0.5
print(f"\n  Among frac_seed_div>0.5 ({hi.sum()} wells):")
print(f"    fraction with pf_rmse<8  = {(pf[hi]<8).mean():.4f}  ({(pf[hi]<8).sum()} wells)")
print(f"    fraction with pf_rmse<10 = {(pf[hi]<10).mean():.4f} ({(pf[hi]<10).sum()} wells)")
print(f"    fraction with pf_rmse<12 = {(pf[hi]<12).mean():.4f} ({(pf[hi]<12).sum()} wells)")
print(f"    fraction with pf_rmse<15 = {(pf[hi]<15).mean():.4f} ({(pf[hi]<15).sum()} wells)")
print(f"    pf_rmse range = [{pf[hi].min():.3f}, {pf[hi].max():.3f}]")

hi9 = fd >= 0.999
if hi9.sum() > 0:
    print(f"\n  Among frac_seed_div>=0.999 (ALL 32 seeds diverge, {hi9.sum()} wells):")
    print(f"    fraction with pf_rmse<8  = {(pf[hi9]<8).mean():.4f}")
    print(f"    fraction with pf_rmse<12 = {(pf[hi9]<12).mean():.4f}")
    print(f"    pf_rmse range = [{pf[hi9].min():.3f}, {pf[hi9].max():.3f}]")

# Mechanical-rescue evidence: compare pf_rmse to pf_seed_med and pf_seed_max.
# If ensemble (likelihood weighting) RESCUES, pf_rmse should be << pf_seed_med
# for high-divergence wells (good seeds dominate).
print("\n  --- likelihood-weighting RESCUE check (pf_rmse vs single-seed med/max) ---")
df["pf_vs_seedmed"] = df["pf_rmse"] - df["pf_seed_med"]
df["pf_vs_seedmax"] = df["pf_rmse"] - df["pf_seed_max"]
for label, mask in [("all", np.ones(N,bool)), ("div>0.5", fd>0.5), ("div>=0.999", fd>=0.999)]:
    sub = df[mask]
    if len(sub)==0: continue
    print(f"    {label:12s}: median(pf - seed_med)={sub['pf_vs_seedmed'].median():7.3f}  "
          f"median(pf - seed_max)={sub['pf_vs_seedmax'].median():7.3f}  "
          f"frac(pf<seed_med)={ (sub['pf_rmse']<sub['pf_seed_med']).mean():.3f}")

# How tight is pf_rmse <-> pf_seed_med? If nearly identical, ensemble adds nothing
# and divergence link is highly mechanical.
print(f"\n  corr(pf_rmse, pf_seed_med) pearson = {pearsonr(pf, df['pf_seed_med'])[0]:.4f}")
print(f"  corr(pf_rmse, pf_seed_max) pearson = {pearsonr(pf, df['pf_seed_max'])[0]:.4f}")

# -------------------------------------------------------------------
# (b) ROOT CAUSE vs MEDIATOR: what predicts frac_seed_div?
# -------------------------------------------------------------------
print("\n" + "="*70)
print("(b) ROOT vs MEDIATOR: what predicts frac_seed_div?")
print("="*70)
predictors = ["gr_match_oracle","pos_lin_resid","pos_lin_r2","persist_rmse",
              "eval_md_len","n_eval","pos_extrap_rmse","dip_mismatch","gs",
              "gr_nan_frac_ev","pos_range_eval"]
print("\n  spearman( frac_seed_div ~ X ):")
rows=[]
for c in predictors:
    sr = spearmanr(fd, df[c].values)[0]
    pr = pearsonr(fd, df[c].values)[0]
    rows.append((c,sr,pr))
for c,sr,pr in sorted(rows,key=lambda r:-abs(r[1])):
    print(f"    {c:18s} spearman={sr:+.4f}  pearson={pr:+.4f}")

# For comparison: spearman(pf ~ X) so we can see if divergence has the SAME
# predictor profile as pf (=> restatement) or a DIFFERENT one (=> distinct).
print("\n  COMPARE spearman( pf_rmse ~ X ) [same predictors]:")
rows2=[]
for c in predictors:
    sr = spearmanr(pf, df[c].values)[0]
    rows2.append((c,sr))
for c,sr in sorted(rows2,key=lambda r:-abs(r[1])):
    print(f"    {c:18s} spearman={sr:+.4f}")

# -------------------------------------------------------------------
# (c) MEDIATION / incremental value: does frac_seed_div add over M1+M2?
#     Standardized OLS R^2 with vs without frac_seed_div.
# -------------------------------------------------------------------
print("\n" + "="*70)
print("(c) Incremental R^2: M1+M2 baseline vs +frac_seed_div  (standardized OLS)")
print("="*70)
def std(a):
    a=np.asarray(a,float); return (a-a.mean())/a.std()

def ols_r2(cols):
    X = np.column_stack([std(df[c].values) for c in cols])
    X = np.column_stack([np.ones(N), X])
    y = std(pf)
    beta,_,_,_ = np.linalg.lstsq(X,y,rcond=None)
    yhat = X@beta
    ss_res = np.sum((y-yhat)**2); ss_tot=np.sum((y-y.mean())**2)
    return 1-ss_res/ss_tot, dict(zip(["const"]+cols,beta))

m12 = ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid","persist_rmse","gs"]
r2_base, b_base = ols_r2(m12)
r2_div,  b_div  = ols_r2(m12+["frac_seed_div"])
print(f"  R^2 (M1+M2 proxies, no div) = {r2_base:.4f}")
print(f"  R^2 (+ frac_seed_div)       = {r2_div:.4f}   (delta={r2_div-r2_base:+.4f})")
print(f"  beta(frac_seed_div in full model) = {b_div['frac_seed_div']:+.4f}")

# Also: divergence ALONE
r2_only,_ = ols_r2(["frac_seed_div"])
print(f"  R^2 (frac_seed_div ALONE)   = {r2_only:.4f}")

# Partial: does div predict pf AFTER removing what M1/M2 explain of BOTH?
# Regress pf on M1+M2 -> resid_pf ; regress div on M1+M2 -> resid_div ; corr.
def resid_on(target, cols):
    X = np.column_stack([std(df[c].values) for c in cols]); X=np.column_stack([np.ones(N),X])
    y = std(df[target].values) if isinstance(target,str) else std(target)
    beta,_,_,_=np.linalg.lstsq(X,y,rcond=None)
    return y - X@beta
rpf  = resid_on("pf_rmse", m12)
rdiv = resid_on("frac_seed_div", m12)
print(f"\n  PARTIAL corr(pf, div | M1+M2) = {pearsonr(rpf,rdiv)[0]:.4f}")
print("    (large => div carries pf-info ORTHOGONAL to M1/M2 = a distinct mode)")

print("\nDONE")
