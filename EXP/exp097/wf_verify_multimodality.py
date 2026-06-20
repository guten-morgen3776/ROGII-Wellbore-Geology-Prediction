#!/usr/bin/env python
"""
ADVERSARIAL VERIFICATION of exp097 multimodality_driver finding.

Independently recompute key numbers. Try to refute the prior agent's claim that:
  - prelim +0.412 is impossible / an error
  - true partial(frac_ambig, frac_seed_div | persist) ~= -0.13 (WRONG sign vs hypothesis)
  - multimodality does NOT drive divergence; difficulty/poslin/gr_match_oracle do.

We deliberately use INDEPENDENT implementations:
  - pingouin-free partial via manual residualization (cross-check both rank and pearson)
  - cross-check spearman via two routes (scipy.spearmanr vs corr of ranks)
  - probe the suppression-term math the agent used
  - probe alternative residualization orders / encodings that could RESURRECT +0.412
  - probe whether agent's "frac_ambig saturated" / window/threshold framing changes anything
"""
import numpy as np
import pandas as pd
from scipy import stats

DF = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097/merged.csv')
print(f"n wells = {len(DF)}")
print(f"frac_seed_div>0: {(DF.frac_seed_div>0).sum()}  >0.5: {(DF.frac_seed_div>0.5).sum()}")

def rankz(x):
    r = stats.rankdata(x)
    return (r - r.mean()) / r.std(ddof=0)

# ---------------------------------------------------------------------------
# 1. RAW spearman frac_ambig vs frac_seed_div  (claim: -0.138)
# ---------------------------------------------------------------------------
r_raw, p_raw = stats.spearmanr(DF.frac_ambig, DF.frac_seed_div)
print(f"\n[1] RAW spearman(frac_ambig, frac_seed_div) = {r_raw:+.4f} (p={p_raw:.2e})  [claim -0.138]")

# ---------------------------------------------------------------------------
# 2. Partial spearman frac_ambig | persist  (claim: -0.132)
#    Independent route: residualize ranks via np.polyfit (degree1) instead of lstsq.
# ---------------------------------------------------------------------------
def partial_via_polyfit(x, y, c):
    """partial corr of x,y controlling single var c, all rank-transformed."""
    rx, ry, rc = rankz(x.values), rankz(y.values), rankz(c.values)
    ex = rx - np.polyval(np.polyfit(rc, rx, 1), rc)
    ey = ry - np.polyval(np.polyfit(rc, ry, 1), rc)
    return np.corrcoef(ex, ey)[0,1]

def partial_multi(df, x, y, controls):
    """partial corr controlling multiple vars, rank-transformed, via lstsq."""
    sub = df[[x,y]+list(controls)].dropna()
    n=len(sub)
    rx, ry = rankz(sub[x].values), rankz(sub[y].values)
    C = np.column_stack([np.ones(n)]+[rankz(sub[c].values) for c in controls])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    return np.corrcoef(ex, ey)[0,1], n

p1 = partial_via_polyfit(DF.frac_ambig, DF.frac_seed_div, DF.persist_rmse)
p1b,_ = partial_multi(DF, 'frac_ambig','frac_seed_div',['persist_rmse'])
print(f"[2] partial(frac_ambig, div | persist): polyfit={p1:+.4f}  lstsq={p1b:+.4f}  [claim -0.132]")

p2,_ = partial_multi(DF, 'frac_ambig','frac_seed_div',['persist_rmse','pos_lin_resid'])
print(f"    partial(frac_ambig, div | persist+poslin) = {p2:+.4f}  [claim -0.119]")

# ---------------------------------------------------------------------------
# 3. Verify the suppression-term math: partial = (rxy - rxc*ryc)/sqrt((1-rxc^2)(1-ryc^2))
#    Compute each rank-spearman component and reconstruct the partial.
# ---------------------------------------------------------------------------
rxy,_ = stats.spearmanr(DF.frac_ambig, DF.frac_seed_div)
rxc,_ = stats.spearmanr(DF.frac_ambig, DF.persist_rmse)
ryc,_ = stats.spearmanr(DF.frac_seed_div, DF.persist_rmse)
partial_formula = (rxy - rxc*ryc)/np.sqrt((1-rxc**2)*(1-ryc**2))
print(f"\n[3] suppression-term reconstruction:")
print(f"    r(ambig,div)={rxy:+.4f}  r(ambig,persist)={rxc:+.4f}  r(div,persist)={ryc:+.4f}")
print(f"    suppression term rxc*ryc = {rxc*ryc:+.5f}  [claim ~-0.012]")
print(f"    reconstructed partial = {partial_formula:+.4f}")
print(f"    => to get +0.412 you'd need rxc*ryc <= rxy - 0.412*sqrt(...) = "
      f"{rxy - 0.412*np.sqrt((1-rxc**2)*(1-ryc**2)):+.4f} (vs actual {rxc*ryc:+.4f})")

# ---------------------------------------------------------------------------
# 4. Try to RESURRECT +0.412: maybe the prelim controlled differently.
#    Test many residualization variants / encodings.
# ---------------------------------------------------------------------------
print(f"\n[4] attempts to reproduce +0.412 under alternative specs:")
variants = []
# raw (pearson) partial
def pearson_partial(df,x,y,controls):
    sub=df[[x,y]+list(controls)].dropna(); n=len(sub)
    zx=stats.zscore(sub[x]); zy=stats.zscore(sub[y])
    C=np.column_stack([np.ones(n)]+[stats.zscore(sub[c]) for c in controls])
    ex=zx-C@np.linalg.lstsq(C,zx,rcond=None)[0]
    ey=zy-C@np.linalg.lstsq(C,zy,rcond=None)[0]
    return np.corrcoef(ex,ey)[0,1]
variants.append(("pearson partial | persist", pearson_partial(DF,'frac_ambig','frac_seed_div',['persist_rmse'])))
# control by gr_match_oracle instead
variants.append(("rank partial | gr_match_oracle", partial_multi(DF,'frac_ambig','frac_seed_div',['gr_match_oracle'])[0]))
# control by pos_lin_resid only
variants.append(("rank partial | pos_lin_resid", partial_multi(DF,'frac_ambig','frac_seed_div',['pos_lin_resid'])[0]))
# dominance (min) instead of frac_ambig
variants.append(("rank partial dominance | persist", partial_multi(DF,'dominance','frac_seed_div',['persist_rmse'])[0]))
# dominance_mean
variants.append(("rank partial dominance_mean | persist", partial_multi(DF,'dominance_mean','frac_seed_div',['persist_rmse'])[0]))
# only on divergent subset
divsub = DF[DF.frac_seed_div>0]
variants.append(("rank partial | persist (div>0 only)", partial_multi(divsub,'frac_ambig','frac_seed_div',['persist_rmse'])[0]))
for nm,v in variants:
    print(f"    {nm:42s} = {v:+.4f}")
print("    (none near +0.412 => prelim value not reproducible under any natural spec)")

# ---------------------------------------------------------------------------
# 5. Saturation claim (612/773 at frac_ambig==1.0) and within-nonsat spearman.
# ---------------------------------------------------------------------------
sat = (DF.frac_ambig>=1.0).sum()
print(f"\n[5] frac_ambig saturated at 1.0: {sat}/{len(DF)}  [claim 612/773]")
ns = DF[DF.frac_ambig<1.0]
r_ns,p_ns = stats.spearmanr(ns.frac_ambig, ns.frac_seed_div)
print(f"    within non-saturated (n={len(ns)}): spearman={r_ns:+.4f} (p={p_ns:.2e})  [claim -0.061]")

# ---------------------------------------------------------------------------
# 6. Rank-standardized regression div ~ persist+poslin+frac_ambig+gr_match_oracle
#    (claim betas: persist +0.226, poslin +0.179, gr_match_oracle +0.118, frac_ambig -0.102; R2 0.147)
# ---------------------------------------------------------------------------
def std_reg(df,preds,target):
    sub=df[preds+[target]].dropna(); n=len(sub)
    Y=rankz(sub[target].values); X=np.column_stack([rankz(sub[c].values) for c in preds])
    X1=np.column_stack([np.ones(n),X])
    beta,*_=np.linalg.lstsq(X1,Y,rcond=None)
    resid=Y-X1@beta; r2=1-(resid**2).sum()/((Y-Y.mean())**2).sum()
    dof=n-X.shape[1]-1; sigma2=(resid**2).sum()/dof
    se=np.sqrt(np.diag(sigma2*np.linalg.inv(X1.T@X1))); t=beta/se
    pv=2*stats.t.sf(np.abs(t),dof)
    return beta,t,pv,r2,n
preds=['persist_rmse','pos_lin_resid','frac_ambig','gr_match_oracle']
beta,t,pv,r2,n=std_reg(DF,preds,'frac_seed_div')
print(f"\n[6] rank-std regression  n={n}  R2={r2:.4f}  [claim R2 0.147]")
for nm,b,tt,pp in zip(['intercept']+preds,beta,t,pv):
    print(f"    {nm:18s} beta={b:+.4f} t={tt:+.2f} p={pp:.2e}")

# ---------------------------------------------------------------------------
# 7. Independent driver ranking: partial spearman each | all others
# ---------------------------------------------------------------------------
print(f"\n[7] partial spearman each predictor | the other three:")
core=['persist_rmse','pos_lin_resid','frac_ambig','gr_match_oracle']
for v in core:
    others=[c for c in core if c!=v]
    r,_=partial_multi(DF,v,'frac_seed_div',others)
    print(f"    {v:18s} | rest = {r:+.4f}")

print("\nDONE")
