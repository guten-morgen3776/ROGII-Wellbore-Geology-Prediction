#!/usr/bin/env python
"""Deeper adversarial probes:
 A) Is gr_match_oracle's pf-correlation truly 'circular' (shared TRUE-TVT regularity)?
    Test the prior agent's specific circularity claim with a falsifiable design.
 B) Is the divergence 'dominant correlate' partly a seed-tautology? Quantify honest
    (non-seed-derived) ceiling for predicting pf.
 C) M2 reconsidered: pos_range_eval(0.21) & pos_lin_resid(0.196) beat all honest GR.
    Is M2 actually the better-supported mechanism than the prior agent allowed?
"""
import numpy as np, pandas as pd
from scipy import stats

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
N=len(df)
def sp(a,b): return stats.spearmanr(df[a],df[b]).correlation
def stdz(v): return (v-v.mean())/v.std(ddof=0)
y=stdz(df.pf_rmse.values)
def r2(cols):
    X=np.column_stack([np.ones(N)]+[stdz(df[c].values) for c in cols])
    b,*_=np.linalg.lstsq(X,y,rcond=None); return 1-np.sum((y-X@b)**2)/np.sum((y-y.mean())**2)

print("="*70)
print("A) ORACLE CIRCULARITY — falsifiable test")
print("="*70)
# Prior agent says oracle effect is 'circular: shared truth-regularity, partly outcome-derived'.
# A cleaner circularity test: gr_match_oracle = std(obsGR_eval - typewellGR(TRUE TVT_eval)).
# pf_rmse = error vs TRUE TVT. If circular via 'truth regularity', the oracle should
# correlate with OTHER truth-derived difficulty too (pos nonlinearity, true range).
for c in ["pos_lin_resid","pos_range_eval","pos_lin_r2","dip_eval_true","persist_rmse","n_eval","eval_md_len"]:
    print(f"  spearman(gr_match_oracle, {c:>14s}) = {sp('gr_match_oracle',c):+.4f}")
# It is essentially uncorrelated with pos-difficulty (0.03) -> the prior agent's
# 'shared geometric difficulty' wording is WRONG. So WHY does oracle predict pf?
# Decompose: oracle partial on every honest difficulty + seed vars.
R = df[["gr_match_oracle","pf_rmse","persist_rmse","frac_seed_div","pf_seed_med","gs","pos_range_eval","pos_lin_resid"]].rank().values
def partial(xi,yi,ctrl_idx):
    Z=np.column_stack([np.ones(len(R))]+[R[:,k] for k in ctrl_idx])
    bx,*_=np.linalg.lstsq(Z,R[:,xi],rcond=None); by,*_=np.linalg.lstsq(Z,R[:,yi],rcond=None)
    return stats.pearsonr(R[:,xi]-Z@bx, R[:,yi]-Z@by).correlation
# columns: 0 oracle,1 pf,2 persist,3 div,4 seedmed,5 gs,6 posrange,7 posresid
print(f"\n  oracle|pf raw                          = {sp('gr_match_oracle','pf_rmse'):+.4f}")
print(f"  oracle|pf  ctrl gs                     = {partial(0,1,[5]):+.4f}  (oracle beyond honest GR)")
print(f"  oracle|pf  ctrl gs,persist             = {partial(0,1,[5,2]):+.4f}")
print(f"  oracle|pf  ctrl gs,persist,posrange    = {partial(0,1,[5,2,6]):+.4f}")
print(f"  oracle|pf  ctrl seedmed (the ensemble) = {partial(0,1,[4]):+.4f}")
print(f"  oracle|pf  ctrl seedmed,persist        = {partial(0,1,[4,2]):+.4f}")
print("  -> if it survives gs+persist+posrange but dies vs seedmed, oracle acts THROUGH")
print("     the same per-seed RMSE that defines pf => consistent w/ outcome-coupling.")

print()
print("="*70)
print("B) DIVERGENCE: how much is seed-tautology vs honest predictability?")
print("="*70)
# frac_seed_div, pf_seed_med, pf_seed_max are ALL derived from the same 32 single-seed
# runs whose ensemble *is* pf_rmse. They cannot be used to 'predict/pre-empt' a blowup
# without already running PF. So the honest, USABLE predictors are: persist_rmse, gs,
# gr_nan, pos_*, dip_*. Compute the honest ceiling.
honest = ["persist_rmse","gs","gr_nan_frac_ev","pos_lin_resid","pos_range_eval",
          "pos_extrap_rmse","dip_mismatch","pos_lin_r2","n_eval","eval_md_len"]
print(f"  R2[persist only]                = {r2(['persist_rmse']):.4f}")
print(f"  R2[ALL honest usable]           = {r2(honest):.4f}")
print(f"  R2[+ seed-derived frac_seed_div]= {r2(honest+['frac_seed_div']):.4f}")
print(f"  R2[+ seed-derived pf_seed_med]  = {r2(honest+['pf_seed_med']):.4f}")
print("  -> Gap between honest ceiling and seed-augmented = the part you CANNOT")
print("     anticipate before running PF. Big gap => 'divergence' isn't actionable info,")
print("     it's just re-reading the outcome.")

# Best honest single + pair
print("\n  Honest single-feature spearman |r| vs pf (ranked):")
for c in honest:
    print(f"    {c:>16s}: {abs(sp(c,'pf_rmse')):.4f}")

print()
print("="*70)
print("C) M2 reconsidered (prior agent claimed M2 'weak/refuted')")
print("="*70)
# prior agent cited pos_extrap_rmse 0.075 & dip_mismatch 0.045 as M2 -> weak.
# But pos_lin_resid (the *given* pos NONLINEARITY = the actual M2 'anchor can't be set'
# quantity) is 0.196, and pos_range_eval 0.212. These ARE honest and beat all GR.
print("  M2 as DEFINED in hypothesis ('pos linear fit poor / anchor off'):")
print(f"    spearman(pos_lin_resid, pf) = {sp('pos_lin_resid','pf_rmse'):+.4f}  <- 'linear fit poor'")
print(f"    spearman(pos_lin_r2,   pf) = {sp('pos_lin_r2','pf_rmse'):+.4f}  <- (more linear=>lower pf, neg expected)")
print(f"    spearman(pos_range_eval,pf)= {sp('pos_range_eval','pf_rmse'):+.4f}  <- bigger excursion=harder")
print(f"    spearman(pos_extrap_rmse,pf)={sp('pos_extrap_rmse','pf_rmse'):+.4f}  <- prior DRIFT magnitude")
print(f"    spearman(dip_mismatch, pf) = {sp('dip_mismatch','pf_rmse'):+.4f}  <- anchor slope error")
# Incremental R2 of M2 block over persist
print(f"\n  R2[persist]                        = {r2(['persist_rmse']):.4f}")
print(f"  R2[persist+pos_lin_resid+pos_range]= {r2(['persist_rmse','pos_lin_resid','pos_range_eval']):.4f}")
print(f"  R2[persist+ALL M2]                 = {r2(['persist_rmse','pos_lin_resid','pos_range_eval','pos_extrap_rmse','dip_mismatch','pos_lin_r2']):.4f}")
# partial of pos_range over persist (is it independent difficulty?)
Rm = df[["pos_range_eval","pf_rmse","persist_rmse","pos_lin_resid"]].rank().values
def pm(xi,yi,ci):
    Z=np.column_stack([np.ones(len(Rm))]+[Rm[:,k] for k in ci])
    bx,*_=np.linalg.lstsq(Z,Rm[:,xi],rcond=None);by,*_=np.linalg.lstsq(Z,Rm[:,yi],rcond=None)
    return stats.pearsonr(Rm[:,xi]-Z@bx,Rm[:,yi]-Z@by).correlation
print(f"\n  partial(pos_range_eval, pf | persist)       = {pm(0,1,[2]):+.4f}")
print(f"  partial(pos_lin_resid, pf | persist)        = {pm(3,1,[2]):+.4f}")

# Note: pos_lin_resid & pos_range use TRUE eval pos -> are THEY oracle/circular too?
print("\n  CAVEAT: pos_lin_resid & pos_range_eval use TRUE eval pos (oracle), like")
print("  gr_match_oracle. So M2's honest evidence is ALSO partly truth-derived.")
print(f"    spearman(pos_range_eval, persist_rmse) = {sp('pos_range_eval','persist_rmse'):+.4f}")
print(f"    spearman(pos_lin_resid, persist_rmse)  = {sp('pos_lin_resid','persist_rmse'):+.4f}")
