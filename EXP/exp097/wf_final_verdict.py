#!/usr/bin/env python3
"""exp097 FINAL VERDICT consolidation: independently recompute the load-bearing
numbers behind WHY-divergence, WHY-over-move, and the GR-premise reduction.
Focus on the DISPUTED items:
  D1. divergence-fundamental pooled (n_eval-weighted) numbers + oracle floor
  D2. multimodality +0.412 artifact vs true partial (is +0.412 reproducible at all?)
  D3. over-move: GR restrains (gs monotone), honest single-global-w gain,
      and DEPLOYABILITY on full 310-well pool (label-free gates).
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, wilcoxon

D = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097/"
m = pd.read_csv(D+"merged.csv")
sw = pd.read_csv(D+"particle_seed_sweep.csv")
eo = pd.read_csv(D+"easy_overmove.csv")

def pooled(rmse, n):
    rmse = np.asarray(rmse, float); n = np.asarray(n, float)
    ok = np.isfinite(rmse) & np.isfinite(n)
    return np.sqrt(np.sum(n[ok]*rmse[ok]**2)/np.sum(n[ok]))

print("="*70); print("D1. DIVERGENCE FUNDAMENTAL (pooled, n_eval-weighted)"); print("="*70)
sw2 = sw.drop(columns=["frac_seed_div"]).merge(
        m[["wid","n_eval","pf_rmse","frac_seed_div","gr_match_oracle","persist_rmse"]],
        on="wid", how="left")
# sanity: sweep base == merged pf_rmse?
print("max|sweep.base - merged.pf_rmse| =", np.nanmax(np.abs(sw2["base"]-sw2["pf_rmse"])))
print("max|sweep.fsd - merged.fsd|     =", np.nanmax(np.abs(sw["frac_seed_div"].values-m.set_index('wid').loc[sw['wid'],'frac_seed_div'].values)))

for lab, sub in [("div>0", sw2[sw2.frac_seed_div>0]),
                 ("div>0.5", sw2[sw2.frac_seed_div>0.5]),
                 ("ctrl", sw2[sw2.frac_seed_div==0].iloc[:60] if (sw2.frac_seed_div==0).sum()>60 else sw2[sw2.frac_seed_div==0])]:
    n = sub["n_eval"]
    print(f"\n[{lab}] n={len(sub)}")
    print(f"  base {pooled(sub.base,n):.3f}  hiN {pooled(sub.hiN,n):.3f}  hiS {pooled(sub.hiS,n):.3f}  persist {pooled(sub.persist_rmse,n):.3f}")
    if sub["bothHi"].notna().any():
        s2 = sub[sub.bothHi.notna()]
        print(f"  bothHi {pooled(s2.bothHi,s2.n_eval):.3f} (n={len(s2)})")
    b=pooled(sub.base,n)
    print(f"  hiN imp% {100*(pooled(sub.hiN,n)-b)/b:.1f}  hiS imp% {100*(pooled(sub.hiS,n)-b)/b:.1f}")

div = sw2[sw2.frac_seed_div>0].copy()
# per-well best compute improvement
div["best"]=div[["hiN","hiS"]].min(axis=1)
div["imp_best"]=(div.base-div.best)/div.base
print("\nrescue (>20% AND best<persist):", int(((div.imp_best>0.2)&(div.best<div.persist_rmse)).sum()),"/",len(div))
print("worse with hiN:", int((div.hiN>div.base).sum()),"/",len(div))
print("oracle pick-best-arm pooled:", f"{pooled(div.best,div.n_eval):.3f}")
print("corr(base, gr_match_oracle):", f"{pearsonr(div.base,div.gr_match_oracle)[0]:.3f}")
sp = spearmanr(div.gr_match_oracle, div.imp_best)
print("corr(gr_match_oracle, imp_best): pearson",
      f"{pearsonr(div.gr_match_oracle,div.imp_best)[0]:.3f}", "spearman", f"{sp[0]:.3f} p={sp[1]:.3f}")
# control degradation significance
ctrl = sw2[sw2.frac_seed_div==0]
print("ctrl wells worse with hiN:", int((ctrl.hiN>ctrl.base).sum()),"/",len(ctrl),
      "wilcoxon p=", f"{wilcoxon(ctrl.hiN,ctrl.base)[1]:.5f}")

print("\n"+"="*70); print("D2. MULTIMODALITY: is +0.412 reproducible? true partial?"); print("="*70)
mm = m.dropna(subset=["frac_seed_div","frac_ambig","persist_rmse","pos_lin_resid","gr_match_oracle"]).copy()
raw = spearmanr(mm.frac_ambig, mm.frac_seed_div)[0]
print(f"raw spearman(frac_ambig,div) = {raw:.3f}")
# partial via ranks
def partial_spear(x,y,covs):
    from numpy.linalg import lstsq
    R=lambda v: pd.Series(v).rank().values
    X=np.column_stack([R(c) for c in covs]); X=np.column_stack([np.ones(len(X)),X])
    rx=R(x)-X@lstsq(X,R(x),rcond=None)[0]; ry=R(y)-X@lstsq(X,R(y),rcond=None)[0]
    return pearsonr(rx,ry)[0]
print("partial|persist (rank)        =", f"{partial_spear(mm.frac_ambig,mm.frac_seed_div,[mm.persist_rmse]):.3f}")
print("partial|persist+poslin (rank) =", f"{partial_spear(mm.frac_ambig,mm.frac_seed_div,[mm.persist_rmse,mm.pos_lin_resid]):.3f}")
# try the LINEAR-polyfit residual route that allegedly produced +0.412
def partial_linfit(x,y,cov):
    bx=np.polyfit(cov,x,1); by=np.polyfit(cov,y,1)
    rx=x-np.polyval(bx,cov); ry=y-np.polyval(by,cov)
    return spearmanr(rx,ry)[0], pearsonr(rx,ry)[0]
sp_lf,pe_lf=partial_linfit(mm.frac_ambig.values, mm.frac_seed_div.values, mm.persist_rmse.values)
print(f"LINFIT-residual partial|persist: spearman {sp_lf:.3f}  pearson {pe_lf:.3f}  (is this +0.412?)")
# suppression algebra
rxy=spearmanr(mm.frac_ambig,mm.frac_seed_div)[0]; rxc=spearmanr(mm.frac_ambig,mm.persist_rmse)[0]; ryc=spearmanr(mm.frac_seed_div,mm.persist_rmse)[0]
print(f"suppression: rxy={rxy:.3f} rxc={rxc:.3f} ryc={ryc:.3f}  rxc*ryc={rxc*ryc:.4f}")
print(f"reconstructed partial = {(rxy-rxc*ryc)/np.sqrt((1-rxc**2)*(1-ryc**2)):.3f}")
print("saturation frac_ambig==1.0:", f"{(mm.frac_ambig>=0.9999).mean():.3f}", "count", int((mm.frac_ambig>=0.9999).sum()))
# div-rate low-ambig vs saturated
lo = mm[mm.frac_ambig<1.0]; sat=mm[mm.frac_ambig>=0.9999]
print("div-rate low-ambig:", f"{(lo.frac_seed_div>0).mean():.3f}", "  saturated:", f"{(sat.frac_seed_div>0).mean():.3f}")
print("gr_match_oracle partial|persist:", f"{partial_spear(mm.gr_match_oracle,mm.frac_seed_div,[mm.persist_rmse]):.3f}")

print("\n"+"="*70); print("D3. OVER-MOVE (easy 155) + DEPLOYABILITY"); print("="*70)
easy = eo[eo.grp=="easy"].copy(); hard = eo[eo.grp=="hard"].copy()
easy = easy.merge(m[["wid","n_eval"]],on="wid",how="left")
hard = hard.merge(m[["wid","n_eval"]],on="wid",how="left")
ne=easy.n_eval
print("easy pooled gs1/2/4/8:", *[f"{pooled(easy[c],ne):.4f}" for c in ["rmse_gs1","rmse_gs2","rmse_gs4","rmse_gs8"]])
print("hard pooled gs1/2/4/8:", *[f"{pooled(hard[c],hard.n_eval):.4f}" for c in ["rmse_gs1","rmse_gs2","rmse_gs4","rmse_gs8"]])
print("easy overmove median:", f"{easy.overmove.median():.3f}", " mean", f"{easy.overmove.mean():.3f}",
      " frac>1:", f"{(easy.overmove>1).mean():.3f}")
print("hard overmove median:", f"{hard.overmove.median():.3f}", " frac<1:", f"{(hard.overmove<1).mean():.3f}")
print("easy PF base pooled:", f"{pooled(easy.rmse_base,ne):.4f}", " persist pooled:", f"{pooled(easy.rmse_persist,ne):.4f}")
print("easy frac PF worse than persist:", f"{(easy.rmse_base>easy.rmse_persist).mean():.3f}")

# honest single-global-w via reconstructed cross-term B from w_star grid argmin.
# err(w)^2 = w^2*A + 2*w*B + C  where A=PF_err_sse-... ; we reconstruct from per-well
# A_i = n_i*pf^2, C_i = n_i*persist^2, and w_star_i = -B_i/A_i (unconstrained argmin)
# => B_i = -w_star_i * A_i. Then global pooled err(w)^2 = sum(w^2 A + 2 w B + C)/sum n.
A = easy.n_eval.values*easy.rmse_base.values**2
C = easy.n_eval.values*easy.rmse_persist.values**2
# w_star clamps at [0,1] in data; recover unconstrained slope only where 0<w*<1
ws = easy.w_star.values
B = -ws*A   # valid when interior; clamp cases give boundary B but contribute via grid below
Ntot = easy.n_eval.sum()
def gw_rmse(w): return np.sqrt(np.sum(w*w*A+2*w*B+C)/Ntot)
ws_grid=np.linspace(0,1,1001)
vals=[gw_rmse(w) for w in ws_grid]
wbest=ws_grid[int(np.argmin(vals))]
print(f"\nhonest single-global w*={wbest:.3f}  pooled={min(vals):.4f}  base={pooled(easy.rmse_base,ne):.4f}")
print(f"  gain vs PF = {pooled(easy.rmse_base,ne)-min(vals):.4f} ft")
print(f"  pure-persist (w=0) pooled = {gw_rmse(0):.4f}  model-free gain = {pooled(easy.rmse_base,ne)-gw_rmse(0):.4f} ft")
# per-well oracle pooled (clamped w_star)
perwell_oracle = np.sqrt(np.sum(ws*ws*A+2*ws*B+C)/Ntot)
print(f"  per-well oracle pooled = {perwell_oracle:.4f}")

# DEPLOYABILITY on full 310-pool, NO oracle easy/hard sort
full = eo.merge(m[["wid","n_eval","dominance_mean","eval_md_len","frac_argmax_far"]],on="wid",how="left").copy()
Af=full.n_eval.values*full.rmse_base.values**2
Cf=full.n_eval.values*full.rmse_persist.values**2
wsf=full.w_star.values; Bf=-wsf*Af; Nf=full.n_eval.sum()
def gwf(w): return np.sqrt(np.sum(w*w*Af+2*w*Bf+Cf)/Nf)
valsf=[gwf(w) for w in ws_grid]; wbf=ws_grid[int(np.argmin(valsf))]
print(f"\nFULL 310 single global (no sort) w*={wbf:.3f} pooled={min(valsf):.4f} base={pooled(full.rmse_base,full.n_eval):.4f} gain={pooled(full.rmse_base,full.n_eval)-min(valsf):.4f}")
# label-free gate: move_pred threshold -> apply easy-fit shrink w=0.179 to gated, w=1 else
def gated_pooled(mask, w_in):
    w=np.where(mask,w_in,1.0)
    return np.sqrt(np.sum(w*w*Af+2*w*Bf+Cf)/Nf)
base_full=pooled(full.rmse_base,full.n_eval)
for thr in [4,6,8,10]:
    mk=full.move_pred.values<=thr
    print(f"  move_pred<= {thr}: gated pooled {gated_pooled(mk,0.179):.4f}  gain {base_full-gated_pooled(mk,0.179):.4f} (n gated {mk.sum()})")
# easy-share of total PF SSE
print("easy share of total PF SSE:", f"{Af[full.grp.values=='easy'].sum()/Af.sum():.3f}")
print("overmove vs frac_argmax_far spearman  easy:", f"{spearmanr(easy.merge(m[['wid','frac_argmax_far']],on='wid').overmove, easy.merge(m[['wid','frac_argmax_far']],on='wid').frac_argmax_far)[0]:.3f}",
      " full:", f"{spearmanr(full.overmove,full.frac_argmax_far)[0]:.3f}")
