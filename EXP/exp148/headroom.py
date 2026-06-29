import numpy as np, json

d=np.load('EXP/exp124/arms.npz')
w=np.load('EXP/exp124/exp124_winner_oof.npz')
well=d['well']; t=d['target']; md=d['md_since']; ss=d['seed_std']
blend=w['winner']; resid=blend-t; N=len(t)
uw,inv=np.unique(well,return_inverse=True)
sum_r=np.bincount(inv,weights=resid); cnt=np.bincount(inv); wmean=sum_r/cnt
between=wmean[inv]; within=resid-between
out={}

base_pooled=float(np.sqrt(np.mean(resid**2)))
out['base_pooled']=base_pooled

# ORACLE A: remove per-well DC offset entirely (between=0). This is the irreducible-offset ceiling.
out['oracle_remove_between_pooled']=float(np.sqrt(np.mean(within**2)))  # = pooled_within

# ORACLE B: multimodal head = pick per-point best among available arm candidates.
arms=np.vstack([d['pf'],d['uk'],d['hgb'],d['e116'],blend])  # candidate modes
err=np.abs(arms-t[None,:])
best=np.min(err,axis=0)
out['oracle_pick_best_arm_pooled']=float(np.sqrt(np.mean(best**2)))
# realistic: median of arms (mode-collapse-robust)
med=np.median(arms,axis=0)
out['median_of_arms_pooled']=float(np.sqrt(np.mean((med-t)**2)))

# ORACLE C: can seed_std (modal disagreement) predict per-well DC offset? (sign & magnitude)
# per-well mean seed_std vs per-well offset
wss=np.bincount(inv,weights=ss)/cnt
from scipy.stats import spearmanr
out['corr_wellseedstd_vs_absoffset']=float(spearmanr(wss,np.abs(wmean)).statistic)
out['corr_wellseedstd_vs_offset_signed']=float(spearmanr(wss,wmean).statistic)

# Confidence/calibration value of seed_std: is RMSE-by-decile usable to DOWN-WEIGHT (shrink) high-spread preds?
# Test a shrink gate: blend_shrunk = blend * s(ss) toward 0 (flat persistence) for high-spread points.
# Try optimal per-decile shrink lambda minimizing SSE -> oracle confidence headroom.
qs=np.quantile(ss,np.linspace(0,1,11)); dec=np.clip(np.searchsorted(qs[1:-1],ss),0,9)
sse_opt=0.0
lams=[]
for i in range(10):
    m=dec==i
    b=blend[m]; tt=t[m]
    # min over lambda of ||lambda*b - tt||^2 -> lambda* = (b.tt)/(b.b)
    lam=float(np.dot(b,tt)/np.dot(b,b)); lams.append(lam)
    sse_opt+=np.sum((lam*b-tt)**2)
out['oracle_decile_shrink']={'pooled':float(np.sqrt(sse_opt/N)),'lambdas':lams,
  'gain_ft':base_pooled-float(np.sqrt(sse_opt/N))}

# How much of total SSE is in the worst seed_std decile (tail concentration)?
tot=np.sum(resid**2)
out['sse_frac_top_decile_ss']=float(np.sum(resid[dec==9]**2)/tot)
out['sse_frac_bot5_deciles_ss']=float(np.sum(resid[dec<5]**2)/tot)

print(json.dumps(out,indent=2))
with open('EXP/exp148/headroom.json','w') as f: json.dump(out,f,indent=2)
