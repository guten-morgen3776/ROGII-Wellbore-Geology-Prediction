"""
exp153 part 5 — can a SIMPLE leak-free shape improvement lower the WITHIN floor (7.70)?
The level is irreducible; the only other clean lever is the shape S(MD). Test:
  - per-well oracle C (best shrink per well, on neighbor b)  -> within floor with oracle C
  - oracle b per well (own dip)                              -> within floor with oracle dip
  - these bound how much a better SHAPE formula could give.
Plot summary.
"""
import numpy as np, pandas as pd, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0,os.path.join(ROOT,"EXP/exp152")); import harness as H
D=H.load(); well=D["well"]; target=D["target"].astype(float); dz=D["dz"].astype(float); md_since=D["md_since"].astype(float)
wcode,uw=pd.factorize(well); nW=len(uw)
ea=pd.read_csv(os.path.join(ROOT,"EXP/exp116/estimation_accuracy.csv")); ea["case"]=ea["case"].astype(str).str.zfill(8)
b_pred=dict(zip(ea["case"],ea["b_pred80"])); b_own=dict(zip(ea["case"],ea["b_am1"]))
b_arr=np.array([b_pred.get(w,0.0) for w in well]); bo_arr=np.array([b_own.get(w,0.0) for w in well])
def rmse(p): return H.rmse(p,target)
def within_floor(S):
    r=target-S; mu=pd.DataFrame({"w":wcode,"r":r}).groupby("w")["r"].transform("mean").values
    return float(np.sqrt(np.mean((r-mu)**2)))

# within floor with various shapes (level always oracle-removed -> isolates shape quality)
print("WITHIN-well floor (level oracle-removed) by shape:")
print(f"  persistence (S=0)                : {within_floor(np.zeros_like(target)):.4f}")
print(f"  exp116 neighbor dip, C=0.6       : {within_floor(-0.6*(dz-b_arr*md_since)):.4f}")
# oracle global C on neighbor b
best=(1e9,None)
for c in np.arange(0,1.01,0.05):
    f=within_floor(-c*(dz-b_arr*md_since))
    if f<best[0]: best=(f,c)
print(f"  exp116 neighbor dip, oracle C={best[1]:.2f}: {best[0]:.4f}")
print(f"  exp116 OWN dip (leak), C=0.6     : {within_floor(-0.6*(dz-bo_arr*md_since)):.4f}")
# oracle per-well b AND C (full leak) = pure within of (target - dip), i.e. best linear in (dz,md_since) per well
# regress target on [dz, md_since] per well, residual std (this is the absolute within floor for a linear-in-geometry shape)
r2sum=0.0; sse=0.0; n=0
dfg=pd.DataFrame({"w":wcode,"t":target,"dz":dz,"md":md_since})
for w,g in dfg.groupby("w"):
    X=np.column_stack([np.ones(len(g)),g["dz"].values,g["md"].values])
    coef,_,_,_=np.linalg.lstsq(X,g["t"].values,rcond=None)
    res=g["t"].values-X@coef; sse+=np.sum(res**2); n+=len(res)
print(f"  ABSOLUTE within floor (per-well oracle linear in dz,md_since): {np.sqrt(sse/n):.4f}")
print("    ^ this is the best ANY shape linear in (known geometry) can do, with oracle level.")

# summary figure
fig,ax=plt.subplots(1,2,figsize=(13,5))
labels=["persistence\nL=0","exp116 dip\nL=0 (clean)","best simple\nlevel+dip","oracle level\n+exp116 dip","oracle level\n+oracle dip","heavy CNN\n(U2Net)","heavy stack\n(ensemble)"]
vals=[15.9099,12.1526,12.21,7.7025,within_floor(-0.6*(dz-bo_arr*md_since)),9.30,8.23]
colors=["#888","#2a7","#d44","#27a","#06c","#c70","#a0a"]
ax[0].bar(range(len(vals)),vals,color=colors)
ax[0].set_xticks(range(len(vals))); ax[0].set_xticklabels(labels,fontsize=8)
ax[0].set_ylabel("honest 773 pooled RMSE (ft)")
ax[0].set_title("Level-only-collapse: clean formula floors at 12.15\n(level offset irreducible)")
for i,v in enumerate(vals): ax[0].text(i,v+0.15,f"{v:.2f}",ha="center",fontsize=8)
ax[0].axhline(12.1526,ls="--",c="#2a7",alpha=0.5)

# RMSE^2 decomposition stacked
ax[1].bar(["persistence","exp116 dip"],[13.0952**2,9.3998**2],label="between (level offset)",color="#d44")
ax[1].bar(["persistence","exp116 dip"],[9.0354**2,7.7025**2],bottom=[13.0952**2,9.3998**2],label="within (shape misfit)",color="#27a")
ax[1].set_ylabel("RMSE^2 (ft^2)"); ax[1].set_title("RMSE^2 = between(level)^2 + within(shape)^2\nlevel dominates; spatially pure-nugget & GR-invisible")
ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(ROOT,"EXP/exp153/exp153_level_collapse.png"),dpi=110)
print("\nsaved exp153_level_collapse.png")
