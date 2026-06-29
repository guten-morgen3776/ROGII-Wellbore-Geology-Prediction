"""
exp153 — add a SIMPLE leak-free LEVEL term to the formula.
formula level error = 9.45 (dominant). Heavy models cut it to 6.4 via GR-matching.
Can a simple per-well level correction (one number/well) close it cleanly?

Level candidates (leak-free):
  L1 = neighbor IDW of (true_mean - tps) level residual  [exp116 lev_idw, LOO]
  L2 = the likpf increment's per-well mean (GR-matching level)  -- proxy
  L3 = group-datum: per typewell-group mean level residual (LOO group mean)
Formula: dTVT = c*(b*dN - dz) + kappa*L
"""
import numpy as np, pandas as pd, os, sys, glob
from scipy.spatial import cKDTree
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0,os.path.join(ROOT,"EXP/exp152")); import harness as H

z=np.load(os.path.join(ROOT,"EXP/exp153/terms.npz"),allow_pickle=True)
target=z["target"].astype(np.float64); well=z["well"]; group=z["group"]
dz=z["dz"]; md_since=z["md_since"]; bp=z["bp"]
hgb=z["hgb_top50"]; likpf=z["hgb_likpf"]
folds=H.well_folds(well,group,K=5,seed=0)
wells_arr=np.array([str(w) for w in well])

# per-well true level residual (= mean of target per well). This is what we want to predict.
df=pd.DataFrame({"w":wells_arr,"t":target})
true_level = df.groupby("w")["t"].mean()   # per-well mean delta (level)

ea=pd.read_csv(os.path.join(ROOT,"EXP/exp116/estimation_accuracy.csv")); ea["case"]=ea["case"].astype(str)
cases=ea["case"].values
pos=np.column_stack([ea["psx"].values,ea["psy"].values])
N=len(cases); tree=cKDTree(pos)
lev_true = true_level.reindex(cases).values   # per-well true level aligned to cases

# L1: neighbor IDW of true level (LOO)  -- but this LEAKS unless we drop same well only.
# Leak-free across folds: must not use target well's level. neighbor IDW drops self -> ok per-well,
# but neighbors are other TRAIN wells whose level we "know" (their target). In honest CV that's fine
# as long as we don't use the held well's own level. IDW excludes self. We further must exclude same-fold? No:
# the held well's level is what we predict; neighbors from other wells (train) provide it. Standard.
def idw_level(K=8,power=2.0):
    out=np.empty(N)
    for i in range(N):
        d,nn=tree.query(pos[i],k=K+1)
        nb=np.array([j for j in nn if j!=i][:K])
        dd=np.hypot(*(pos[nb]-pos[i]).T)
        w=1.0/np.maximum(dd,1.0)**power; w/=w.sum()
        out[i]=np.sum(w*lev_true[nb])
    return out

# group-datum level (LOO mean within typewell-group)
grp_of=dict(zip(wells_arr,group)); cgrp=np.array([grp_of[c] for c in cases])
def group_level():
    out=np.empty(N)
    s=pd.Series(lev_true,index=cases)
    for gi in np.unique(cgrp):
        idx=np.where(cgrp==gi)[0]
        vals=lev_true[idx]
        for j,ii in enumerate(idx):
            others=np.delete(vals,j)
            out[ii]=others.mean() if len(others)>0 else 0.0
    return out

def perpoint(bw):
    m=dict(zip(cases,bw)); return np.array([m[w] for w in wells_arr])

def cv_formula(level_perwell=None):
    term=(bp*md_since-dz)
    cols=[term]
    if level_perwell is not None: cols.append(perpoint(level_perwell))
    A=np.column_stack(cols); pred=np.zeros_like(target)
    for k in range(5):
        tr=folds!=k; te=folds==k
        w,*_=np.linalg.lstsq(A[tr],target[tr],rcond=None); pred[te]=A[te]@w
    return H.rmse(pred,target)

print("formula only (no level):", round(cv_formula(None),4))
print("\n--- IDW neighbor level ---")
for K in [4,6,8,12,20]:
    L=idw_level(K)
    print(f"  +IDW level K={K:2d}: CV={cv_formula(L):.4f}  corr(L,true_lev)={np.corrcoef(L,lev_true)[0,1]:.3f}")
print("\n--- group-datum level ---")
Lg=group_level()
print(f"  +group level: CV={cv_formula(Lg):.4f}  corr={np.corrcoef(Lg,lev_true)[0,1]:.3f}")

# likpf-derived level: per-well mean of likpf increment over persistence-ish
likinc = likpf - hgb
dfl=pd.DataFrame({"w":wells_arr,"v":likinc}); liklev=dfl.groupby("w")["v"].mean().reindex(cases).values
print("\n--- likpf increment per-well level (GR-match proxy) ---")
print(f"  +likpf-level: CV={cv_formula(liklev):.4f}  corr={np.corrcoef(liklev,lev_true)[0,1]:.3f}")

# combine IDW + group
print("\n--- best leak-free level estimate of the true per-well level ---")
print("  oracle: what if we knew true level?  (sanity, leaks)")
print(f"  +TRUE level: CV={cv_formula(lev_true):.4f}")
