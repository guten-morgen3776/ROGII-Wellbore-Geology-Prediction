"""
exp153 — WHAT does the heavy model buy over the clean formula?
Decompose per-well residuals of formula vs HGB into:
  - LEVEL (per-well mean residual = constant offset)
  - SHAPE/DIP (within-well, dN-correlated)
This quantifies the irreducible "formula gap": is the heavy advantage level or dip?
Also: best formula = c*(b_pred80*dN - dz). Compare residual structure to HGB & stack.
"""
import numpy as np, pandas as pd, os, sys
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0,os.path.join(ROOT,"EXP/exp152")); import harness as H

z=np.load(os.path.join(ROOT,"EXP/exp153/terms.npz"),allow_pickle=True)
target=z["target"].astype(np.float64); well=z["well"]; group=z["group"]
dz=z["dz"]; md_since=z["md_since"]; bp=z["bp"]
hgb=z["hgb_top50"]; stack=z["proj_aug"]
folds=H.well_folds(well,group,K=5,seed=0)

# fit formula coef out of fold
term=(bp*md_since-dz)
A=term[:,None]; formula=np.zeros_like(target)
for k in range(5):
    tr=folds!=k; te=folds==k
    w,*_=np.linalg.lstsq(A[tr],target[tr],rcond=None); formula[te]=A[te]@w
print("formula CV:",round(H.rmse(formula,target),4),"HGB:",round(H.rmse(hgb,target),4),
      "stack:",round(H.rmse(stack,target),4))

def decomp(pred,name):
    r = pred-target  # residual
    df=pd.DataFrame({"w":well,"r":r})
    mu=df.groupby("w")["r"].transform("mean")
    level=mu.values; within=r-level
    rmse_tot=np.sqrt(np.mean(r**2))
    rmse_lev=np.sqrt(np.mean(level**2))
    rmse_wit=np.sqrt(np.mean(within**2))
    print(f"  {name:10s} total={rmse_tot:6.3f}  level={rmse_lev:6.3f}  within={rmse_wit:6.3f}")
    return level,within

print("\n=== residual decomposition (level = per-well constant offset) ===")
lf,wf=decomp(formula,"formula")
lh,wh=decomp(hgb,"HGB")
ls,ws=decomp(stack,"stack")

# how much of formula's LEVEL error does HGB remove? and WITHIN (dip)?
print("\n=== oracle: remove formula's level offset (per-well mean) ===")
df=pd.DataFrame({"w":well,"r":formula-target})
mu=df.groupby("w")["r"].transform("mean").values
formula_delevel = formula-mu
print("  formula minus its own per-well level :", round(H.rmse(formula_delevel,target),4),
      " <- within-well (dip) floor of the formula")

# correlation of within-well residual with dN (dip error signature)
print("\n=== within-well residual vs dN (is the within error dip-shaped?) ===")
for nm,wr in [("formula",wf),("HGB",wh)]:
    c=np.corrcoef(wr, md_since)[0,1]
    print(f"  corr(within_resid, dN) {nm}: {c:.3f}")
