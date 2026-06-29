"""exp152 DECOMPOSITION supplement — robust level estimation + arm-level-selection.

 S1. Robust per-well level of blend: replace per-well MEAN with MEDIAN / trimmed-mean as the
     'level' the prediction commits to (does a robust level reduce between error? leak-free, no fit).
 S2. Per-well arm-level SELECTION: pick stack-level vs u2-level vs their mean, by leak-free signal
     (disagreement, group anchor). Oracle ceiling vs leak-free realizable.
 S3. Two-stage recombination: level = leak-free predicted, shape = blend - blend's own per-well mean.
     blend_2stage = predicted_level + blend_shape. Compare to joint blend.
"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H

D = H.load(); t = D["target"]; well = D["well"]; group = D["group"]
stack = D["proj_aug"]; u2 = D["u2net_ks"]
bl = 0.65*stack + 0.35*u2
def r(p): return H.rmse(p, t)
wells = pd.unique(well)
def pw_mean(v): return pd.Series(v).groupby(well).transform("mean").values

# ---------------- S1: robust level (the prediction's committed level) -------------
# A prediction's pooled error = E[(pred-t)^2]. Its level is pred's per-well mean. We can't change t.
# But we CAN re-center the prediction's level if a robust center is closer to the truth's level.
print("="*70,"\nS1. is the blend's per-well MEAN the best level? (mean vs median vs trimmed)")
def recenter(center_fn, label):
    cdf = pd.Series(bl).groupby(well)
    if center_fn=="mean": c = cdf.transform("mean").values
    elif center_fn=="median": c = cdf.transform("median").values
    elif center_fn=="trim":
        c = pd.Series(bl).groupby(well).transform(lambda x: x[(x>=x.quantile(.1))&(x<=x.quantile(.9))].mean()).values
    cur_level = pw_mean(bl)
    p = bl - cur_level + c   # swap committed level mean->robust center
    ds = H.diffuse_screen(p, bl, t, well)
    print(f"  {label:8s}: RMSE={r(p):.4f} median_dw={ds['median_perwell_delta']:+.3f} improved={ds['n_improved']}")
recenter("mean","mean"); recenter("median","median"); recenter("trim","trim10")

# ---------------- S2: arm-level selection ceiling -------------
print("="*70,"\nS2. per-well arm-LEVEL selection (which arm's level is right?)")
sl = pw_mean(stack); ul = pw_mean(u2); ml = 0.65*sl+0.35*ul
shape = bl - pw_mean(bl)   # blend shape (level-free)
tl = pw_mean(t)
# oracle: pick the arm-level closest to true per-well level, then add blend shape
cand = np.stack([sl, ul, ml], axis=0)  # 3 x N
err = np.abs(cand - tl)  # per-point but constant per well
best_idx = np.argmin(np.stack([np.abs(sl-tl),np.abs(ul-tl),np.abs(ml-tl)]),axis=0)
oracle_level = np.choose(best_idx, [sl,ul,ml])
print(f"  current blend level RMSE-to-true(level)= {r(pw_mean(bl)*0+pw_mean(bl)):.4f} (level only vs t? no)")
# evaluate full predictions
for name, lev in [("stack-level",sl),("u2-level",ul),("blend-level",ml),("ORACLE-level",oracle_level)]:
    p = lev + shape
    print(f"  {name:14s}+blendshape: RMSE={r(p):.4f}")

# ---------------- S3: two-stage = leak-free predicted level + blend shape -------------
print("="*70,"\nS3. 2-stage: leak-free GBDT predicts TRUE per-well level; + blend shape")
from sklearn.ensemble import HistGradientBoostingRegressor
md_since=D["md_since"]; dz=D["dz"]
def per_well_agg(v, fn="mean"):
    return getattr(pd.Series(v).groupby(well), fn)().reindex(wells).values
F = pd.DataFrame(index=wells)
F["sl"]=per_well_agg(stack); F["ul"]=per_well_agg(u2); F["disagree"]=per_well_agg((stack-u2)**2)**0.5
F["bl_std"]=per_well_agg(bl,"std"); F["md_max"]=per_well_agg(md_since); F["dz_mean"]=per_well_agg(dz)
F["dz_std"]=per_well_agg(dz,"std"); F["n"]=pd.Series(well).groupby(well).size().reindex(wells).values
# group anchor (LOO): mean of arm-level over OTHER wells in same group
gl = pd.DataFrame({"g":group,"w":well,"bl":bl}).groupby(["g","w"])["bl"].mean().reset_index()
ganch=[]
for _,row in gl.iterrows():
    same = gl[(gl.g==row.g)&(gl.w!=row.w)]
    ganch.append(same.bl.mean() if len(same) else row.bl)
gl["ganch"]=ganch
F["ganch"]=gl.set_index("w")["ganch"].reindex(wells).values
y = per_well_agg(t)  # TRUE per-well level
wfold = pd.Series(H.well_folds(well,group,5,0)).groupby(well).first().reindex(wells).values
pl = np.zeros(len(wells))
for k in range(5):
    tr=wfold!=k; te=wfold==k
    m=HistGradientBoostingRegressor(max_depth=3,max_iter=400,learning_rate=0.04,l2_regularization=1.0,random_state=0)
    m.fit(F.values[tr],y[tr]); pl[te]=m.predict(F.values[te])
print(f"  level-prediction OOS R^2 vs true level = {1-np.sum((y-pl)**2)/np.sum((y-y.mean())**2):.3f}")
print(f"  (vs blend-level R^2 = {1-np.sum((y-per_well_agg(bl))**2)/np.sum((y-y.mean())**2):.3f})")
pl_pt = pd.Series(pl,index=wells).reindex(well).values
for a in [1.0,0.5,0.25]:
    # interpolate between blend-level and predicted level
    new_level = (1-a)*pw_mean(bl) + a*pl_pt
    p = new_level + shape
    ds=H.diffuse_screen(p, bl, t, well)
    print(f"  level={a}*pred+{1-a}*blend +shape: RMSE={r(p):.4f} median_dw={ds['median_perwell_delta']:+.3f} improved={ds['n_improved']} excl50={ds['excl50_gain']:+.3f}")
