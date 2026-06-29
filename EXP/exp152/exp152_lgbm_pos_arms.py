"""
exp152 — test two potentially-diverse arms not in the HGB family:
  (1) exp019 LGBM stack (oof_well, oof_tw) — different GBDT library (LightGBM)
  (2) exp102 pos-regression (A0 absolute-TVT, B1 pos) — different parameterization
For (2) convert absolute TVT -> delta using last_known = true_tvt - target, where true_tvt is
recovered from any delta arm: true_tvt = hgb_top50_delta + last_known? No. Instead:
  We have target = true_tvt - last_known. And u2net_ks delta was built as (pred_u - true_tvt)+target.
  So true_tvt is not directly stored, BUT exp102 stored raw_pred as absolute TVT and we can get
  last_known per well from the deployed delta arms IF we also had true_tvt. We DON'T.
  However exp102 A1 (oof_A1_top50dz_tvt) is a TVT prediction from a dz-regression; its per-well
  difference from A0 is interpretable. The cleanest: exp102_results.csv may give per-well last_known.
Simpler robust route: exp102 raw_pred(TVT) minus its own per-well first eval-point value is NOT
last_known. We just compare exp102 arms by re-anchoring: pred_delta = raw_pred - persistence_anchor,
where persistence_anchor (=last_known_tvt) we get from exp075 reconstruction:
  hgb_top50 is delta. The absolute persistence pred TVT = last_known. We can get last_known as
  (true_tvt - target). true_tvt = ? -- use u2net oof which stored true_tvt explicitly.
"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
D=H.load(); t=D["target"]; well=D["well"]

# recover true_tvt and last_known from exp144 oof.csv (has pred_tvt,true_tvt)
u=pd.read_csv(f"{ROOT}/EXP/exp144/retrain/full64_lr5e3/oof.csv")
assert np.all(well==u["wid"].values.astype("U8"))
true_tvt=u["true_tvt"].values.astype(float)
last_known=true_tvt - t           # = last_known_tvt (constant per well)
print("last_known check: per-well std of last_known (should be ~0):",
      pd.Series(last_known).groupby(well).std().abs().max())

def best_convex2(a,b,t):
    d=a-b;w=np.dot(t-b,d)/np.dot(d,d);w=min(max(w,0),1);return w*a+(1-w)*b,w
cur,_=best_convex2(D["proj_aug"],D["u2net_ks"],t); res_cur=cur-t; r_cur=H.rmse(cur,t)

def oracle_floor(r_cur,R,rho):
    mCC=r_cur**2;mXX=R**2;mCX=rho*np.sqrt(mCC*mXX);den=mCC+mXX-2*mCX
    if den<=1e-9:return r_cur,0.
    w=min(max((mCC-mCX)/den,0),1)
    return np.sqrt(max(w*w*mXX+(1-w)**2*mCC+2*w*(1-w)*mCX,0)),w

arms={}
# exp019 LGBM (already delta)
arms["lgbm019_well"]=np.load(f"{ROOT}/EXP/exp019/oof_stack_lgbm.npz")["oof_well"]
arms["lgbm019_tw"]  =np.load(f"{ROOT}/EXP/exp019/oof_stack_lgbm.npz")["oof_tw"]
# exp102 pos-regression: A0 raw_pred is absolute TVT -> delta
a0=np.load(f"{ROOT}/EXP/exp102/oof_A0_top50_tvt.npz")["raw_pred"]
a1=np.load(f"{ROOT}/EXP/exp102/oof_A1_top50dz_tvt.npz")["raw_pred"]
b1=np.load(f"{ROOT}/EXP/exp102/oof_B1_top50dz_pos.npz")["raw_pred"]
# detect absolute vs delta: if std~12 and centered near last_known range it's absolute TVT
print("a0 corr with true_tvt:",np.corrcoef(a0,true_tvt)[0,1]," std=%.1f"%a0.std())
# if a0 ~ true_tvt scale (absolute), delta=a0-last_known
arms["pos102_A0"]=a0-last_known
arms["pos102_A1"]=a1-last_known
arms["pos102_B1"]=b1-last_known

print(f"\ncurrent blend RMSE={r_cur:.4f}")
print(f"{'arm':16s} {'RMSE':>8s} {'res_corr':>9s} {'oracle_flr':>10s} {'w(X)':>6s}")
for nm,arr in arms.items():
    arr=np.asarray(arr,float)
    R=H.rmse(arr,t)
    rx=arr-t
    rho=np.dot(res_cur,rx)/np.sqrt(np.dot(res_cur,res_cur)*np.dot(rx,rx))
    flr,wx=oracle_floor(r_cur,R,rho)
    print(f"{nm:16s} {R:8.3f} {rho:9.3f} {flr:10.3f} {wx:6.3f}")

print("\n=== nested-CV 3-arm blend honest (proj_aug,u2net_ks,+arm) ===")
base2,_=H.nested_convex_blend(["proj_aug","u2net_ks"],D)
print(f"  baseline 2-arm: {base2:.4f}")
for nm,arr in arms.items():
    D[nm]=np.asarray(arr,float)
    r3,w3=H.nested_convex_blend(["proj_aug","u2net_ks",nm],D)
    print(f"  +{nm:16s}: {r3:.4f} (Δ={r3-base2:+.4f}) w={np.round(w3,3)}")
