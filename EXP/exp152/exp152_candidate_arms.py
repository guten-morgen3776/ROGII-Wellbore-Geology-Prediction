"""
exp152 NEW-ARM detour — measure REAL candidate arms: standalone RMSE, residual-corr with the
current best blend, and the (a) honest nested-CV blend gain when added, (b) diffuse screen.

Candidates (existing OOF on disk, same 3.78M points):
  exp072 top50 / dedup115         (HGB feature-pruned variants)
  exp076 hgb_137 / hgb_top50      (HGB pre-pruning)
  exp102 A0_tvt / B1_pos          (pos-regression reframing — possibly more orthogonal)
  exp141 widB top50               (HGB on a different fold map)
  exp019 stack_lgbm well / tw     (LGBM stack — different GBDT library!)
  hgb_likpf (9.54)                (likpf feature — already in harness)
"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"

D=H.load(); t=D["target"]; well=D["well"]

# current best blend
def best_convex2(a,b,t):
    d=a-b; w=np.dot(t-b,d)/np.dot(d,d); w=min(max(w,0),1); return w*a+(1-w)*b,w
cur,wb=best_convex2(D["proj_aug"],D["u2net_ks"],t)
res_cur=cur-t; r_cur=H.rmse(cur,t)
print(f"current blend RMSE={r_cur:.4f}")

# load extra candidate arms (all delta-space; some are TVT-delta already, some need conversion)
cands={}
def add(name,arr): cands[name]=np.asarray(arr,float)

add("hgb072_top50", np.load(f"{ROOT}/EXP/exp072/oof_top50.npz")["d_sub1"])
add("hgb072_dedup115", np.load(f"{ROOT}/EXP/exp072/oof_dedup115.npz")["d_sub1"])
add("hgb076_137", np.load(f"{ROOT}/EXP/exp076/oof_hgb_137.npz")["d"])
add("hgb076_top50", np.load(f"{ROOT}/EXP/exp076/oof_hgb_top50.npz")["d"])
add("hgb141_widB50", np.load(f"{ROOT}/EXP/exp141/oof_combined_top50_widB.npz")["raw"])
add("hgb_likpf", D["hgb_likpf"])
add("hgb_top50", D["hgb_top50"])

# exp102 pos-regression: raw_pred is TVT prediction (absolute), convert to delta
# delta = pred_tvt - last_known_tvt = raw_pred - (target_tvt - target_delta)... we only have target delta.
# last_known_tvt is constant per well; pred_delta = raw_pred - last_known. We can recover last_known via
# the fact that target = true_tvt - last_known. We don't have true_tvt here directly, but exp102 stored
# raw_pred as TVT. Use exp119 baseline: persistence pred delta=0 => last_known cancels in delta diff.
# Simplest: align by per-well demeaning won't work. Instead reconstruct last_known from any TVT-arm.
# u2net_ks delta = pred_tvt_u - true_tvt + target  => true_tvt - target = last_known is NOT stored.
# We have hgb_top50 as delta. exp075 oof d_sub1 is delta. Skip exp102 absolute unless we can map.
# Check if exp102 raw_pred is delta or absolute:
a0=np.load(f"{ROOT}/EXP/exp102/oof_A0_top50_tvt.npz")["raw_pred"]
print("exp102 A0 raw_pred stats: mean=%.2f std=%.2f min=%.2f max=%.2f"%(a0.mean(),a0.std(),a0.min(),a0.max()))
# If it's absolute TVT it'll be ~ -1000..+1000 range; if delta it'll be ~ +-50

print("\n=== candidate arm diagnostics ===")
print(f"{'arm':18s} {'RMSE':>8s} {'res_corr':>9s} {'blendgain':>10s} {'w(X)':>6s}")
def oracle_floor(r_cur,R,rho):
    mCC=r_cur**2;mXX=R**2;mCX=rho*np.sqrt(mCC*mXX);den=mCC+mXX-2*mCX
    if den<=1e-9: return r_cur,0.
    w=min(max((mCC-mCX)/den,0),1)
    return np.sqrt(max(w*w*mXX+(1-w)**2*mCC+2*w*(1-w)*mCX,0)),w

rows=[]
for nm,arr in cands.items():
    R=H.rmse(arr,t)
    res_x=arr-t
    rho=np.dot(res_cur,res_x)/np.sqrt(np.dot(res_cur,res_cur)*np.dot(res_x,res_x))  # raw 2nd-moment corr
    flr,wx=oracle_floor(r_cur,R,rho)
    rows.append((nm,R,rho,flr,wx))
    print(f"{nm:18s} {R:8.3f} {rho:9.3f} {flr:10.3f} {wx:6.3f}")

# Now: actual nested-CV 3-arm blend (proj_aug, u2net_ks, candidate) for the most promising
print("\n=== nested-CV 3-arm blend (proj_aug,u2net_ks,+candidate) honest ===")
# register candidate into D temporarily
best2,_=H.nested_convex_blend(["proj_aug","u2net_ks"],D)
print(f"  baseline 2-arm nested: {best2:.4f}")
for nm,arr in cands.items():
    D[nm]=arr
    r3,w3=H.nested_convex_blend(["proj_aug","u2net_ks",nm],D)
    print(f"  +{nm:18s}: nested={r3:.4f}  (Δ={r3-best2:+.4f})  w={np.round(w3,3)}")
