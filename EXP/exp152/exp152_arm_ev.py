"""
exp152 — EV synthesis for a NEW orthogonal arm + headroom plot.
Plots the oracle floor as a function of (R, rho) and overlays where every REAL existing arm lands.
Also computes the *break-even* rho for a given R (the rho below which a new arm helps at all),
and a *meaningful* threshold (floor <= 7.90, i.e. -0.08 ft, the smallest gain we'd bother shipping).
"""
import numpy as np, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
D=H.load(); t=D["target"]

def best_convex2(a,b,t):
    d=a-b;w=np.dot(t-b,d)/np.dot(d,d);w=min(max(w,0),1);return w*a+(1-w)*b,w
cur,_=best_convex2(D["proj_aug"],D["u2net_ks"],t); res_cur=cur-t; r_cur=H.rmse(cur,t)

def floor(R,rho):
    mCC=r_cur**2;mXX=R**2;mCX=rho*np.sqrt(mCC*mXX);den=mCC+mXX-2*mCX
    if den<=1e-9:return r_cur
    w=min(max((mCC-mCX)/den,0),1)
    return np.sqrt(max(w*w*mXX+(1-w)**2*mCC+2*w*(1-w)*mCX,0))

# break-even rho: rho* where w(X)=0  =>  m_CX = m_CC  => rho* = r_cur/R  (for R>=r_cur)
print(f"current blend r_cur={r_cur:.4f}")
print("\nBreak-even rho (arm helps only if its residual-corr with blend is BELOW this):")
print("  rho* = r_cur / R   (for R>=r_cur)")
for R in [8.0,8.6,9.0,9.5,10.0,10.4,11.0]:
    rstar=min(r_cur/R,1.0)
    # rho for a MEANINGFUL gain (floor<=7.90): solve numerically
    rr=np.linspace(0,rstar,400); fl=[floor(R,x) for x in rr]
    idx=np.where(np.array(fl)<=7.90)[0]
    rho_meaning = rr[idx[-1]] if len(idx) else np.nan
    print(f"  R={R:5.1f}: break-even rho*={rstar:.3f} | rho for -0.08ft gain <= {rho_meaning:.3f}")

# real arms table
arms={
 "u2net_ks(CNN)":D["u2net_ks"],"hgb_top50":D["hgb_top50"],"hgb_likpf":D["hgb_likpf"],
 "lgbm019_well":np.load(f"{ROOT}/EXP/exp019/oof_stack_lgbm.npz")["oof_well"],
 "hgb076_top50":np.load(f"{ROOT}/EXP/exp076/oof_hgb_top50.npz")["d"],
}
pts=[]
for nm,arr in arms.items():
    R=H.rmse(arr,t); rx=arr-t
    rho=np.dot(res_cur,rx)/np.sqrt(np.dot(res_cur,res_cur)*np.dot(rx,rx))
    pts.append((nm,R,rho));

# plot heatmap of floor over (R,rho) with break-even & arm points
Rg=np.linspace(7,11.5,120); rg=np.linspace(0.3,0.95,120)
Z=np.array([[floor(R,rho) for R in Rg] for rho in rg])
fig,ax=plt.subplots(figsize=(9,6))
im=ax.contourf(Rg,rg,Z,levels=np.linspace(7.0,8.0,21),cmap="viridis_r",extend="both")
cs=ax.contour(Rg,rg,Z,levels=[7.90,7.95,7.977],colors=["w","w","r"],linewidths=[1,1,2])
ax.clabel(cs,fmt="%.3f")
# break-even curve rho=r_cur/R
Rline=np.linspace(r_cur,11.5,100); ax.plot(Rline, r_cur/Rline,"r--",lw=2,label="break-even ρ*=r_cur/R")
for nm,R,rho in pts:
    ax.scatter(R,rho,c="orange",s=70,edgecolor="k",zorder=5)
    ax.annotate(nm,(R,rho),fontsize=8,xytext=(4,4),textcoords="offset points",color="w")
ax.set_xlabel("new arm standalone RMSE (R)"); ax.set_ylabel("residual-corr with current blend (ρ)")
ax.set_title(f"Oracle floor of blending 3rd arm into current best ({r_cur:.3f}).\n"
             "Below red dashed = arm helps; real arms (orange) all sit ABOVE it.")
plt.colorbar(im,label="pooled RMSE floor")
ax.legend(loc="lower left")
plt.tight_layout(); plt.savefig(f"{ROOT}/EXP/exp152/exp152_arm_headroom.png",dpi=110)
print("\nsaved exp152_arm_headroom.png")
print("\nreal arms (R, rho, where they sit vs break-even):")
for nm,R,rho in pts:
    print(f"  {nm:16s} R={R:6.3f} rho={rho:.3f} break-even={min(r_cur/R,1):.3f}  -> {'HELPS' if rho<r_cur/R else 'no gain'}")
