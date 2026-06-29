"""
exp153 — can a SIMPLE leak-free dip estimator beat b_pred80 (rmse_b=0.0044, CV 12.17)?
Dip b_am1 is a smooth spatial field (azimuth-projected structural gradient).
Try better neighbor estimators, all LOO leak-free, all SIMPLE:
  - more/fewer neighbors K
  - IDW power
  - planar dip-gradient fit (exp116 default) vs constant IDW of b_am1
  - directional projection onto own azimuth
The formula stays  dTVT = c*(b*dN - dz).  Honest group-CV on the formula.
"""
import numpy as np, pandas as pd, os, sys, glob
from scipy.spatial import cKDTree
ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H

z = np.load(os.path.join(ROOT, "EXP/exp153/terms.npz"), allow_pickle=True)
target = z["target"].astype(np.float64); well = z["well"]; group = z["group"]
dz = z["dz"]; md_since = z["md_since"]
folds = H.well_folds(well, group, K=5, seed=0)
wells_arr = np.array([str(w) for w in well])

ea = pd.read_csv(os.path.join(ROOT, "EXP/exp116/estimation_accuracy.csv"))
ea["case"]=ea["case"].astype(str)
cases = ea["case"].values
psx=ea["psx"].values; psy=ea["psy"].values
ux=ea["ux"].values; uy=ea["uy"].values
b_am1=ea["b_am1"].values
pos=np.column_stack([psx,psy]); U=np.column_stack([ux,uy])
N=len(cases)
tree=cKDTree(pos)

def perpoint(bdict):
    m=dict(zip(cases,bdict)); return np.array([m[w] for w in wells_arr])
def cv_for_b(bw):
    bp=perpoint(bw); A=(bp*md_since - dz)[:,None]; pred=np.zeros_like(target)
    for k in range(5):
        tr=folds!=k; te=folds==k
        w,*_=np.linalg.lstsq(A[tr],target[tr],rcond=None); pred[te]=A[te]@w
    return H.rmse(pred,target)

def estimate(K, power=2.0, mode="plane"):
    """LOO neighbor dip. mode: 'idw'=IDW of b_am1; 'plane'=planar gradient fit proj onto own az;
       'planeq'= + quadratic xy terms."""
    out=np.empty(N)
    for i in range(N):
        d,nn=tree.query(pos[i],k=K+1)
        nb=np.array([j for j in nn if j!=i][:K])
        dd=np.hypot(*(pos[nb]-pos[i]).T)
        w=1.0/np.maximum(dd,1.0)**power; w/=w.sum()
        if mode=="idw":
            out[i]=np.sum(w*b_am1[nb])
        elif mode=="plane":
            Uw=U[nb]*np.sqrt(w)[:,None]; bw=b_am1[nb]*np.sqrt(w)
            Dg,*_=np.linalg.lstsq(Uw,bw,rcond=None); out[i]=Dg@U[i]
        elif mode=="planeq":
            # design: ux,uy,ux^2,uy^2,ux*uy  projected — approximate dip as bilinear in az
            ax,ay=U[nb,0],U[nb,1]
            X=np.column_stack([ax,ay,ax*ay,ax*ax,ay*ay])*np.sqrt(w)[:,None]
            yv=b_am1[nb]*np.sqrt(w)
            cc,*_=np.linalg.lstsq(X,yv,rcond=None)
            o=U[i]; out[i]=cc@np.array([o[0],o[1],o[0]*o[1],o[0]**2,o[1]**2])
    return out

print("baseline b_pred80 CV:", round(cv_for_b(ea['b_pred80'].values),4),
      " rmse_b:", round(np.sqrt(np.mean((ea['b_pred80'].values-b_am1)**2)),4))
print()
for mode in ["idw","plane","planeq"]:
    for K in [8,12,20,40,80,150]:
        for power in [2.0]:
            bw=estimate(K,power,mode)
            err=np.sqrt(np.mean((bw-b_am1)**2))
            print(f"  mode={mode:7s} K={K:3d} p={power}: CV={cv_for_b(bw):.4f}  rmse_b={err:.4f}")
    print()
