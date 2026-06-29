"""
exp153 — best clean global formula + transfer screen.
Best clean terms:  dip = c*(b_pred80*dN - dz);  GR-level = likpf per-well level;
                   neighbor IDW level (weak).
Report honest CV, diffuse screen vs persistence and vs exp116, and quantify the
irreducible formula gap (= per-well level offset, oracle 8.34).
"""
import numpy as np, pandas as pd, os, sys
from scipy.spatial import cKDTree
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0,os.path.join(ROOT,"EXP/exp152")); import harness as H

z=np.load(os.path.join(ROOT,"EXP/exp153/terms.npz"),allow_pickle=True)
target=z["target"].astype(np.float64); well=z["well"]; group=z["group"]
dz=z["dz"]; md_since=z["md_since"]; bp=z["bp"]
hgb=z["hgb_top50"]; likpf=z["hgb_likpf"]
folds=H.well_folds(well,group,K=5,seed=0)
wells_arr=np.array([str(w) for w in well])

ea=pd.read_csv(os.path.join(ROOT,"EXP/exp116/estimation_accuracy.csv")); ea["case"]=ea["case"].astype(str)
cases=ea["case"].values; pos=np.column_stack([ea["psx"].values,ea["psy"].values])
N=len(cases); tree=cKDTree(pos)
df=pd.DataFrame({"w":wells_arr,"t":target}); lev_true=df.groupby("w")["t"].mean().reindex(cases).values
def idw_level(K=12,power=2.0):
    out=np.empty(N)
    for i in range(N):
        d,nn=tree.query(pos[i],k=K+1); nb=np.array([j for j in nn if j!=i][:K])
        dd=np.hypot(*(pos[nb]-pos[i]).T); w=1.0/np.maximum(dd,1.0)**power; w/=w.sum()
        out[i]=np.sum(w*lev_true[nb])
    return out
def perpoint(bw): m=dict(zip(cases,bw)); return np.array([m[w] for w in wells_arr])
Lidw=perpoint(idw_level(12))
likinc=likpf-hgb
liklev=pd.DataFrame({"w":wells_arr,"v":likinc}).groupby("w")["v"].mean().reindex(cases).values
Llik=perpoint(liklev)
dipterm=bp*md_since-dz

def fit(cols):
    A=np.column_stack(cols); pred=np.zeros_like(target)
    for k in range(5):
        tr=folds!=k; te=folds==k
        w,*_=np.linalg.lstsq(A[tr],target[tr],rcond=None); pred[te]=A[te]@w
    return pred
def cv(cols): return H.rmse(fit(cols),target)

persist=np.zeros_like(target)
exp116_pred=fit([dipterm])  # 1-coef formula

print("=== BEST CLEAN GLOBAL FORMULA ladder ===")
print(f"  persistence                         : {H.rmse(persist,target):.4f}")
print(f"  [1] c*(b*dN - dz)        (exp116)    : {cv([dipterm]):.4f}")
print(f"  [2] +likpf level                     : {cv([dipterm,Llik]):.4f}")
print(f"  [3] +likpf +IDW level                : {cv([dipterm,Llik,Lidw]):.4f}")
best=fit([dipterm,Llik,Lidw])
print(f"\n  reference HGB={H.rmse(hgb,target):.4f}  stack={H.rmse(z['proj_aug'],target):.4f}")
print(f"  oracle (+true level)                 : {cv([dipterm,lev_true[np.searchsorted.__self__ if False else 0]*0+0]):.4f}" if False else "")

# transfer screen: diffuse vs persistence and vs exp116
print("\n=== transfer screen: best formula vs exp116 (1-coef) ===")
sc=H.diffuse_screen(best, exp116_pred, target, well)
for k,v in sc.items(): print(f"  {k}: {round(v,4) if isinstance(v,float) else v}")

print("\n=== transfer screen: exp116 vs persistence ===")
sc2=H.diffuse_screen(exp116_pred, persist, target, well)
for k,v in sc2.items(): print(f"  {k}: {round(v,4) if isinstance(v,float) else v}")

# final coefs for reporting
A=np.column_stack([dipterm,Llik,Lidw]); cf,*_=np.linalg.lstsq(A,target,rcond=None)
print("\n  full-fit coefs [dip, likpf_lev, idw_lev]:", np.round(cf,4).tolist())
Ad=dipterm[:,None]; cfd,*_=np.linalg.lstsq(Ad,target,rcond=None)
print("  exp116 1-coef c:", round(float(cfd[0]),4))
