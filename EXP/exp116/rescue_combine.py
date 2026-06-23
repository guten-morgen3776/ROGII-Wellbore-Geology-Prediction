"""
exp116 rescue combine (ALL LEAK-FREE): 最良 operational を確定。
 term A: deviation correction  -c*(dZ - bnb_lf*dN)   (bnb_lf=近傍pre-PS構造ディップを方位投影)
 term B: level residual offset  +kap*IDW(neighbor (eval_mean - their tps))
両方とも eval真値は『近傍井のもの』だけ使用 = 標的にはリーク無。
honest GroupKFold OOF で (c, kap) を別foldで選び pooled RMSE。
"""
import os, glob
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train"); OUT = os.path.dirname(os.path.abspath(__file__))
ref = pd.read_csv(os.path.join(OUT, "well_features.csv")).set_index("case")
az_rad = np.radians(ref["azimuth"].values); U_all = np.c_[np.sin(az_rad), np.cos(az_rad)]
PSxy = ref[["ps_x","ps_y"]].values; grp_all = ref["grp"].values
cases_ref = ref.index.to_numpy(); cidx = {c:i for i,c in enumerate(cases_ref)}

wells={}
for f in sorted(glob.glob(os.path.join(TRAIN,"*__horizontal_well.csv"))):
    case=os.path.basename(f).split("__")[0]
    if case not in cidx: continue
    df=pd.read_csv(f); md,Z,TVT=df["MD"].values,df["Z"].values,df["TVT"].values
    X,Y,EG=df["X"].values,df["Y"].values,df["EGFDL"].values
    known=df["TVT_input"].notna().values; ev=~known
    if ev.sum()==0 or known.sum()<20: continue
    ps=np.where(known)[0][-1]
    kk=np.where(known)[0]; n_k=len(kk); tail=slice(int(n_k*0.5),n_k)
    mt=md[kk][tail]; et=EG[kk][tail]; mok=np.isfinite(et)
    b_self_lf=float(np.polyfit(mt[mok]-mt[mok][0],et[mok]-np.nanmean(et[mok]),1)[0]) if (mok.sum()>5 and (mt[mok].max()-mt[mok].min())>50) else 0.0
    wells[case]=dict(dZ=Z[ev]-Z[ps],dN=md[ev]-md[ps],true=TVT[ev],tps=TVT[ps],
                     b_self_lf=b_self_lf,eval_mean=float(TVT[ev].mean()),u=U_all[cidx[case]])
cases=list(wells.keys()); print(f"n={len(cases)}")

tree=cKDTree(PSxy)
def nbinfo(K=12):
    bnb={};lvl={}
    for case in cases:
        i=cidx[case]; d,nb=tree.query(PSxy[i],k=K+1)
        keep=[(jj,dd) for jj,dd in zip(nb,d) if jj!=i][:K]
        u_nb=np.array([wells[cases_ref[j]]["u"] for j,_ in keep if cases_ref[j] in wells])
        b_nb=np.array([wells[cases_ref[j]]["b_self_lf"] for j,_ in keep if cases_ref[j] in wells])
        if len(b_nb)>=2:
            D,*_=np.linalg.lstsq(u_nb,b_nb,rcond=None); bnb[case]=float(D@wells[case]["u"])
        else: bnb[case]=0.0
        vals,wts=[],[]
        for j,dd in keep:
            cj=cases_ref[j]
            if cj in wells:
                vals.append(wells[cj]["eval_mean"]-wells[cj]["tps"]); wts.append(1.0/(dd+1.0))
        lvl[case]=float(np.sum(np.array(vals)*np.array(wts))/np.sum(wts)) if vals else 0.0
    return bnb,lvl
BNB,LVL=nbinfo(12)
SS={c:dict(base=wells[c]["tps"]-wells[c]["true"],dZ=wells[c]["dZ"],dN=wells[c]["dN"],n=len(wells[c]["true"])) for c in cases}

def rmse(subset,c,kap):
    tot=0.0;n=0
    for k in subset:
        s=SS[k];dev=s["dZ"]-BNB[k]*s["dN"]
        err=s["base"]-c*dev+kap*LVL[k]
        tot+=float(np.sum(err*err));n+=s["n"]
    return np.sqrt(tot/n)

PERS=rmse(cases,0.0,0.0); print(f"persistence={PERS:.4f}")
cgrid=[0.0,0.04,0.06,0.08,0.1,0.12]; kgrid=[0.0,0.2,0.35,0.5,0.65]
best=min([(c,k,rmse(cases,c,k)) for c in cgrid for k in kgrid],key=lambda x:x[2])
print(f"full-773 best: c={best[0]} kap={best[1]} rmse={best[2]:.4f} gain={PERS-best[2]:+.4f}")
print(f"  devonly best: {min(rmse(cases,c,0.0) for c in cgrid):.4f}")
print(f"  lvlonly best: {min(rmse(cases,0.0,k) for k in kgrid):.4f}")

uniq=np.unique([grp_all[cidx[c]] for c in cases]);rng=np.random.RandomState(0)
folds=np.array_split(rng.permutation(uniq),5);g2f={}
for fi,gs in enumerate(folds):
    for g in gs:g2f[g]=fi
cf={c:g2f[grp_all[cidx[c]]] for c in cases}
grid=[(c,k) for c in cgrid for k in kgrid]
tot=0;n=0;ch=[]
for fi in range(5):
    tr=[c for c in cases if cf[c]!=fi];te=[c for c in cases if cf[c]==fi]
    th=min(grid,key=lambda t:rmse(tr,t[0],t[1]));ch.append(th)
    for k in te:
        s=SS[k];dev=s["dZ"]-BNB[k]*s["dN"];err=s["base"]-th[0]*dev+th[1]*LVL[k]
        tot+=float(np.sum(err*err));n+=s["n"]
oofr=np.sqrt(tot/n)
print(f"\nHONEST OOF combined (LEAK-FREE): {oofr:.4f} gain={PERS-oofr:+.4f} chosen={ch}")
print("DONE")
