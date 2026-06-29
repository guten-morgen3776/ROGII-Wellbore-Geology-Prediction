import glob, os, hashlib
import numpy as np, pandas as pd
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN=os.path.join(ROOT,"input","train")
def rstd(x): x=np.asarray(x); return 1.4826*np.median(np.abs(x-np.median(x)))
files=sorted(glob.glob(os.path.join(TRAIN,"*__horizontal_well.csv")))
wells=[os.path.basename(f).split("__")[0] for f in files]
L=[]; md5={}; meanZ=[]; meanX=[]; meanY=[]; wlist=[]
for w in wells:
    hz=pd.read_csv(os.path.join(TRAIN,f"{w}__horizontal_well.csv"))
    tp=os.path.join(TRAIN,f"{w}__typewell.csv")
    md5[w]=hashlib.md5(open(tp,"rb").read()).hexdigest()
    tw=pd.read_csv(tp)
    tvt=hz["TVT"].to_numpy(float); gr=hz["GR"].to_numpy(float); tin=hz["TVT_input"].to_numpy(float)
    Z=hz["Z"].to_numpy(float)
    tt=tw["TVT"].to_numpy(float); tg=tw["GR"].to_numpy(float)
    known=~np.isnan(tin)
    th=tvt[known]; gh=gr[known]
    ok=np.isfinite(th)&np.isfinite(gh); th,gh=th[ok],gh[ok]
    m=np.isfinite(tt)&np.isfinite(tg); tt2,tg2=tt[m],tg[m]
    if len(th)<100 or len(tt2)<50: continue
    o=np.argsort(tt2); tt2,tg2=tt2[o],tg2[o]
    inb=(th>=tt2.min())&(th<=tt2.max())
    if inb.sum()<100: continue
    gtw=np.interp(th[inb],tt2,tg2)
    r=gh[inb]-gtw
    L.append(np.median(r)); wlist.append(w)
    meanZ.append(np.nanmean(Z)); meanX.append(np.nanmean(hz["X"])); meanY.append(np.nanmean(hz["Y"]))
L=np.array(L); meanZ=np.array(meanZ); meanX=np.array(meanX); meanY=np.array(meanY)
print(f"n={len(L)} mean={L.mean():.4f} median={np.median(L):.4f} plain_std={np.std(L):.4f} robust_std={rstd(L):.4f}")
# env regression R2 (X,Y,Z only, no incl/dogleg)
Xd=np.column_stack([meanX,meanY,meanZ]); Xd=(Xd-Xd.mean(0))/(Xd.std(0)+1e-9)
A=np.column_stack([np.ones(len(Xd)),Xd])
c,*_=np.linalg.lstsq(A,L,rcond=None); pred=A@c
r2=1-np.sum((L-pred)**2)/np.sum((L-L.mean())**2)
print(f"R2 on (X,Y,Z)={r2:.4f}  corr_L_Z={np.corrcoef(L,meanZ)[0,1]:.4f}")
# shared-tw null test (independent)
df=pd.DataFrame({"w":wlist,"L":L,"md5":[md5[w] for w in wlist]})
sizes=df["md5"].value_counts(); shared=sizes[sizes>=2]
print(f"shared groups>=2: {len(shared)} wells={int(shared.sum())}")
obs_within=[]
for h,sub in df.groupby("md5"):
    if len(sub)>=2: obs_within.append(np.var(sub["L"].to_numpy()))
obs=np.mean(obs_within)
rng=np.random.default_rng(1)
grp_sizes=[len(sub) for h,sub in df.groupby("md5") if len(sub)>=2]
nullvals=[]
for _ in range(2000):
    nv=[]
    for sz in grp_sizes:
        samp=rng.choice(df["L"].to_numpy(),sz,replace=False)
        nv.append(np.var(samp))
    nullvals.append(np.mean(nv))
nullvals=np.array(nullvals)
p=(np.sum(nullvals<=obs)+1)/(len(nullvals)+1)
print(f"shared within-var obs={obs:.4f} null_mean={nullvals.mean():.4f} p(obs more similar)={p:.4f}")
