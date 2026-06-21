"""
C2 final lens: reconcile with the FITTED nugget and decompose.
 - The fitted exponential variogram nugget c0=61.7 (sqrt 7.85ft). Where does it sit
   relative to robust vs mean cross-well gamma at near-lag?
 - Is the near-lag gamma EXTRAPOLATED-to-zero ~ c0, or ~110-120 (claim)?
   Fit a tiny exponential to the robust (Cressie-Hawkins) and to the mean cross-well
   svario over 0-400ft and read the intercept (nugget) each implies.
 - implied per-well sigma: if gamma_nugget = sigma^2 (two iid wells), sigma=sqrt(gamma).
"""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
DOM = "EGFDL"
sys.path.insert(0, str(ROOT / "EXP" / "exp021"))
import exp021_offset_uk as E
STEP = E.STEP
files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))

Xs,Ys,Vdt,Wid=[],[],[],[]
for wi,f in enumerate(files):
    df=pd.read_csv(f,usecols=["X","Y","Z",DOM]).dropna()
    ds=df.iloc[::STEP]; x=ds.X.values.astype(float); y=ds.Y.values.astype(float)
    form=ds[DOM].values.astype(float); n=len(x)
    if n<5: continue
    A=np.c_[np.ones(n),x-x.mean(),y-y.mean()]; coef,*_=np.linalg.lstsq(A,form,rcond=None)
    Xs.append(x);Ys.append(y);Vdt.append(form-A@coef);Wid.append(np.full(n,wi))
Xs=np.concatenate(Xs);Ys=np.concatenate(Ys);Vdt=np.concatenate(Vdt);Wid=np.concatenate(Wid)
tree=cKDTree(np.c_[Xs,Ys])
bins=np.array([0,25,50,75,100,150,200,300,400,600,900,1400,2200],float)
pairs=tree.query_pairs(r=2200,output_type="ndarray")
pairs=pairs[Wid[pairs[:,0]]!=Wid[pairs[:,1]]]
hh=np.hypot(Xs[pairs[:,0]]-Xs[pairs[:,1]],Ys[pairs[:,0]]-Ys[pairs[:,1]])
d=Vdt[pairs[:,0]]-Vdt[pairs[:,1]]; gg=0.5*d*d
idx=np.digitize(hh,bins)-1
lags,gm,gch,cnts=[],[],[],[]
for b in range(len(bins)-1):
    mb=idx==b
    if mb.sum()>50:
        lags.append(0.5*(bins[b]+bins[b+1])); gm.append(gg[mb].mean())
        dd=d[mb]; ch=(np.mean(np.abs(dd)**0.5))**4/(0.457+0.494/len(dd))/2.0
        gch.append(ch); cnts.append(mb.sum())
lags=np.array(lags);gm=np.array(gm);gch=np.array(gch)
def expv(h,c0,c,a): return c0+c*(1-np.exp(-h/a))
for arr,name in [(gm,"MEAN gamma"),(gch,"Cressie-Hawkins gamma")]:
    try:
        p,_=curve_fit(expv,lags,arr,p0=[50,150,1000],bounds=([0,0,50],[2000,5000,8000]),maxfev=20000)
        print(f"[{name}] fitted exp: c0(nugget)={p[0]:.1f} (sqrt={np.sqrt(p[0]):.2f}ft, per-well sigma={np.sqrt(p[0]):.2f}ft) "
              f"sill_c={p[1]:.1f} a={p[2]:.0f}")
    except Exception as e:
        print(name,"fit failed",e)
print("\nbinned (detrended, diff-well):")
for L,a,b,c in zip(lags,gm,gch,cnts):
    print(f"  lag {L:6.0f}  mean_g={a:7.1f}(RMS{np.sqrt(2*a):5.1f})  CH_g={b:6.1f}(RMS{np.sqrt(2*b):5.1f})  pairs={c}")
print(f"\n[ref] fitted EGFDL nugget from partA = c0=61.7 sqrt=7.85ft; claim: gamma<75~110-120,RMS~15,sigma~10")
