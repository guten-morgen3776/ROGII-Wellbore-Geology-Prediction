import glob, os
import numpy as np, pandas as pd
ROOT="/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN=os.path.join(ROOT,"input","train")
def rstd(x): x=np.asarray(x); return 1.4826*np.median(np.abs(x-np.median(x)))
files=sorted(glob.glob(os.path.join(TRAIN,"*__horizontal_well.csv")))
wells=[os.path.basename(f).split("__")[0] for f in files]
# geology offset AFTER subtracting per-well L_w: is litho-dependence within-well real?
geo_resid_raw={}; geo_resid_demean={}; geo_wells={}
for w in wells:
    hz=pd.read_csv(os.path.join(TRAIN,f"{w}__horizontal_well.csv"))
    tw=pd.read_csv(os.path.join(TRAIN,f"{w}__typewell.csv"))
    tvt=hz["TVT"].to_numpy(float); gr=hz["GR"].to_numpy(float); tin=hz["TVT_input"].to_numpy(float)
    tt=tw["TVT"].to_numpy(float); tg=tw["GR"].to_numpy(float); tgeo=tw["Geology"].astype("object").to_numpy()
    known=~np.isnan(tin); th=tvt[known]; gh=gr[known]
    ok=np.isfinite(th)&np.isfinite(gh); th,gh=th[ok],gh[ok]
    m=np.isfinite(tt)&np.isfinite(tg); tt2,tg2,geo2=tt[m],tg[m],tgeo[m]
    if len(th)<100 or len(tt2)<50: continue
    o=np.argsort(tt2); tt2,tg2,geo2=tt2[o],tg2[o],geo2[o]
    inb=(th>=tt2.min())&(th<=tt2.max())
    if inb.sum()<100: continue
    ti=th[inb]; gtw=np.interp(ti,tt2,tg2); r=gh[inb]-gtw
    Lw=np.median(r)
    idx=np.clip(np.searchsorted(tt2,ti),0,len(tt2)-1); labs=geo2[idx]
    for lab,rr in zip(labs,r):
        if isinstance(lab,str) and lab.strip():
            geo_resid_raw.setdefault(lab,[]).append(rr)
            geo_resid_demean.setdefault(lab,[]).append(rr-Lw)  # remove per-well level
            geo_wells.setdefault(lab,set()).add(w)
print(f"{'lab':14s} {'n':>8s} {'med_raw':>8s} {'med_dem':>8s} {'nwells':>6s}")
rows=[]
for lab in sorted(geo_resid_raw,key=lambda l:-len(geo_resid_raw[l])):
    v=np.array(geo_resid_raw[lab]); vd=np.array(geo_resid_demean[lab]); nw=len(geo_wells[lab])
    if len(v)>=200:
        rows.append((lab,len(v),np.median(v),np.median(vd),nw))
        print(f"{lab:14s} {len(v):8d} {np.median(v):8.2f} {np.median(vd):8.2f} {nw:6d}")
meds_raw=np.array([r[2] for r in rows]); meds_dem=np.array([r[3] for r in rows])
print(f"\nspread RAW: std={np.std(meds_raw):.3f} range={meds_raw.max()-meds_raw.min():.3f}")
print(f"spread DEMEANED(remove L_w): std={np.std(meds_dem):.3f} range={meds_dem.max()-meds_dem.min():.3f}")
# how many wells contribute to the extreme labels?
print("\nExtreme labels well-counts (UBHL, LTGT, UPSN, UL_THL):")
for lab in ["UBHL","LTGT","UPSN","UL_THL","EGFDL","ANCC"]:
    if lab in geo_wells: print(f"  {lab}: {len(geo_wells[lab])} wells")
