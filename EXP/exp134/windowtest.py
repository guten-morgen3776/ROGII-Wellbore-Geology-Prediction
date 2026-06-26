"""exp134 window-size test: in the early eval zone (PS dist<500ft), how does the pre-PS lateral
reference window length (last 100/300/1000/all ft) affect GR-match quality @ TRUE eval TVT?
Also reports near-PS (<200ft) coverage by window."""
import os, glob, sys
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__)); BASE=os.path.abspath(os.path.join(HERE,'..','..','input','train'))
def incl_deg(df):
    dZ=df.Z.diff(); dXY=np.hypot(df.X.diff(),df.Y.diff()); return np.degrees(np.arctan2(dXY,-dZ))
def make_ref(tvt,gr):
    m=np.isfinite(tvt)&np.isfinite(gr); tvt,gr=tvt[m],gr[m]
    if len(tvt)<2: return None,None
    o=np.argsort(tvt);tvt,gr=tvt[o],gr[o]; u,idx=np.unique(tvt,return_inverse=True)
    g=np.zeros_like(u);c=np.zeros_like(u);np.add.at(g,idx,gr);np.add.at(c,idx,1.0); return u,g/c
def lk(t,g,x):
    if t is None: return np.full_like(x,np.nan)
    out=np.interp(x,t,g); out[(x<t.min())|(x>t.max())]=np.nan; return out
WINS=[100,300,1000,1e9]; LAB=['last100','last300','last1000','all']
res={w:([],[]) for w in WINS}  # (residuals, covered-bool)
paths=sorted(glob.glob(os.path.join(BASE,'*__horizontal_well.csv')))
if len(sys.argv)>1 and sys.argv[1].isdigit(): paths=paths[:int(sys.argv[1])]
for hp in paths:
    df=pd.read_csv(hp); df['incl']=incl_deg(df)
    kn=df[df.TVT_input.notna()];
    if len(kn)<5: continue
    md_ps=float(kn.iloc[-1].MD)
    latm=(df.incl.values>=85)&df.TVT_input.notna().values&df.GR.notna().values; lat=df[latm]
    if len(lat)<5: continue
    evm=df.TVT_input.isna().values&(df.incl.values>=85)&df.GR.notna().values&np.isfinite(df.TVT.values)
    ev=df[evm]; dPS=ev.MD.values-md_ps; early=(dPS>0)&(dPS<500)
    if early.sum()<5: continue
    te=ev.TVT.values[early].astype(float); ge=ev.GR.values[early].astype(float)
    for w in WINS:
        sub=lat[lat.MD.values>=md_ps-w] if w<1e9 else lat
        if len(sub)<3: continue
        T,G=make_ref(sub.TVT_input.values, sub.GR.values)
        gr=lk(T,G,te); cov=np.isfinite(gr)
        res[w][0].append((ge-gr)); res[w][1].append(cov)
print(f'=== window-size test | early zone PS<500ft | {len(paths)} wells ===')
print(f'{"window":>10} | {"cov%":>6} | {"RMSE(cov)":>9} | {"MAE(cov)":>8}')
for w,l in zip(WINS,LAB):
    if not res[w][0]: continue
    r=np.concatenate(res[w][0]); c=np.concatenate(res[w][1]).astype(bool)
    rc=r[c]; rc=rc[np.isfinite(rc)]
    print(f'{l:>10} | {c.mean()*100:5.1f} | {np.sqrt(np.mean(rc**2)):9.2f} | {np.mean(np.abs(rc)):8.2f}')
