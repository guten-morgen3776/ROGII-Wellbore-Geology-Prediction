import pandas as pd, numpy as np, glob, os
PATHS = sorted(glob.glob('input/train/*__horizontal_well.csv'))
def incl_deg(df):
    dZ=df.Z.diff(); dXY=np.hypot(df.X.diff(),df.Y.diff())
    return np.degrees(np.arctan2(dXY,-dZ))
def make_ref(tvt,gr):
    m=np.isfinite(tvt)&np.isfinite(gr); tvt,gr=tvt[m],gr[m]
    o=np.argsort(tvt); tvt,gr=tvt[o],gr[o]
    u,idx=np.unique(tvt,return_inverse=True)
    g=np.zeros_like(u);c=np.zeros_like(u); np.add.at(g,idx,gr);np.add.at(c,idx,1.0)
    return u,g/c
def lk(t,g,x):
    out=np.interp(x,t,g); out[(x<t.min())|(x>t.max())]=np.nan; return out

rows=[]
for hp in PATHS:
    df=pd.read_csv(hp); df['incl']=incl_deg(df)
    hor=df.incl.values>=85; il=np.argmax(hor) if hor.any() else len(df)
    build=df.iloc[:il]
    Ta,Ga=make_ref(build.TVT.values,build.GR.values)
    tw=pd.read_csv(hp.replace('__horizontal_well','__typewell')); Tb,Gb=make_ref(tw.TVT.values,tw.GR.values)
    if len(Ta)<5 or len(Tb)<5: continue
    ev=df[df.TVT_input.isna()&(df.incl.values>=85)&df.GR.notna()]
    if len(ev)<10: continue
    t=ev.TVT.values; grh=ev.GR.values
    GA=lk(Ta,Ga,t); GB=lk(Tb,Gb,t)
    both=np.isfinite(GA)&np.isfinite(GB)
    if both.sum()<5: continue
    # XY distance from each eval point to nearest BUILD point (~along-lateral dist from heel)
    bx,by=build.X.values,build.Y.values
    ex,ey=ev.X.values,ev.Y.values
    d=np.sqrt((ex[:,None]-bx[None,:])**2+(ey[:,None]-by[None,:])**2).min(axis=1)
    for i in np.where(both)[0]:
        rows.append((d[i], abs(grh[i]-GA[i]), abs(grh[i]-GB[i])))
A=np.array(rows)  # dist, |res_build|, |res_tw|
dist,rb,rt=A[:,0],A[:,1],A[:,2]
print('n points', len(A))
# bins by distance-from-build (heel) in ft
edges=[0,200,500,1000,2000,3000,5000,1e9]
labs=['0-200','200-500','500-1k','1-2k','2-3k','3-5k','5k+']
print('\n dist-from-heel(ft) |  n   | own-build MAE | typewell MAE | build_advantage(tw-build)')
for lo,hi,lab in zip(edges[:-1],edges[1:],labs):
    m=(dist>=lo)&(dist<hi)
    if m.sum()<50: 
        print(f'  {lab:>10} | {m.sum():5d} | (too few)'); continue
    mb=np.mean(rb[m]); mt=np.mean(rt[m])
    print(f'  {lab:>10} | {m.sum():6d} | {mb:11.2f}  | {mt:10.2f}  | {mt-mb:+.2f}')
print('\n(+ = own-build better; hypothesis predicts large + near heel, shrinking/negative far)')
