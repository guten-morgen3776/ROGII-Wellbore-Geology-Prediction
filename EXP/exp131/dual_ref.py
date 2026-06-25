import pandas as pd, numpy as np, glob, os
PATHS=sorted(glob.glob('input/train/*__horizontal_well.csv'))
def incl_deg(df):
    dZ=df.Z.diff(); dXY=np.hypot(df.X.diff(),df.Y.diff())
    return np.degrees(np.arctan2(dXY,-dZ))
def make_ref(tvt,gr):
    m=np.isfinite(tvt)&np.isfinite(gr); tvt,gr=tvt[m],gr[m]
    o=np.argsort(tvt);tvt,gr=tvt[o],gr[o]
    u,idx=np.unique(tvt,return_inverse=True)
    g=np.zeros_like(u);c=np.zeros_like(u);np.add.at(g,idx,gr);np.add.at(c,idx,1.0)
    return u,g/c
def lk(t,g,x):
    out=np.interp(x,t,g);out[(x<t.min())|(x>t.max())]=np.nan;return out

D,H,EB,ET=[],[],[],[]
for hp in PATHS:
    df=pd.read_csv(hp); df['incl']=incl_deg(df)
    hor=df.incl.values>=85; il=np.argmax(hor) if hor.any() else len(df)
    build=df.iloc[:il]
    Ta,Ga=make_ref(build.TVT.values,build.GR.values)
    tw=pd.read_csv(hp.replace('__horizontal_well','__typewell')); Tb,Gb=make_ref(tw.TVT.values,tw.GR.values)
    if len(Ta)<5 or len(Tb)<5: continue
    ev=df[(df.incl.values>=85)&df.TVT_input.isna()&df.GR.notna()]
    if len(ev)<10: continue
    t=ev.TVT.values; h=ev.GR.values
    gA=lk(Ta,Ga,t); gB=lk(Tb,Gb,t)
    ok=np.isfinite(gB)  # typewell ~always covers
    bx,by=build.X.values,build.Y.values
    d=np.sqrt((ev.X.values[:,None]-bx[None,:])**2+(ev.Y.values[:,None]-by[None,:])**2).min(axis=1)
    D.append(d[ok]); H.append(h[ok]); EB.append((h-gA)[ok]); ET.append((h-gB)[ok])
D=np.concatenate(D); H=np.concatenate(H); EB=np.concatenate(EB); ET=np.concatenate(ET)
# EB is NaN where own-build doesn't cover that TVT
cov=np.isfinite(EB)
print('total eval points (typewell-covered):', len(D))
print('own-build also covers:', cov.sum(), '(%.1f%%)'%(100*cov.mean()))
print()
def rmse(x): return np.sqrt(np.nanmean(x**2))
# baselines
print('=== POOLED matching RMSE (all typewell-covered eval points) ===')
print('typewell only          : %.3f API'%rmse(ET))
# own-build only where it covers (else undefined) -> report on covered subset vs tw on same subset
print('  [on own-build-covered subset only] typewell %.3f / own-build %.3f'%(rmse(ET[cov]), rmse(EB[cov])))
print()
# ---- distance-binned optimal convex weight w* (build vs typewell) on COVERED points ----
edges=np.array([0,200,500,1000,1500,2000,2500,3000,4000,5000,1e9])
cent=[100,350,750,1250,1750,2250,2750,3500,4500,7000]
print('=== per-distance-bin optimal weight on own-build (covered points) ===')
print(' dist[ft]   |  n_cov | tw RMSE | build RMSE | w*build | combo RMSE')
wstar=np.zeros(len(edges)-1)
for b in range(len(edges)-1):
    m=cov&(D>=edges[b])&(D<edges[b+1])
    if m.sum()<200: 
        wstar[b]=0.0
        print('  %-9s | %6d | (too few)'%(f'{edges[b]:.0f}-{edges[b+1]:.0f}',m.sum())); continue
    eb,et=EB[m],ET[m]
    den=np.mean((et-eb)**2)
    w=np.mean(et*(et-eb))/den if den>1e-9 else 0.0
    w=min(max(w,0.0),1.0)  # convex
    wstar[b]=w
    combo=w*eb+(1-w)*et
    print('  %-9s | %6d | %6.2f  | %8.2f   | %5.2f   | %6.2f'%(f'{edges[b]:.0f}-{edges[b+1]:.0f}',m.sum(),rmse(et),rmse(eb),w,rmse(combo)))
# ---- build full combined residual for ALL points (uncovered -> tw only) ----
bi=np.clip(np.digitize(D,edges)-1,0,len(wstar)-1)
w_opt=np.where(cov, wstar[bi], 0.0)
eb_fill=np.where(cov,EB,0.0)
combo_opt = w_opt*eb_fill + (1-w_opt)*ET
# deployable fixed rule: linear ramp w=clip(1-d/2400,0,1), only where covered
w_fix=np.where(cov, np.clip(1-D/2400.0,0,1), 0.0)
combo_fix = w_fix*eb_fill + (1-w_fix)*ET
print()
print('=== POOLED over ALL eval points (own-build uncovered -> typewell fallback) ===')
print('typewell only                       : %.3f API'%rmse(ET))
print('distance combo (fixed rule 1-d/2400): %.3f API  (%+.3f)'%(rmse(combo_fix), rmse(combo_fix)-rmse(ET)))
print('distance combo (optimal per-bin w*) : %.3f API  (%+.3f)  <- ceiling'%(rmse(combo_opt), rmse(combo_opt)-rmse(ET)))
np.savez('EXP/exp131/dual_ref.npz', D=D, EB=EB, ET=ET, cov=cov, edges=edges, wstar=wstar)
print('\nsaved arrays EXP/exp131/dual_ref.npz')
