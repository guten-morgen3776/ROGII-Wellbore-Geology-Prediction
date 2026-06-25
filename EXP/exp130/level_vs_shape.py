import pandas as pd, numpy as np, glob, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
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

rows=[]
for hp in PATHS:
    df=pd.read_csv(hp);df['incl']=incl_deg(df)
    hor=df.incl.values>=85; il=np.argmax(hor) if hor.any() else len(df)
    build=df.iloc[:il]
    Ta,Ga=make_ref(build.TVT.values,build.GR.values)
    tw=pd.read_csv(hp.replace('__horizontal_well','__typewell'));Tb,Gb=make_ref(tw.TVT.values,tw.GR.values)
    if len(Ta)<5 or len(Tb)<5: continue
    # KNOWN lateral points -> level-calibrate each reference (honest: available at predict time)
    kn=df[df.TVT_input.notna()&(df.incl.values>=85)&df.GR.notna()]
    def offset(ref_t,ref_g):
        if len(kn)<10: return 0.0
        r=kn.GR.values-lk(ref_t,ref_g,kn.TVT.values)
        r=r[np.isfinite(r)]
        return np.median(r) if len(r) else 0.0
    oA=offset(Ta,Ga); oB=offset(Tb,Gb)
    ev=df[df.TVT_input.isna()&(df.incl.values>=85)&df.GR.notna()]
    if len(ev)<10: continue
    t=ev.TVT.values;grh=ev.GR.values
    GA=lk(Ta,Ga,t);GB=lk(Tb,Gb,t)
    both=np.isfinite(GA)&np.isfinite(GB)
    if both.sum()<5: continue
    bx,by=build.X.values,build.Y.values
    d=np.sqrt((ev.X.values[:,None]-bx[None,:])**2+(ev.Y.values[:,None]-by[None,:])**2).min(axis=1)
    for i in np.where(both)[0]:
        rows.append((d[i],
            abs(grh[i]-GA[i]),            abs(grh[i]-GB[i]),            # raw
            abs(grh[i]-(GA[i]+oA)),       abs(grh[i]-(GB[i]+oB))))      # level-calibrated
A=np.array(rows)
dist=A[:,0]; rbR,rtR,rbC,rtC=A[:,1],A[:,2],A[:,3],A[:,4]
edges=[0,200,500,1000,2000,3000,5000,1e9]; labs=['0-200','200-500','500-1k','1-2k','2-3k','3-5k','5k+']
print('n points',len(A))
print('\n              RAW (no calib)        |   LEVEL-CALIBRATED (offset from known lateral)')
print(' dist(ft)  |   n    build  tw   adv   |   build   tw    adv')
centers=[]; advR=[]; advC=[]; ns=[]
for lo,hi,lab in zip(edges[:-1],edges[1:],labs):
    m=(dist>=lo)&(dist<hi)
    if m.sum()<50: print(f' {lab:>8} | {m.sum():5d}  (too few)'); continue
    bR,tR=rbR[m].mean(),rtR[m].mean(); bC,tC=rbC[m].mean(),rtC[m].mean()
    print(f' {lab:>8} | {m.sum():6d}  {bR:5.2f} {tR:5.2f} {tR-bR:+5.2f}  |  {bC:5.2f}  {tC:5.2f}  {tC-bC:+5.2f}')
    centers.append(0.5*(lo+min(hi,7000))); advR.append(tR-bR); advC.append(tC-bC); ns.append(m.sum())
print('\nOverall pooled MAE: raw  build %.2f tw %.2f | calib build %.2f tw %.2f'%(rbR.mean(),rtR.mean(),rbC.mean(),rtC.mean()))
print('share of eval points within 2km of heel (own-build advantage zone): %.1f%%'%(100*(dist<2000).mean()))

# ---- plot ----
fig,ax=plt.subplots(1,2,figsize=(13,5))
ax[0].axhline(0,color='gray',lw=.8)
ax[0].plot(centers,advR,'o-',label='RAW（較正なし）',color='C3')
ax[0].plot(centers,advC,'s--',label='レベル較正後（既知ラテラルでoffset補正）',color='C0')
ax[0].set_xlabel('ヒール(ビルド区間)からの横方向距離 [ft]'); ax[0].set_ylabel('自坑井ビルドの優位 = 型井MAE − 自ビルドMAE [API]')
ax[0].set_title('自坑井ビルド区間の優位は距離で減衰しクロスオーバー')
ax[0].legend(); ax[0].grid(alpha=.3)
# histogram of eval distance
ax[1].hist(dist,bins=np.linspace(0,8000,40),color='C7')
ax[1].axvline(2400,color='C3',ls='--',label='クロスオーバー≈2.4k ft')
ax[1].set_xlabel('ヒールからの横方向距離 [ft]'); ax[1].set_ylabel('評価ゾーン点数')
ax[1].set_title('評価点の大半は2km以遠（近傍優位は希釈される）'); ax[1].legend()
plt.tight_layout(); plt.savefig('EXP/exp130/distance_decay.png',dpi=130)
print('\nsaved EXP/exp130/distance_decay.png')
