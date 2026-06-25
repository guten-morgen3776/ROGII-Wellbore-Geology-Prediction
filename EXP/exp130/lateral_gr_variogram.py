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

rng=np.random.RandomState(0)
edges=np.array([0,25,50,100,200,400,800,1600,3200,6400,1e9])
sse=np.zeros(len(edges)-1); cnt=np.zeros(len(edges)-1)
DTVT=1.0  # "same geological level": pairs within 1 ft of TVT
for hp in PATHS:
    df=pd.read_csv(hp); df['incl']=incl_deg(df)
    lat=df[(df.incl.values>=85)&df.GR.notna()&df.TVT.notna()]
    if len(lat)<50: continue
    L=lat.sample(min(500,len(lat)),random_state=0)
    x=L.X.values; y=L.Y.values; g=L.GR.values; t=L.TVT.values
    n=len(L)
    # upper-triangle pairwise
    iu,ju=np.triu_indices(n,1)
    dt=np.abs(t[iu]-t[ju])
    m=dt<DTVT
    if not m.any(): continue
    dxy=np.hypot(x[iu][m]-x[ju][m], y[iu][m]-y[ju][m])
    dgr=g[iu][m]-g[ju][m]
    bi=np.digitize(dxy,edges)-1
    for b in range(len(sse)):
        sel=bi==b
        if sel.any():
            sse[b]+=np.sum(dgr[sel]**2); cnt[b]+=sel.sum()
rms=np.sqrt(sse/np.maximum(cnt,1))   # RMS ΔGR = expected matching-residual std for ref at that lateral separation
centers=[12,37,75,150,300,600,1200,2400,4800,8000]
labs=['<25','25-50','50-100','.1-.2k','.2-.4k','.4-.8k','.8-1.6k','1.6-3.2k','3.2-6.4k','6.4k+']
print('lateral GR variogram at fixed TVT (|ΔTVT|<%.1fft) -- same geological level, different lateral spot'%DTVT)
print(' sep[ft]    | n pairs  | RMS ΔGR [API] (= matching residual std at that separation)')
for l,c,r,nn in zip(labs,centers,rms,cnt):
    print('  %-9s | %8d | %6.2f'%(l,nn,r))
nugget=rms[0]
print('\nNUGGET (sep<25ft, ≈same spot) RMS ΔGR = %.2f API'%nugget)
print('plateau (>3km) RMS ΔGR = %.2f API'%rms[-2])
print('=> distance-reducible part = plateau - nugget contribution; nugget dominates if ~flat')
print('compare: measured match std own-build 10.62 / typewell 10.67 (within overlap)')

fig,ax=plt.subplots(figsize=(8.5,5.5))
xs=np.array(centers[:-1]); ys=rms[:-1]
ax.semilogx(xs,ys,'o-',color='C2',lw=2)
ax.axhline(nugget,color='C3',ls='--',label='ナゲット(≈同地点) %.1f API'%nugget)
ax.axhline(10.62,color='C0',ls=':',label='実測マッチstd 自ビルド 10.6')
ax.axhline(10.67,color='C1',ls=':',label='実測マッチstd 型井 10.7')
ax.set_xlabel('横方向の隔たり [ft] (対数)'); ax.set_ylabel('同一TVTでの RMS ΔGR [API]\n= その距離の参照で得られるマッチ残差std')
ax.set_title('固定TVT(同一地質レベル)での横方向GRバリオグラム\nナゲットが大きくほぼ平坦＝近づけてもGRはすぐ脱相関し改善余地が小さい')
ax.set_ylim(0,max(ys)*1.15); ax.legend(); ax.grid(alpha=.3,which='both')
plt.tight_layout(); plt.savefig('EXP/exp130/lateral_gr_variogram.png',dpi=130)
print('\nsaved EXP/exp130/lateral_gr_variogram.png')
