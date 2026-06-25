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
edges=np.array([0,25,50,100,200,400,800,1600,3200,6400,1e9])
def run(DTVT):
    sse=np.zeros(len(edges)-1); cnt=np.zeros(len(edges)-1)
    for hp in PATHS:
        df=pd.read_csv(hp); df['incl']=incl_deg(df)
        lat=df[(df.incl.values>=85)&df.GR.notna()&df.TVT.notna()]
        if len(lat)<50: continue
        L=lat.sample(min(500,len(lat)),random_state=0)
        x,y,g,t=L.X.values,L.Y.values,L.GR.values,L.TVT.values
        iu,ju=np.triu_indices(len(L),1)
        m=np.abs(t[iu]-t[ju])<DTVT
        if not m.any(): continue
        dxy=np.hypot(x[iu][m]-x[ju][m], y[iu][m]-y[ju][m]); dgr=g[iu][m]-g[ju][m]
        bi=np.digitize(dxy,edges)-1
        for b in range(len(sse)):
            s=bi==b
            if s.any(): sse[b]+=np.sum(dgr[s]**2); cnt[b]+=s.sum()
    return np.sqrt(sse/np.maximum(cnt,1)), cnt
rms1,cnt1=run(1.0); rms03,_=run(0.3)
print('nugget(<25ft) ΔTVT<1.0: %.2f | ΔTVT<0.3: %.2f API'%(rms1[0],rms03[0]))
print('plateau(>3km) ΔTVT<1.0: %.2f API'%rms1[-2])
# variance decomposition at plateau
nug=rms03[0]; plat=rms1[-2]
struct=np.sqrt(max(plat**2-nug**2,0))
print('far-variance budget: nugget %.0f%% + lateral-structured %.0f%% (struct=%.1f API)'%(100*nug**2/plat**2,100*struct**2/plat**2,struct))

# median own-build -> eval separation (from distance_decay logic, recompute quick)
from numpy import percentile
seps=[]
for hp in PATHS:
    df=pd.read_csv(hp); df['incl']=incl_deg(df)
    hor=df.incl.values>=85; il=np.argmax(hor) if hor.any() else len(df)
    b=df.iloc[:il]; ev=df[df.TVT_input.isna()&(df.incl.values>=85)]
    if len(b)<5 or len(ev)<10: continue
    bx,by=b.X.values,b.Y.values
    d=np.sqrt((ev.X.values[:,None]-bx[None,:])**2+(ev.Y.values[:,None]-by[None,:])**2).min(axis=1)
    seps.append(d)
seps=np.concatenate(seps)
med=np.median(seps); q1,q3=np.percentile(seps,[25,75])
print('own-build -> eval lateral separation: median %.0f ft (IQR %.0f-%.0f)'%(med,q1,q3))

centers=np.array([12,37,75,150,300,600,1200,2400,4800,8000])
fig,ax=plt.subplots(figsize=(9,5.8))
ax.semilogx(centers[:-1],rms1[:-1],'o-',color='C2',lw=2,label='固定TVTの横方向GR差 (RMS ΔGR)')
ax.axhline(nug,color='C3',ls='--',label='ナゲット(≈同地点) %.1f API = 近づけても消えない床'%nug)
ax.axhline(10.62,color='C0',ls=':',lw=1.5,label='実測マッチstd 自ビルド10.6 / 型井10.7')
ax.axvspan(q1,q3,color='C1',alpha=.13)
ax.axvline(med,color='C1',lw=2,label='自ビルド→評価点の隔たり 中央値%.0fft\n(ヒール固定ゆえ大半がプラトー域)'%med)
ax.set_xlabel('横方向の隔たり [ft] (対数)')
ax.set_ylabel('同一TVTでの RMS ΔGR [API]\n= その距離の参照で得られるマッチ残差std')
ax.set_title('なぜ「自井の方が近い」のにマッチは同程度か\n①近さは効くが(9.7→15) ②自ビルドはヒール固定で評価点中央値は既にプラトー ③大きなナゲット床')
ax.set_ylim(0,16.5); ax.legend(fontsize=8.5,loc='lower right'); ax.grid(alpha=.3,which='both')
plt.tight_layout(); plt.savefig('EXP/exp130/variogram_explain.png',dpi=130)
print('saved EXP/exp130/variogram_explain.png')
