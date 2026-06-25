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

Pw=pd.read_csv('EXP/exp131/calib_per_well.csv')
# recompute pooled distance arrays + grab an example well
P_r0=[];P_r1=[];P_mdps=[]; example=None
for hp in PATHS:
    wid=os.path.basename(hp).split('__')[0]
    df=pd.read_csv(hp); df['incl']=incl_deg(df)
    tw=pd.read_csv(hp.replace('__horizontal_well','__typewell')); Tb,Gb=make_ref(tw.TVT.values,tw.GR.values)
    if len(Tb)<5: continue
    kn=df[(df.incl.values>=85)&df.TVT_input.notna()&df.GR.notna()]
    if len(kn)<20: continue
    rk=kn.GR.values-lk(Tb,Gb,kn.TVT.values); rk=rk[np.isfinite(rk)]
    if len(rk)<20: continue
    dk=np.median(rk)
    ev=df[(df.incl.values>=85)&df.TVT_input.isna()&df.GR.notna()]
    if len(ev)<10: continue
    r0=ev.GR.values-lk(Tb,Gb,ev.TVT.values); m=np.isfinite(r0); r0=r0[m]
    if len(r0)<10: continue
    P_r0.append(r0);P_r1.append(r0-dk);P_mdps.append(ev.MD.values[m]-kn.MD.max())
    if wid=='00bbac68':  # an example well with data
        example=dict(wid=wid,Tb=Tb,Gb=Gb,evt=ev.TVT.values[m],evg=ev.GR.values[m],dk=dk,
                     knt=kn.TVT.values,kng=kn.GR.values)
r0=np.concatenate(P_r0);r1=np.concatenate(P_r1);mdps=np.concatenate(P_mdps)
a=0.02  # optimal shrink from calib_effect.py

fig,ax=plt.subplots(2,2,figsize=(14,11))
# (a) stability scatter
c=np.corrcoef(Pw.dk,Pw.de)[0,1]
ax[0,0].scatter(Pw.dk,Pw.de,s=12,alpha=.4,color='C3')
lim=12; ax[0,0].plot([-lim,lim],[-lim,lim],'k--',lw=1,label='もし安定ならこの対角線上')
ax[0,0].axhline(0,color='gray',lw=.6); ax[0,0].axvline(0,color='gray',lw=.6)
ax[0,0].set_xlim(-lim,lim); ax[0,0].set_ylim(-lim,lim)
ax[0,0].set_xlabel('Δ_known: pre-PS既知ラテラルで測ったオフセット [API]')
ax[0,0].set_ylabel('Δ_eval: 評価ゾーンの真のオフセット [API]')
ax[0,0].set_title('★安定性: pre-PSオフセットは評価オフセットを予測しない\ncorr=%.2f (ほぼ無相関) → 引いても当たらず逆にバイアス注入'%c)
ax[0,0].legend(fontsize=9); ax[0,0].grid(alpha=.3)
# (b) per-well rmse raw vs corrected
mx=np.percentile(Pw.rmse_raw,99)
ax[0,1].scatter(Pw.rmse_raw,Pw.rmse_corr,s=12,alpha=.4,color='C0')
ax[0,1].plot([0,mx],[0,mx],'k--',lw=1)
ax[0,1].set_xlabel('raw 型井 マッチRMSE [API]'); ax[0,1].set_ylabel('①補正後 マッチRMSE [API]')
ax[0,1].set_title('per-well: ほとんどが対角線の上(=悪化)\n改善 %d/%d井 (%.0f%%)'%((Pw.rmse_corr<Pw.rmse_raw).sum(),len(Pw),100*(Pw.rmse_corr<Pw.rmse_raw).mean()))
ax[0,1].set_xlim(0,mx); ax[0,1].set_ylim(0,mx); ax[0,1].grid(alpha=.3)
# (c) pooled RMSE bar overall + vs distance
labs=['全体','0-500','500-1.5k','1.5-3k','3k+']; bins=[(-1,1e18),(0,500),(500,1500),(1500,3000),(3000,1e18)]
raw=[];cor=[];shr=[]
for lo,hi in bins:
    if lo<0: sel=np.ones(len(r0),bool)
    else: sel=(mdps>=lo)&(mdps<hi)
    raw.append(np.sqrt(np.mean(r0[sel]**2))); cor.append(np.sqrt(np.mean(r1[sel]**2)))
    shr.append(np.sqrt(np.mean((r0[sel]-a*np.repeat(0,sel.sum()))**2)))  # a*dk omitted ~ raw
x=np.arange(len(labs)); w=0.38
ax[1,0].bar(x-w/2,raw,w,label='raw 型井',color='C7')
ax[1,0].bar(x+w/2,cor,w,label='①補正',color='C3')
for i,(rr,cc) in enumerate(zip(raw,cor)): ax[1,0].text(i, max(rr,cc)+0.05, '%+.2f'%(cc-rr), ha='center',fontsize=9,color='C3')
ax[1,0].set_xticks(x); ax[1,0].set_xticklabels(labs); ax[1,0].set_ylim(0,14)
ax[1,0].set_xlabel('評価ゾーンへの進入距離 (PSからの孔長ft)'); ax[1,0].set_ylabel('マッチRMSE [API]')
ax[1,0].set_title('①は全距離帯で悪化 (α*≈0 = 補正しないのが最善)'); ax[1,0].legend()
# (d) example well: typewell raw already fits eval cloud; +Δ pushes off
e=example; lo,hi=np.percentile(e['evt'],[2,98])
ma=(e['Tb']>=lo)&(e['Tb']<=hi)
ax[1,1].scatter(e['evt'],e['evg'],s=6,c='0.7',alpha=.4,label='評価ゾーンGR(真TVT)')
ax[1,1].plot(e['Tb'][ma],e['Gb'][ma],'-',color='C0',lw=2,label='型井 GR(TVT) [raw]')
ax[1,1].plot(e['Tb'][ma],e['Gb'][ma]+e['dk'],'-',color='C3',lw=2,label='型井+Δ_known [①補正]')
ax[1,1].set_xlim(lo,hi); ax[1,1].set_xlabel('TVT [ft]'); ax[1,1].set_ylabel('GR [API]')
ax[1,1].set_title('例井 %s: rawは既に雲に乗る/+Δ_known(%.1f)で外れる\n=評価では直すべきバイアスが無いのに注入してしまう'%(e['wid'],e['dk']))
ax[1,1].legend(fontsize=8)
fig.suptitle('① 自坑井pre-PS GRで型井のレベルオフセットを較正 → 検証結果: 効かない(むしろ悪化)',fontsize=13)
plt.tight_layout(rect=[0,0,1,0.97]); plt.savefig('EXP/exp131/calib_effect.png',dpi=130)
print('saved EXP/exp131/calib_effect.png  (example well %s, Δ_known=%.2f)'%(e['wid'],e['dk']))
