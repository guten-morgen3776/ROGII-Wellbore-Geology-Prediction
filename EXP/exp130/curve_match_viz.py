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

# ---- gather per-well stats (within overlap), keep arrays for plotting ----
store={}
for hp in PATHS:
    wid=os.path.basename(hp).split('__')[0]
    df=pd.read_csv(hp);df['incl']=incl_deg(df)
    hor=df.incl.values>=85; il=np.argmax(hor) if hor.any() else len(df)
    build=df.iloc[:il]
    Ta,Ga=make_ref(build.TVT.values,build.GR.values)
    tw=pd.read_csv(hp.replace('__horizontal_well','__typewell'));Tb,Gb=make_ref(tw.TVT.values,tw.GR.values)
    if len(Ta)<5 or len(Tb)<5: continue
    ev=df[df.TVT_input.isna()&(df.incl.values>=85)&df.GR.notna()]
    if len(ev)<10: continue
    t=ev.TVT.values; grh=ev.GR.values
    GA=lk(Ta,Ga,t);GB=lk(Tb,Gb,t)
    both=np.isfinite(GA)&np.isfinite(GB)
    if both.sum()<80: continue
    h=grh[both]; tt=t[both]; a=GA[both]; b=GB[both]
    span=np.percentile(tt,95)-np.percentile(tt,5)
    sA=np.std(h-a); sB=np.std(h-b)
    store[wid]=dict(stdA=sA,stdB=sB,adv=sB-sA,n=int(both.sum()),span=span,
                    Ta=Ta,Ga=Ga,Tb=Tb,Gb=Gb,tt=tt,h=h,
                    lo=max(Ta.min(),Tb.min(),tt.min()),hi=min(Ta.max(),Tb.max(),tt.max()))
S=pd.DataFrame([dict(wid=k,**{x:v[x] for x in ['stdA','stdB','adv','n','span']}) for k,v in store.items()])
# select wells with visible curve (wide eval span) & dense
cand=S[(S.span>=35)&(S.n>=150)].copy()
cand=cand.sort_values('adv')
# spectrum: 2 strong typewell-win (adv<<0), 2 tie (adv~0), 2 strong build-win (adv>>0)
tw_win=cand.head(2).wid.tolist()
tie=cand.iloc[(cand.adv.abs().argsort().values)[:2]].wid.tolist()
bd_win=cand.tail(2).wid.tolist()
sel=bd_win+tie+tw_win
titles=['自ビルドが明確に良い','自ビルドが明確に良い','引き分け','引き分け','型井が明確に良い','型井が明確に良い']

fig,axes=plt.subplots(2,3,figsize=(16,9))
for ax,wid,tag in zip(axes.ravel(),sel,titles):
    d=store[wid]; lo,hi=d['lo'],d['hi']
    # restrict reference curves to overlap range
    ma=(d['Ta']>=lo)&(d['Ta']<=hi); mb=(d['Tb']>=lo)&(d['Tb']<=hi)
    # binned-mean eval GR vs TVT = the "truth curve" to be matched
    tt,h=d['tt'],d['h']
    bins=np.linspace(lo,hi,16); ic=np.digitize(tt,bins)
    bx=[];by=[]
    for k in range(1,len(bins)):
        m=ic==k
        if m.sum()>=3: bx.append(tt[m].mean()); by.append(h[m].mean())
    ax.scatter(tt,h,s=5,c='0.75',alpha=.35,label='評価ゾーンGR(真TVT)',zorder=1)
    ax.plot(bx,by,'k-o',ms=4,lw=2,label='評価GR ビン平均(=合わせたい曲線)',zorder=4)
    ax.plot(d['Ta'][ma],d['Ga'][ma],'-',color='C0',lw=2,label='自坑井ビルド GR(TVT)',zorder=3)
    ax.plot(d['Tb'][mb],d['Gb'][mb],'-',color='C1',lw=2,label='型井 GR(TVT)',zorder=2)
    ax.set_xlim(lo,hi)
    ax.set_title(f'{wid}  [{tag}]\n残差std: 自ビルド {d["stdA"]:.1f} / 型井 {d["stdB"]:.1f} API (n={d["n"]})',fontsize=10)
    ax.set_xlabel('TVT [ft]'); ax.set_ylabel('GR [API]'); ax.grid(alpha=.3)
axes.ravel()[0].legend(fontsize=8,loc='best')
fig.suptitle('重なるTVT範囲のみ: 評価ゾーンGR-TVT曲線に「自坑井ビルド」と「型井」どちらが乗るか\n(左=自ビルド勝ち / 中=引き分け / 右=型井勝ち の代表井)',fontsize=12)
plt.tight_layout(rect=[0,0,1,0.96]); plt.savefig('EXP/exp130/curve_match_examples.png',dpi=130)
print('saved EXP/exp130/curve_match_examples.png')
print('selected wells:', sel)
print('\nwithin-overlap head-to-head (all qualifying wells, n=%d):'%len(S))
print('  自ビルドが残差std小: %d (%.0f%%) / 型井が小: %d (%.0f%%)'%((S.adv>0).sum(),100*(S.adv>0).mean(),(S.adv<0).sum(),100*(S.adv<0).mean()))
print('  平均 std: 自ビルド %.2f / 型井 %.2f'%(S.stdA.mean(),S.stdB.mean()))

# ---- aggregate summary: build vs typewell std within overlap, all wells ----
fig,ax=plt.subplots(1,2,figsize=(13,5.3))
mx=max(S.stdA.max(),S.stdB.max())
ax[0].scatter(S.stdB,S.stdA,s=10,alpha=.4,color='C2')
ax[0].plot([0,mx],[0,mx],'k--',lw=1)
ax[0].set_xlabel('型井 残差std [API]'); ax[0].set_ylabel('自坑井ビルド 残差std [API]')
ax[0].set_title('重なるTVT範囲のみ・全%d井\n対角線＝互角(点はほぼ対角線上=引き分け)'%len(S))
ax[0].text(.05,.92,'下三角=自ビルド勝ち %d井(%.0f%%)'%((S.adv>0).sum(),100*(S.adv>0).mean()),transform=ax[0].transAxes,color='C0')
ax[0].text(.05,.85,'上三角=型井勝ち %d井(%.0f%%)'%((S.adv<0).sum(),100*(S.adv<0).mean()),transform=ax[0].transAxes,color='C1')
ax[0].grid(alpha=.3); ax[0].set_xlim(0,mx); ax[0].set_ylim(0,mx)
ax[1].hist(S.adv,bins=np.linspace(-10,10,41),color='C7')
ax[1].axvline(0,color='k',ls='--'); ax[1].axvline(S.adv.mean(),color='C3',label='平均 %+.2f API'%S.adv.mean())
ax[1].set_xlabel('自ビルドの優位 = 型井std − 自ビルドstd [API]'); ax[1].set_ylabel('井数')
ax[1].set_title('重なる範囲でも優位はゼロ中心に対称\n=参照としては実質互角'); ax[1].legend()
plt.tight_layout(); plt.savefig('EXP/exp130/curve_match_summary.png',dpi=130)
print('saved EXP/exp130/curve_match_summary.png')
