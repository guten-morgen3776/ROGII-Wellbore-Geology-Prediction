"""exp134 plots: premise / distance-decay / variogram (fig1) and prediction verdict (fig2)."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
HERE=os.path.dirname(os.path.abspath(__file__))
z=np.load(os.path.join(HERE,'decay.npz'))
P=pd.read_csv(os.path.join(HERE,'premise.csv'))
R=pd.read_csv(os.path.join(HERE,'predict_results.csv')).set_index('strategy')
D=z['D']; R_lat=z['R_lat']; R_build=z['R_build']; R_tw=z['R_tw']; COV_lat=z['COV_lat']; COV_build=z['COV_build']
def rmse(x): x=x[np.isfinite(x)]; return np.sqrt(np.mean(x**2)) if len(x) else np.nan

# ---------------- Figure 1 ----------------
fig,ax=plt.subplots(2,2,figsize=(14,10))
# A premise: lateral span vs eval span
a=ax[0,0]
a.hist(P.lat_span.clip(0,60),bins=40,alpha=.6,label=f'pre-PS ラテラル TVT幅 (中央{P.lat_span.median():.1f}ft)',color='C0')
a.hist(P.ev_span.clip(0,60),bins=40,alpha=.6,label=f'評価ゾーン TVT幅 (中央{P.ev_span.median():.1f}ft)',color='C3')
a.set_xlabel('TVT 幅 [ft]'); a.set_ylabel('井数'); a.legend(fontsize=9)
a.set_title('A. 前提: pre-PSラテラルは狭い(≈11ft) / 評価ゾーンは広い(≈26ft)')
# B coverage vs PS distance
b=ax[0,1]
edges=np.array([0,100,250,500,1000,2000,3000,5000,8000]); cent=(edges[:-1]+edges[1:])/2
cov=[COV_lat[(D>=edges[i])&(D<edges[i+1])].mean()*100 for i in range(len(edges)-1)]
covb=[COV_build[(D>=edges[i])&(D<edges[i+1])].mean()*100 for i in range(len(edges)-1)]
b.plot(cent,cov,'o-',label='pre-PS ラテラル',color='C0')
b.plot(cent,covb,'s--',label='ビルド(exp130)',color='C2')
b.set_xlabel('PSからの距離 [ft]'); b.set_ylabel('評価点が参照TVT帯に入る割合 [%]')
b.set_title('B. 被覆率は近PSで高く(53%)距離で減衰'); b.legend(fontsize=9); b.grid(alpha=.3)
# C distance decay of GR residual
c=ax[1,0]
rl=[rmse(R_lat[(D>=edges[i])&(D<edges[i+1])&(COV_lat>0)]) for i in range(len(edges)-1)]
rb=[rmse(R_build[(D>=edges[i])&(D<edges[i+1])&(COV_build>0)]) for i in range(len(edges)-1)]
rt=[rmse(R_tw[(D>=edges[i])&(D<edges[i+1])]) for i in range(len(edges)-1)]
c.plot(cent,rl,'o-',label='pre-PS ラテラル(同ツール)',color='C0')
c.plot(cent,rb,'s--',label='ビルド',color='C2')
c.plot(cent,rt,'^--',label='型井',color='C1')
c.axhline(9.54,ls=':',color='gray',label='ナゲット床 9.5 API (<50ft)')
c.set_xlabel('PSからの距離 [ft]'); c.set_ylabel('GR残差 RMSE @真TVT [API]')
c.set_title('C. ★距離減衰: 近PSでラテラルが型井に勝つ(−1〜2API)→1.5-2kで失効'); c.legend(fontsize=8); c.grid(alpha=.3)
# D variogram
d=ax[1,1]
ve=z['vg_edges']; vs=z['vg_sum']; vc=z['vg_cnt']
m=vc>100; vcent=[ (ve[i]+ve[i+1])/2 if ve[i+1]<1e9 else ve[i]*1.5 for i in range(len(ve)-1)]
vcent=np.array(vcent)[m]; vval=np.sqrt(2*vs[m]/vc[m])
d.semilogx(vcent,vval,'o-',color='C4')
d.axhline(9.54,ls=':',color='gray'); d.text(80,9.6,'ナゲット ≈9.5 API',color='gray',fontsize=9)
d.set_xlabel('MD ラグ [ft] (同一TVT, |dTVT|<0.5)'); d.set_ylabel('√(2γ) = 期待|GR差| [API]')
d.set_title('D. 同一坑井ラテラル GRバリオグラム: 相関長~100-200ft, 床9.5API'); d.grid(alpha=.3,which='both')
fig.suptitle('exp134: pre-PSラテラルGR窓を最局所レベル登録参照に — 前提と距離減衰',fontsize=14)
fig.tight_layout(rect=[0,0,1,0.97]); fig.savefig(os.path.join(HERE,'fig1_premise_decay.png'),dpi=110)
print('saved fig1_premise_decay.png')

# ---------------- Figure 2: prediction verdict ----------------
fig2,ax2=plt.subplots(1,2,figsize=(15,6))
pe=R.loc['persist','rmse']
keys=['lat_sp1','lat_sp2','lat_sp4','lat_sp8','lat_sp16','lat_sm150','lat_sm400','lat_ramp_sp8',
      'tw_sp1','tw_sp4','tw_sp8','tw_sm150']
labs=['lat σ1','lat σ2','lat σ4','lat σ8','lat σ16','lat 平滑150','lat 平滑400','lat ramp σ8',
      'tw σ1','tw σ4','tw σ8','tw 平滑150']
dl=[R.loc[k,'rmse']-pe for k in keys]
cols=['C0' if k.startswith('lat') else 'C1' for k in keys]
a=ax2[0]; a.bar(range(len(keys)),dl,color=cols)
a.axhline(0,color='k',lw=.8); a.set_xticks(range(len(keys))); a.set_xticklabels(labs,rotation=45,ha='right',fontsize=8)
a.set_ylabel('pooled RMSE Δ vs persistence [ft]')
a.set_title(f'A. レベル登録の予測効果 (persistence={pe:.3f}ft)\n全ラテラル参照が悪化(>0) / tw平滑のみ−0.03(ノイズ規模)')
a.text(0.5,0.95,'青=pre-PSラテラル参照  橙=型井参照',transform=a.transAxes,ha='center',va='top',fontsize=9)
# early zone
b=ax2[1]
ek=['persist_early','tw_sp8_early','lat_sp8_early']; el=['persistence','型井 σ8','pre-PSラテラル σ8']
ev=[R.loc[k,'rmse'] for k in ek]
b.bar(range(3),ev,color=['gray','C1','C0'])
for i,v in enumerate(ev): b.text(i,v+0.05,f'{v:.2f}',ha='center',fontsize=11)
b.set_xticks(range(3)); b.set_xticklabels(el); b.set_ylabel('早期ゾーン RMSE [ft] (PS<500ft)')
b.set_title('B. 早期ゾーン: persistenceが既に5.80ftで優秀\nGR登録は最良参照でも+1.4ft悪化(ヘッドルーム無)')
fig2.suptitle('exp134: 参照品質は改善するが TVT予測へ転移せず(NO-GO)',fontsize=14)
fig2.tight_layout(rect=[0,0,1,0.95]); fig2.savefig(os.path.join(HERE,'fig2_prediction_verdict.png'),dpi=110)
print('saved fig2_prediction_verdict.png')
