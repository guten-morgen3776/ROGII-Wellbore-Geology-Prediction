"""exp132 analysis: pooled comparison + thin-tail vs diffuse diagnosis + viz.
The exp124 lesson: a PF CV gain concentrated in a few divergent-well rescues does NOT
transfer to LB. So we test whether each combined strategy's gain is diffuse or thin-tail."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
HERE=os.path.dirname(os.path.abspath(__file__))
res=pd.read_csv(os.path.join(HERE,'pf132_results.csv')).set_index('strategy')
pw=pd.read_csv(os.path.join(HERE,'pf132_per_well.csv'))
pw['rmse']=np.sqrt(pw.sse/pw.n)
order=['persist','tw','build','w025','w050','w075','ramp','switch1000','switch1500','optbin']
order=[o for o in order if o in res.index]
tw_r=np.sqrt(res.loc['tw','sse']/res.loc['tw','n'])
print('=== POOLED RMSE (honest 773) ===  [optbin=CONTAMINATED: weights fit on eval truth]')
for k in order:
    rm=np.sqrt(res.loc[k,'sse']/res.loc[k,'n']); dl='' if k in('persist','tw') else f'{rm-tw_r:+.4f}'
    flag=' <-- optbin tuning-leak (ignore for verdict)' if k=='optbin' else ''
    print(f'  {k:11s} {rm:8.4f}   {dl}{flag}')

# per-well pivot of rmse
piv=pw.pivot(index='wid',columns='strategy',values='rmse')
nrow=pw.pivot(index='wid',columns='strategy',values='n').iloc[:,0]  # n per well (same across strat)
nmap=pw[pw.strategy=='tw'].set_index('wid')['n']
sse=pw.pivot(index='wid',columns='strategy',values='sse')

honest=[s for s in ['build','w025','w050','w075','ramp','switch1000','switch1500'] if s in piv.columns]
print('\n=== thin-tail vs diffuse diagnosis (per-well, vs tw) ===')
print('strategy | wells_improve | pooledΔ | Δ from top10 wells | Δ excl divergent(tw_rmse>30) | median per-well Δrmse')
for s in honest:
    d_sse=(sse[s]-sse['tw'])              # negative = improvement (per well)
    pooled_tw=np.sqrt(sse['tw'].sum()/nmap.sum())
    pooled_s =np.sqrt(sse[s].sum()/nmap.sum())
    dpooled=pooled_s-pooled_tw
    # contribution: how much of total SSE reduction comes from top-10 most-improved wells
    red=-d_sse.sort_values()   # positive = SSE reduced
    top10=red.head(10).sum(); total=d_sse.sum()  # total<0 if improvement
    frac_top10 = (-top10)/total if total!=0 else np.nan  # fraction of net SSE change from top10 (note sign)
    # exclude divergent wells
    div=piv['tw']>30
    pooled_tw_nd=np.sqrt(sse.loc[~div,'tw'].sum()/nmap[~div].sum())
    pooled_s_nd =np.sqrt(sse.loc[~div,s].sum()/nmap[~div].sum())
    improve=(piv[s]<piv['tw']).sum()
    medd=(piv[s]-piv['tw']).median()
    print(f'  {s:10s} | {improve:4d}/{len(piv):4d} | {dpooled:+.4f} | top10 SSE share {frac_top10*100:5.1f}% | excl-div Δ {pooled_s_nd-pooled_tw_nd:+.4f} | med {medd:+.3f}')

# pick best honest strategy by pooled
best=min(honest, key=lambda s: np.sqrt(sse[s].sum()/nmap.sum()))
print(f'\nbest honest strategy = {best}')

# ---- figure ----
fig,ax=plt.subplots(2,2,figsize=(15,11))
# (a) pooled bars
ks=[k for k in order if k!='persist']
vals=[np.sqrt(res.loc[k,'sse']/res.loc[k,'n']) for k in ks]
cols=['C1' if k=='tw' else ('0.6' if k=='optbin' else 'C0') for k in ks]
ax[0,0].bar(range(len(ks)),vals,color=cols)
ax[0,0].axhline(tw_r,color='C1',ls='--',lw=1)
for i,v in enumerate(vals):
    ax[0,0].text(i,v+0.01,f'{v:.3f}',ha='center',fontsize=9)
    if ks[i] not in('tw',): ax[0,0].text(i,v-0.25,f'{v-tw_r:+.3f}',ha='center',fontsize=8,color='white')
ax[0,0].set_xticks(range(len(ks))); ax[0,0].set_xticklabels(ks,rotation=30,ha='right')
ax[0,0].set_ylabel('pooled RMSE (honest 773)'); ax[0,0].set_ylim(min(vals)-0.4,tw_r+0.3)
ax[0,0].set_title('(a) PF参照戦略別 pooled RMSE (灰=optbin汚染)')
# (b) per-well delta hist for best
dd=(piv[best]-piv['tw'])
ax[0,1].hist(np.clip(dd,-8,8),bins=60,color='C0')
ax[0,1].axvline(0,color='k',lw=1); ax[0,1].axvline(dd.median(),color='C3',label=f'median {dd.median():+.2f}')
ax[0,1].set_xlabel(f'per-well Δrmse ({best} − tw) [ft]  (負=改善)'); ax[0,1].set_ylabel('井数')
ax[0,1].set_title(f'(b) {best}: per-well改善分布'); ax[0,1].legend()
# (c) cumulative SSE reduction sorted by improvement -> thin-tail vs diffuse
red=(sse['tw']-sse[best]).sort_values(ascending=False)  # positive=improved
cum=np.cumsum(red.values);
ax[1,0].plot(np.arange(1,len(cum)+1),cum/cum[-1] if cum[-1]!=0 else cum,color='C2')
ax[1,0].axhline(1.0,color='gray',ls=':'); ax[1,0].axvline(10,color='C3',ls='--',label='top10井')
ax[1,0].set_xlabel('井(改善寄与降順)'); ax[1,0].set_ylabel('累積SSE削減 / 総削減')
ax[1,0].set_title(f'(c) {best}: 利得は分散か少数集中か\n(急峻↑=thin-tail=非転移リスク)'); ax[1,0].legend()
ax[1,0].set_xlim(0,min(150,len(cum)))
# (d) scatter tw vs best per-well rmse
mx=np.percentile(piv['tw'],98)
ax[1,1].scatter(piv['tw'],piv[best],s=8,alpha=.4,color='C0')
ax[1,1].plot([0,mx],[0,mx],'k--',lw=1)
ax[1,1].set_xlim(0,mx); ax[1,1].set_ylim(0,mx)
ax[1,1].set_xlabel('tw PF per-well RMSE'); ax[1,1].set_ylabel(f'{best} per-well RMSE')
ax[1,1].set_title('(d) per-well: 対角線下=改善')
fig.suptitle('exp132: 合体参照PF vs typewell PF — 精度比較と転移性診断',fontsize=13)
plt.tight_layout(rect=[0,0,1,0.97]); plt.savefig(os.path.join(HERE,'pf132_compare.png'),dpi=130)
print('saved pf132_compare.png')
