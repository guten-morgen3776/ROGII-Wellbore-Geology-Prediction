"""exp135 analysis: simple-PF per-well RMSE distribution -> where is the DIFFUSE headroom?
Pooled RMSE is SSE-weighted (tail-heavy) but transferable gains must lower the TYPICAL well."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
HERE=os.path.dirname(os.path.abspath(__file__))
df=pd.read_csv(os.path.join(HERE,'pf_dist_per_well.csv'))
df['pf_rmse']=np.sqrt(df.pf_sse/df.n); df['persist_rmse']=np.sqrt(df.persist_sse/df.n)
N=len(df)
pooled_pf=np.sqrt(df.pf_sse.sum()/df.n.sum()); pooled_per=np.sqrt(df.persist_sse.sum()/df.n.sum())

print(f'=== exp135 simple-PF per-well RMSE distribution | {N} wells ===')
print(f'POOLED (metric): persist {pooled_per:.3f} | PF {pooled_pf:.3f}')
print(f'per-well PF RMSE: mean {df.pf_rmse.mean():.3f}  median {df.pf_rmse.median():.3f}')
qs=[1,5,10,25,50,75,90,95,99]
print('per-well PF RMSE percentiles:')
for q in qs: print(f'   p{q:<2d}= {np.percentile(df.pf_rmse,q):6.2f}')
print(f'\npooled {pooled_pf:.2f} >> median per-well {df.pf_rmse.median():.2f}  => pooled is TAIL-inflated')

# tail concentration (Lorenz): share of total SSE from worst-x% wells
o=df.sort_values('pf_sse',ascending=False)
cum=np.cumsum(o.pf_sse.values)/df.pf_sse.sum()
for frac in [0.05,0.10,0.20,0.50]:
    k=int(np.ceil(frac*N)); print(f'worst {int(frac*100)}% wells ({k}) = {cum[k-1]*100:.1f}% of total SSE')

# PF vs persistence per well
beats=(df.pf_rmse<df.persist_rmse)
print(f'\nPF beats persistence: {beats.sum()}/{N} ({100*beats.mean():.0f}%)')
print(f'median per-well (PF - persist) RMSE: {(df.pf_rmse-df.persist_rmse).median():+.3f}')
print(f'on EASY wells (persist_rmse<5, n={int((df.persist_rmse<5).sum())}): PF beats persist {100*(df.pf_rmse<df.persist_rmse)[df.persist_rmse<5].mean():.0f}%, median Δ {(df.pf_rmse-df.persist_rmse)[df.persist_rmse<5].median():+.2f}')

# headroom by difficulty quintile (persist_rmse = difficulty proxy)
df['dq']=pd.qcut(df.persist_rmse,5,labels=['Q1易','Q2','Q3','Q4','Q5難'])
print('\n--- by persistence-difficulty quintile ---')
print('quintile | persist_rmse med | PF_rmse med | PF pooled | n wells | SSE share')
for q in ['Q1易','Q2','Q3','Q4','Q5難']:
    s=df[df.dq==q]; share=s.pf_sse.sum()/df.pf_sse.sum()
    print(f'  {q:5s} | {s.persist_rmse.median():6.2f} | {s.pf_rmse.median():6.2f} | {np.sqrt(s.pf_sse.sum()/s.n.sum()):6.2f} | {len(s):4d} | {share*100:5.1f}%')

# ---- figure ----
fig,ax=plt.subplots(2,3,figsize=(18,10))
# (a) histogram
ax[0,0].hist(np.clip(df.pf_rmse,0,30),bins=60,color='C0',alpha=.85)
ax[0,0].axvline(df.pf_rmse.median(),color='C3',label=f'median {df.pf_rmse.median():.2f}')
ax[0,0].axvline(df.pf_rmse.mean(),color='C2',ls='--',label=f'mean {df.pf_rmse.mean():.2f}')
ax[0,0].axvline(pooled_pf,color='k',ls=':',label=f'pooled(metric) {pooled_pf:.2f}')
ax[0,0].set_xlabel('井別 PF RMSE [ft]'); ax[0,0].set_ylabel('井数')
ax[0,0].set_title('(a) 単純PF 井別RMSE分布 (右に長い裾)'); ax[0,0].legend()
# (b) Lorenz cumulative SSE
ax[0,1].plot(np.arange(1,N+1)/N*100, cum*100, color='C2')
ax[0,1].plot([0,100],[0,100],'k--',lw=.8,label='均等(裾なし)')
for frac in [0.1,0.2]:
    k=int(np.ceil(frac*N)); ax[0,1].axvline(frac*100,color='C3',ls=':'); ax[0,1].text(frac*100+1,40,f'{int(frac*100)}%→{cum[k-1]*100:.0f}%SSE',fontsize=8,color='C3')
ax[0,1].set_xlabel('井(RMSE降順) [%]'); ax[0,1].set_ylabel('累積SSE share [%]')
ax[0,1].set_title('(b) テール集中度: pooledを少数井が支配'); ax[0,1].legend()
# (c) PF vs persist scatter
mx=np.percentile(df.persist_rmse,98)
sc=ax[0,2].scatter(df.persist_rmse,df.pf_rmse,s=10,alpha=.4,c=np.log10(df.n),cmap='viridis')
ax[0,2].plot([0,mx],[0,mx],'k--',lw=1); ax[0,2].set_xlim(0,mx); ax[0,2].set_ylim(0,mx)
ax[0,2].set_xlabel('persistence 井別RMSE (難易度)'); ax[0,2].set_ylabel('PF 井別RMSE')
ax[0,2].set_title('(c) PF vs persistence (対角線下=PF改善)'); plt.colorbar(sc,ax=ax[0,2],label='log10(n_eval)')
# (d) difficulty quintile bars
qn=['Q1易','Q2','Q3','Q4','Q5難']
pm=[df[df.dq==q].persist_rmse.median() for q in qn]; fm=[df[df.dq==q].pf_rmse.median() for q in qn]
x=np.arange(5); w=.38
ax[1,0].bar(x-w/2,pm,w,label='persist median',color='C7'); ax[1,0].bar(x+w/2,fm,w,label='PF median',color='C0')
for i in range(5): ax[1,0].text(i+w/2,fm[i]+0.1,f'{fm[i]:.1f}',ha='center',fontsize=8)
ax[1,0].set_xticks(x); ax[1,0].set_xticklabels(qn); ax[1,0].set_ylabel('井別 RMSE median [ft]')
ax[1,0].set_title('(d) 難易度五分位別: PFの効きとヘッドルーム'); ax[1,0].legend()
# (e) PF RMSE vs gr_nan_frac
ax[1,1].scatter(df.gr_nan_frac,df.pf_rmse,s=10,alpha=.4,color='C4')
ax[1,1].set_xlabel('評価ゾーン GR欠損率'); ax[1,1].set_ylabel('PF 井別RMSE'); ax[1,1].set_ylim(0,mx)
ax[1,1].set_title('(e) GR欠損 vs PF精度')
# (f) cumulative: how pooled would move if bulk improved
o2=df.sort_values('pf_rmse')
ax[1,2].plot(np.arange(1,N+1)/N*100, o2.pf_rmse.values, color='C0')
ax[1,2].axhline(df.pf_rmse.median(),color='C3',ls=':',label=f'median {df.pf_rmse.median():.1f}')
ax[1,2].fill_between(np.arange(1,N+1)/N*100, o2.pf_rmse.values, df.pf_rmse.median(),
    where=(o2.pf_rmse.values<df.pf_rmse.median()), alpha=.15, color='C0')
ax[1,2].set_xlabel('井(RMSE昇順) [%]'); ax[1,2].set_ylabel('PF 井別RMSE [ft]'); ax[1,2].set_ylim(0,mx)
ax[1,2].set_title('(f) 井別RMSE 昇順 (50%の井は<median)'); ax[1,2].legend()
fig.suptitle(f'exp135: 単純PF 井別RMSE分布 (honest {N}井, 128seed) — diffuse伸びしろの所在',fontsize=14)
plt.tight_layout(rect=[0,0,1,0.97]); plt.savefig(os.path.join(HERE,'pf_dist.png'),dpi=130)
print('\nsaved pf_dist.png')
