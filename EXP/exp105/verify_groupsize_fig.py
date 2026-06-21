import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

df = pd.read_pickle('EXP/exp105/exp105_well.pkl')
fig, ax = plt.subplots(2,2, figsize=(12,9))

# (a) rmse_fin vs group_size with binned median
gs = df['group_size']; y=df['rmse_fin']
bins=[0,1,3,7,15,25,40,80]
lab=['1','2-3','4-7','8-15','16-25','26-40','41+']
df['gbin']=pd.cut(gs,bins,labels=lab)
med=df.groupby('gbin',observed=True)['rmse_fin'].median()
ax[0,0].scatter(gs,y,s=8,alpha=.3)
xc=[1,2.5,5.5,11,20,33,55]
ax[0,0].plot(xc,med.values,'r-o',lw=2,label='ビン中央値')
ax[0,0].set_xlabel('group_size'); ax[0,0].set_ylabel('rmse_fin')
ax[0,0].set_title('(a) group_size vs rmse_fin (Spearman=-0.147)'); ax[0,0].legend()
ax[0,0].set_ylim(0,30)

# (b) confounders: singleton vs rest
feats=['frac_extrap','nbdist_mean','nb_maxgap_deg','reach_ratio']
sing=df['group_size']==1
x=np.arange(len(feats))
sv=[df[sing][f].median() for f in feats]
rv=[df[~sing][f].median() for f in feats]
# normalize by rest for plotting ratio
ratio=[s/r for s,r in zip(sv,rv)]
ax[0,1].bar(x,ratio,color='salmon')
ax[0,1].axhline(1,color='k',ls='--')
ax[0,1].set_xticks(x); ax[0,1].set_xticklabels(feats,rotation=20)
ax[0,1].set_ylabel('シングルトン中央値 / その他中央値')
ax[0,1].set_title('(b) singleton交絡: extrap/近傍疎')

# (c) partial correlation attenuation
ax[1,0].bar(['raw\n-0.147','partial(rank)\n-0.103','partial(analyst)\n-0.084'],
            [0.147,0.103,0.084],color=['steelblue','orange','green'])
ax[1,0].set_ylabel('|Spearman|')
ax[1,0].set_title('(c) knerr+frac_extrap回帰後の減衰 (30-43%)')

# (d) OOS delta R2 across seeds
seeds=['seed1','seed7','seed42']
delta=[-0.0040,0.0043,0.0082]
solo=[-0.0256,np.nan,-0.0238]
ax[1,1].bar(seeds,delta,color='purple',alpha=.7,label='+group_size のOOS ΔR²')
ax[1,1].axhline(0,color='k')
ax[1,1].set_ylabel('OOS ΔR² (base=knerr+frac_extrap)')
ax[1,1].set_title('(d) OOS: group_size追加効果≈0 (単体R²<0)')
ax[1,1].legend()

plt.tight_layout()
plt.savefig('EXP/exp105/verify_groupsize.png',dpi=110)
print('saved EXP/exp105/verify_groupsize.png')
print('binned medians:', dict(med))
