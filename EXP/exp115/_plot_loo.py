import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

R=pd.read_csv('EXP/exp115/_loo_corr.csv')
v=R[(R['n_self_loo']>=100)&(R['n_part']>=100)].copy()
v['gap']=v['r_self_loo']-v['r_part']

fig,ax=plt.subplots(1,2,figsize=(12,4.5))
ax[0].hist(v['r_self_loo'],bins=30,alpha=0.7,label=f'self (leave-own-out)  med={v.r_self_loo.median():.3f}',color='tab:blue')
ax[0].hist(v['r_part'],bins=30,alpha=0.7,label=f'partner group  med={v.r_part.median():.3f}',color='tab:red')
ax[0].set_xlabel('best-lag GR-TVT correlation'); ax[0].set_ylabel('wells')
ax[0].set_title('Self (leave-own-out) vs partner typewell match'); ax[0].legend()

ax[1].scatter(v['r_part'],v['r_self_loo'],s=10,alpha=0.5)
ax[1].plot([-1,1],[-1,1],'k--',lw=1)
ax[1].set_xlabel('r_partner'); ax[1].set_ylabel('r_self (leave-own-out)')
ax[1].set_title(f'self>partner in {100*(v.r_self_loo>v.r_part).mean():.1f}% (n={len(v)})\ninflation from incl. own tw = 0.000')
ax[1].set_xlim(-1,1); ax[1].set_ylim(-1,1)
plt.tight_layout(); plt.savefig('EXP/exp115/loo_self_vs_partner.png',dpi=110)
print('saved EXP/exp115/loo_self_vs_partner.png')
print('median gap', v['gap'].median(), 'frac self>part', (v.r_self_loo>v.r_part).mean())
