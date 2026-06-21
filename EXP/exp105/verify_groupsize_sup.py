import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import japanize_matplotlib

df = pd.read_pickle('EXP/exp105/exp105_well.pkl')
N = len(df); print("N =", N)

def rankt(x): return pd.Series(np.asarray(x,float)).rank().values
def lin_resid(t, X):
    Xc = np.column_stack([np.ones(len(X)), X])
    b,*_ = np.linalg.lstsq(Xc, t, rcond=None)
    return t - Xc@b
def partial_spearman(a, b, ctrls):
    ra, rb = rankt(a), rankt(b)
    RC = np.column_stack([rankt(c) for c in ctrls])
    return np.corrcoef(lin_resid(ra,RC), lin_resid(rb,RC))[0,1]

gs, y = df['group_size'].values, df['rmse_fin'].values
rho,p = spearmanr(gs,y)
print(f"\nRAW Spearman(gs,rmse_fin)={rho:.4f} p={p:.2e}  [analyst -0.147]")

# analyst partial (OLS on raw y, controls knerr+frac_extrap)
res = lin_resid(y, df[['knerr_wmean','frac_extrap']].values)
ra,pa = spearmanr(gs,res)
print(f"PARTIAL(analyst-method) ={ra:.4f} p={pa:.2e}  [analyst -0.084]  attenuation={ra/rho:.2f}x")
pr = partial_spearman(gs, y, [df['knerr_wmean'], df['frac_extrap']])
print(f"PARTIAL(rank-method)    ={pr:.4f}  attenuation={pr/rho:.2f}x")

# CONFOUND lens: control for FULL sparsity/distance bundle
bundle = ['knerr_wmean','frac_extrap','nbdist_mean','nb_area_log','nb_maxgap_deg','nbR','reach_ratio']
pf = partial_spearman(gs, y, [df[c] for c in bundle])
print(f"PARTIAL(full sparsity+dist bundle) ={pf:.4f}  attenuation={pf/rho:.2f}x")

print("\ngroup_size correlated with sparsity/distance features:")
for c in bundle:
    r,_=spearmanr(gs, df[c]); print(f"  gs vs {c:14s}: {r:+.3f}")

# is the raw effect tail-driven / a couple of tw_groups?
print("\nROBUSTNESS:")
yc = np.clip(y, None, np.quantile(y,0.95))
print(f"  winsorize rmse_fin@95%: Spearman={spearmanr(gs,yc)[0]:.4f}")
sub=df[df.group_size>=2]
print(f"  drop singletons (n={len(sub)}): Spearman={spearmanr(sub.group_size,sub.rmse_fin)[0]:.4f}")
# leave-one-tw_group-out jackknife on raw rho
rhos=[]
for g in df.tw_group.unique():
    d=df[df.tw_group!=g]; rhos.append(spearmanr(d.group_size,d.rmse_fin)[0])
rhos=np.array(rhos)
print(f"  leave-one-tw_group-out raw rho: min={rhos.min():.4f} max={rhos.max():.4f} mean={rhos.mean():.4f}")

# OOS testability problem: group_size near-constant within tw_group
u = df.groupby('tw_group')['group_size'].nunique()
print(f"\nOOS-TESTABILITY: group_size unique-vals per tw_group: max={u.max()}, #groups>1={(u>1).sum()}/{u.size}")
print("  => under GroupKFold(tw_group), held-out wells share one group_size value => no within-fold gradient.")

# singleton confounder medians
sing=df.group_size==1
print(f"\nSINGLETON(n={sing.sum()}) medians vs rest:")
for c in ['frac_extrap','knerr_wmean','nbdist_mean','rmse_fin','rmse_flat']:
    print(f"  {c:13s}: {df.loc[sing,c].median():.4f} vs {df.loc[~sing,c].median():.4f}")

fig,ax=plt.subplots(1,2,figsize=(11,4.2))
ax[0].scatter(gs,y,s=9,alpha=.4); ax[0].set_xlabel('group_size'); ax[0].set_ylabel('rmse_fin')
ax[0].set_title(f'raw Spearman={rho:.3f}')
labels=['raw','part(kn+fe)','part(full)']; vals=[rho,pr,pf]
ax[1].bar(labels,vals,color=['#444','#888','#bbb']); ax[1].axhline(0,c='k',lw=.6)
ax[1].set_ylabel('Spearman(gs,rmse_fin)'); ax[1].set_title('attenuation under controls')
for i,v in enumerate(vals): ax[1].text(i,v,f'{v:.3f}',ha='center',va='bottom' if v<0 else 'top',fontsize=8)
plt.tight_layout(); plt.savefig('EXP/exp105/verify_groupsize_sup.png',dpi=110)
print("\nsaved EXP/exp105/verify_groupsize_sup.png")
