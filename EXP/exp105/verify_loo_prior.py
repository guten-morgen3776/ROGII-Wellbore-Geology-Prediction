import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import japanize_matplotlib

df = pd.read_pickle('EXP/exp105/exp105_well.pkl').copy()
y = df['rmse_fin'].values
grp = df['tw_group'].values
N = len(df)

def oos_r2(pred, actual):
    return 1 - np.sum((actual-pred)**2)/np.sum((actual-actual.mean())**2)

# 1. naive global LOO prior
gmean = y.mean()
gsum = pd.Series(y).groupby(grp).transform('sum').values
gcnt = pd.Series(y).groupby(grp).transform('count').values
loo_prior = np.where(gcnt>1, (gsum-y)/(gcnt-1), gmean)
r2_loo = oos_r2(loo_prior, y); sp_loo = spearmanr(loo_prior,y).correlation
print(f"[LOO prior] OOS R2={r2_loo:.4f} Spearman={sp_loo:.4f}")

# 2. knerr-only HGB
gkf = GroupKFold(n_splits=5)
def gkf_oof(X):
    oof=np.zeros(N)
    for tr,te in gkf.split(X,y,grp):
        m=HistGradientBoostingRegressor(random_state=0,max_iter=200); m.fit(X[tr],y[tr]); oof[te]=m.predict(X[te])
    return oof
knerr_cols=['knerr_min','knerr_wmean','knerr_spread','knerr_nforms']
oof_k=gkf_oof(df[knerr_cols].values)
r2_k=oos_r2(oof_k,y); sp_k=spearmanr(oof_k,y).correlation
print(f"[knerr HGB] OOS R2={r2_k:.4f} Spearman={sp_k:.4f}")
print(f"[knerr_min raw] Spearman={spearmanr(df['knerr_min'],y).correlation:.4f}")

# 3. combo, fold-honest prior
def gkf_oof_with_prior(base_cols):
    oof=np.zeros(N)
    for tr,te in gkf.split(np.zeros((N,1)),y,grp):
        ytr=y[tr]; gtr=grp[tr]; gm=ytr.mean()
        gmap=pd.Series(ytr,index=gtr).groupby(level=0).mean().to_dict()
        prior_all=np.array([gmap.get(g,gm) for g in grp])
        s=pd.Series(ytr).groupby(gtr).transform('sum').values
        c=pd.Series(ytr).groupby(gtr).transform('count').values
        prior_tr=np.where(c>1,(s-ytr)/(c-1),gm)
        Xtr=np.column_stack([df[base_cols].values[tr],prior_tr])
        Xte=np.column_stack([df[base_cols].values[te],prior_all[te]])
        m=HistGradientBoostingRegressor(random_state=0,max_iter=200); m.fit(Xtr,ytr); oof[te]=m.predict(Xte)
    return oof
oof_combo=gkf_oof_with_prior(knerr_cols)
print(f"[knerr+LOOprior HGB] OOS R2={oos_r2(oof_combo,y):.4f}")
r2_combo=oos_r2(oof_combo,y)

# 4. tail AUC
thr=np.quantile(y,0.95); tail=(y>=thr).astype(int)
print(f"[tail-AUC 95%] LOOprior={roc_auc_score(tail,loo_prior):.4f} knerrHGB={roc_auc_score(tail,oof_k):.4f}")

print("\n===== CONFOUND LENS =====")
# fold-honest group prior alone (no leakage across folds)
def gkf_prior_only():
    oof=np.zeros(N)
    for tr,te in gkf.split(np.zeros((N,1)),y,grp):
        ytr=y[tr];gtr=grp[tr];gm=ytr.mean()
        gmap=pd.Series(ytr,index=gtr).groupby(level=0).mean().to_dict()
        oof[te]=np.array([gmap.get(g,gm) for g in grp[te]])
    return oof
oof_ph=gkf_prior_only()
r2_ph=oos_r2(oof_ph,y); sp_ph=spearmanr(oof_ph,y).correlation
print(f"[fold-honest group prior] OOS R2={r2_ph:.4f} Spearman={sp_ph:.4f}")

# drop top-3 groups
gsizes=pd.Series(grp).value_counts(); big=gsizes.index[:3].tolist()
m=~np.isin(grp,big)
print(f"[LOO prior drop top-3 grp] n={m.sum()} Spearman={spearmanr(loo_prior[m],y[m]).correlation:.4f}")

# leave-one-group-out range
sps=[(g,spearmanr(loo_prior[grp!=g],y[grp!=g]).correlation) for g in np.unique(grp)]
sps.sort(key=lambda t:t[1])
print(f"[LOG-out Spearman] min={sps[0][1]:.4f}(drop {sps[0][0]}) max={sps[-1][1]:.4f}")

# partial spearman controlling extrap+geom
def rankz(a): return pd.Series(a).rank().values
def partial_sp(a,b,Cmat):
    ra,rb=rankz(a),rankz(b)
    rc=np.column_stack([rankz(Cmat[:,j]) for j in range(Cmat.shape[1])])
    ra=ra-LinearRegression().fit(rc,ra).predict(rc)
    rb=rb-LinearRegression().fit(rc,rb).predict(rc)
    return np.corrcoef(ra,rb)[0,1]
conf=['frac_extrap','mean_h','reach_ratio','nbdist_mean','nb_maxgap_deg']
C=df[conf].values
print(f"[LOO prior vs y | ctrl extrap+geom] partial Sp={partial_sp(loo_prior,y,C):.4f} (raw {sp_loo:.4f})")
print(f"[knerr_min vs y | ctrl extrap+geom] partial Sp={partial_sp(df['knerr_min'].values,y,C):.4f}")
print(f"[group prior vs knerr_wmean] Spearman={spearmanr(loo_prior,df['knerr_wmean']).correlation:.4f}")

fig,ax=plt.subplots(1,2,figsize=(11,4.5))
ax[0].scatter(loo_prior,y,s=8,alpha=0.4); ax[0].plot([0,y.max()],[0,y.max()],'r--',lw=1)
ax[0].set_xlabel('group LOO prior'); ax[0].set_ylabel('actual rmse_fin')
ax[0].set_title(f'LOO prior vs actual OOS R2={r2_loo:.3f} Sp={sp_loo:.3f}')
labels=['LOOprior','knerr HGB','knerr+prior','prior honest']; vals=[r2_loo,r2_k,r2_combo,r2_ph]
ax[1].bar(labels,vals,color=['#4c72b0','#dd8452','#55a868','#8172b3']); ax[1].axhline(0,color='k',lw=0.8)
ax[1].set_ylabel('OOS R2'); ax[1].set_title('OOS R2 comparison')
for i,v in enumerate(vals): ax[1].text(i,v+(0.001 if v>=0 else -0.004),f'{v:.3f}',ha='center',fontsize=9)
plt.tight_layout(); plt.savefig('EXP/exp105/verify_loo_prior.png',dpi=110); print("saved fig")
