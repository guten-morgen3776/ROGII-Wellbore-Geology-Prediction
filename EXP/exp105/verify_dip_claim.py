import numpy as np, pandas as pd, sys
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, japanize_matplotlib
df=pd.read_pickle('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp105/exp105_well.pkl')
df['absdip']=df['dip_pred'].abs()
dip=['max_absdrift_pred','dip_pred','absdip','mean_drift_pred']
trust=['knerr_min','knerr_wmean','knerr_spread','knerr_nforms']
geom=['reach_ratio','nb_maxgap_deg','nbR','align','nb_area_log','nb_spread','frac_extrap','mean_h','max_h','p90_h','md_cross0']

def oos_r2(df,feats,seeds=(0,1,2),n_splits=5):
    y=df['rmse_fin'].values; r2s=[]
    for seed in seeds:
        rng=np.random.RandomState(seed); uniq=df['tw_group'].unique()
        perm=rng.permutation(uniq); remap={g:i for i,g in enumerate(perm)}
        gg=df['tw_group'].map(remap).values
        gkf=GroupKFold(n_splits=n_splits); oof=np.zeros(len(df)); X=df[feats].values
        for tr,te in gkf.split(X,y,gg):
            reg=HistGradientBoostingRegressor(max_iter=150,max_depth=3,learning_rate=0.05,min_samples_leaf=10,l2_regularization=1.0,random_state=seed)
            reg.fit(X[tr],y[tr]); oof[te]=reg.predict(X[te])
        r2s.append(1-np.sum((y-oof)**2)/np.sum((y-y.mean())**2))
    return np.mean(r2s),r2s
print("=== full773 OOS R2 (rmse_fin) ==="); sys.stdout.flush()
r2res={}
for nm,fam in [('dip',dip),('trust',trust),('geom',geom),('ALL',dip+trust+geom)]:
    m,a=oos_r2(df,fam); r2res[nm]=m
    print(f"  {nm:6s} R2 {m:.4f}  {[f'{x:.3f}' for x in a]}"); sys.stdout.flush()

# figure: in-sample vs OOS single AUC on subset + group bars
sub=df[df['frac_extrap']>0.3].copy()
q1,q2=sub['rmse_fin'].quantile([1/3,2/3])
lab=pd.concat([sub[sub['rmse_fin']<=q1].assign(y=0),sub[sub['rmse_fin']>=q2].assign(y=1)]).reset_index(drop=True)
head=['max_absdrift_pred','absdip','knerr_min','knerr_wmean','reach_ratio','nb_maxgap_deg']
ins=[max(roc_auc_score(lab['y'],lab[f]),1-roc_auc_score(lab['y'],lab[f])) for f in head]
# OOS group AUC
def oos_g_auc(lab,feats,seeds=(0,1,2),n_splits=5):
    y=lab['y'].values; out=[]
    for seed in seeds:
        rng=np.random.RandomState(seed); uniq=lab['tw_group'].unique()
        perm=rng.permutation(uniq); remap={g:i for i,g in enumerate(perm)}
        gg=lab['tw_group'].map(remap).values
        gkf=GroupKFold(n_splits=n_splits); oof=np.zeros(len(lab)); X=lab[feats].values
        for tr,te in gkf.split(X,y,gg):
            clf=HistGradientBoostingClassifier(max_iter=100,max_depth=3,learning_rate=0.06,min_samples_leaf=8,l2_regularization=1.0,random_state=seed)
            clf.fit(X[tr],y[tr]); oof[te]=clf.predict_proba(X[te])[:,1]
        out.append(roc_auc_score(y,oof))
    return np.mean(out)
gAUC={nm:oos_g_auc(lab,fam) for nm,fam in [('dip',dip),('trust',trust),('geom',geom)]}
print("=== subset OOS group AUC ===",{k:round(v,3) for k,v in gAUC.items()}); sys.stdout.flush()

fig,ax=plt.subplots(1,2,figsize=(13,5))
x=np.arange(len(head)); ax[0].bar(x,ins,color=['teal' if 'dip' in h or 'drift' in h else ('orange' if 'knerr' in h else 'gray') for h in head])
ax[0].axhline(0.5,ls='--',c='k'); ax[0].set_xticks(x); ax[0].set_xticklabels(head,rotation=40,ha='right',fontsize=8)
ax[0].set_title('単一特徴 in-sample AUC (frac_extrap>0.3, n=%d)\nteal=dip orange=knerr gray=geom'%len(sub)); ax[0].set_ylabel('AUC max(a,1-a)')
gn=['dip','trust','geom']; ax[1].bar(gn,[gAUC[g] for g in gn],color=['teal','orange','gray'])
ax[1].axhline(0.5,ls='--',c='k'); ax[1].set_title('OOS群AUC(HGB,GroupKFold) — 多変量だと差は縮小'); ax[1].set_ylabel('OOS AUC')
plt.tight_layout(); plt.savefig('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp105/verify_dip_claim.png',dpi=110)
print("saved fig"); sys.stdout.flush()
