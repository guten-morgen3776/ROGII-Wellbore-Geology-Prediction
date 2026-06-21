import numpy as np, pandas as pd, sys
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
df = pd.read_pickle('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp105/exp105_well.pkl')
df['absdip']=df['dip_pred'].abs()
sub=df[df['frac_extrap']>0.3].copy()
q1,q2=sub['rmse_fin'].quantile([1/3,2/3])
good=sub[sub['rmse_fin']<=q1]; bad=sub[sub['rmse_fin']>=q2]
lab=pd.concat([good.assign(y=0),bad.assign(y=1)]).reset_index(drop=True)
print("lab n",len(lab),"groups",lab['tw_group'].nunique()); sys.stdout.flush()

def oos_single(lab,feat,seed,n_splits=5):
    rng=np.random.RandomState(seed); uniq=lab['tw_group'].unique()
    perm=rng.permutation(uniq); remap={g:i for i,g in enumerate(perm)}
    gg=lab['tw_group'].map(remap).values
    gkf=GroupKFold(n_splits=n_splits); oof=np.zeros(len(lab)); y=lab['y'].values; X=lab[feat].values
    for tr,te in gkf.split(X,y,gg):
        atr=roc_auc_score(y[tr],X[tr]) if len(np.unique(y[tr]))>1 else 0.5
        oof[te]=(1 if atr>=0.5 else -1)*X[te]
    return roc_auc_score(y,oof)

print("=== OOS single-feature AUC (3 seeds) ==="); sys.stdout.flush()
for f in ['max_absdrift_pred','absdip','dip_pred','knerr_min','knerr_wmean','reach_ratio','nb_maxgap_deg','frac_extrap']:
    vals=[oos_single(lab,f,s) for s in (0,1,2,3,4)]
    print(f"  {f:20s} mean {np.mean(vals):.3f}  per-seed {[f'{v:.3f}' for v in vals]}"); sys.stdout.flush()

def oos_group(lab,feats,seed,n_splits=5):
    rng=np.random.RandomState(seed); uniq=lab['tw_group'].unique()
    perm=rng.permutation(uniq); remap={g:i for i,g in enumerate(perm)}
    gg=lab['tw_group'].map(remap).values
    gkf=GroupKFold(n_splits=n_splits); oof=np.zeros(len(lab)); y=lab['y'].values; X=lab[feats].values
    for tr,te in gkf.split(X,y,gg):
        clf=HistGradientBoostingClassifier(max_iter=100,max_depth=3,learning_rate=0.06,min_samples_leaf=8,l2_regularization=1.0,random_state=seed)
        clf.fit(X[tr],y[tr]); oof[te]=clf.predict_proba(X[te])[:,1]
    return roc_auc_score(y,oof)

dip=['max_absdrift_pred','dip_pred','absdip','mean_drift_pred']
trust=['knerr_min','knerr_wmean','knerr_spread','knerr_nforms']
geom=['reach_ratio','nb_maxgap_deg','nbR','align','nb_area_log','nb_spread','frac_extrap','mean_h','max_h','p90_h','md_cross0']
print("=== OOS group AUC (HGB, 3 seeds) ==="); sys.stdout.flush()
for nm,fam in [('dip',dip),('trust',trust),('geom',geom)]:
    vals=[oos_group(lab,fam,s) for s in (0,1,2)]
    print(f"  {nm:8s} mean {np.mean(vals):.3f}  {[f'{v:.3f}' for v in vals]}"); sys.stdout.flush()
print("ALLDONE"); sys.stdout.flush()
