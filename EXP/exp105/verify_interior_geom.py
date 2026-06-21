import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
TARGET='rmse_fin'
intr = w[w['frac_extrap']<0.1].copy()
print(f"INTERIOR n={len(intr)}  rmse_fin med={intr[TARGET].median():.3f}")

FEATS = ['align','nb_maxgap_deg','reach_ratio','knerr_min','max_absdrift_pred',
         'knerr_wmean','dip_pred','mean_drift_pred','nbR','nbdist_mean','gr_tw_rmse_known',
         'frac_extrap','mean_h','nb_area_log','reach_ratio']
FEATS = list(dict.fromkeys(FEATS))

# ---------- (A) Reproduce analyst's IN-SAMPLE tercile AUC ----------
print("\n==== (A) IN-SAMPLE tercile AUC (analyst's method) ====")
q1,q2 = intr[TARGET].quantile([1/3,2/3])
good = intr[TARGET]<=q1; bad = intr[TARGET]>=q2
print(f"good<= {q1:.2f} (n={good.sum()}), bad>= {q2:.2f} (n={bad.sum()})")
sub = intr[good|bad]; lab=good[good|bad].astype(int).values  # 1=good
for f in ['align','nb_maxgap_deg','reach_ratio','knerr_min','max_absdrift_pred']:
    x=sub[f].fillna(sub[f].median()).values
    a=roc_auc_score(lab,x); a=max(a,1-a)
    print(f"  {f:20s} AUC={a:.3f}")

# ---------- (B) OOS GroupKFold: per-well predicted rmse using SINGLE feature
# (rank/regression). Then AUC of OOF predictions vs binary good/bad. Two seeds.
print("\n==== (B) OOS single-feature discrimination (GroupKFold, leak-free) ====")
# Method: bin target into bad (top tercile) vs rest within interior. For each feature,
# we DON'T fit a model -- a single feature's monotone discrimination of held-out wells
# is just its AUC on the test fold. But to be honest-OOS we sign-align using TRAIN fold
# only, then measure AUC on TEST fold. Aggregate OOF AUC. Different from analyst (he used
# whole-set sign + whole-set AUC = in-sample).
def oos_single_auc(df, feats, seed):
    g=df['tw_group'].values
    y_bad = (df[TARGET]>=df[TARGET].quantile(2/3)).astype(int).values  # 1=BAD
    # shuffle groups for a different fold assignment
    rng=np.random.RandomState(seed)
    uniq=np.unique(g); perm=rng.permutation(len(uniq))
    remap={u:perm[i] for i,u in enumerate(uniq)}
    g2=np.array([remap[x] for x in g])
    gkf=GroupKFold(n_splits=5)
    out={}
    for f in feats:
        x_all=df[f].fillna(df[f].median()).values
        oof=np.full(len(df),np.nan)
        for tr,te in gkf.split(df,y_bad,g2):
            # sign-align on TRAIN: does higher feature => more bad?
            if np.std(x_all[tr])<1e-12:
                oof[te]=0.0; continue
            r,_=spearmanr(x_all[tr], y_bad[tr])
            sign = 1.0 if (r is not None and r>=0) else -1.0
            oof[te]=sign*x_all[te]
        try: a=roc_auc_score(y_bad, oof)
        except Exception: a=np.nan
        out[f]=a
    return out, y_bad.mean()

res={}
for seed in [0,7,42]:
    a,brate=oos_single_auc(intr,FEATS,seed)
    res[seed]=a
print(f"  bad rate (top tercile) = {brate:.3f}")
print(f"  {'feature':20s}{'seed0':>8s}{'seed7':>8s}{'seed42':>8s}{'mean':>8s}{'std':>7s}")
keyf=['align','nb_maxgap_deg','reach_ratio','nbR','mean_h','nb_area_log',
      'knerr_min','knerr_wmean','max_absdrift_pred','dip_pred','mean_drift_pred',
      'frac_extrap','gr_tw_rmse_known']
rows={}
for f in keyf:
    vals=[res[s][f] for s in [0,7,42]]
    m=np.mean(vals); sd=np.std(vals)
    rows[f]=(vals,m,sd)
    print(f"  {f:20s}{vals[0]:8.3f}{vals[1]:8.3f}{vals[2]:8.3f}{m:8.3f}{sd:7.3f}")

# ---------- (C) continuous OOS: Spearman of feature with rmse_fin within interior,
# bootstrap CI over groups (group-block bootstrap) to see if geom != 0
print("\n==== (C) group-block bootstrap |Spearman| (does it overlap 0?) ====")
gnames=intr['tw_group'].values
uniq=np.unique(gnames)
rng=np.random.RandomState(3)
for f in ['align','nb_maxgap_deg','reach_ratio','knerr_min','max_absdrift_pred']:
    base,_=spearmanr(intr[f], intr[TARGET], nan_policy='omit')
    boots=[]
    for _ in range(500):
        samp=rng.choice(uniq,size=len(uniq),replace=True)
        idx=np.concatenate([np.where(gnames==u)[0] for u in samp])
        r,_=spearmanr(intr[f].values[idx], intr[TARGET].values[idx], nan_policy='omit')
        boots.append(r)
    lo,hi=np.percentile(boots,[2.5,97.5])
    print(f"  {f:20s} rho={base:+.3f}  95%CI=[{lo:+.3f},{hi:+.3f}]  {'<<0excl>>' if lo*hi>0 else 'incl0'}")

# ---------- FIGURE ----------
fig,axs=plt.subplots(1,2,figsize=(14,6))
ax=axs[0]
order=keyf
m=[rows[f][1] for f in order]; sd=[rows[f][2] for f in order]
yi=np.arange(len(order))
cols=['C0' if f in('align','nb_maxgap_deg','reach_ratio','nbR','mean_h','nb_area_log','frac_extrap') else 'C3' for f in order]
ax.barh(yi,m,xerr=sd,color=cols)
ax.axvline(0.5,color='k',ls=':')
ax.set_yticks(yi); ax.set_yticklabels(order,fontsize=9); ax.invert_yaxis()
ax.set_xlim(0.45,0.8); ax.set_xlabel('OOS AUC (BAD detection, mean±std over 3 fold-seeds)')
ax.set_title('INTERIOR OOS single-feature AUC\n青=geometry, 赤=trust/drift')

ax=axs[1]
for f in ['align','nb_maxgap_deg','reach_ratio','knerr_min','max_absdrift_pred']:
    base,_=spearmanr(intr[f], intr[TARGET], nan_policy='omit')
    ax.scatter(intr[f],intr[TARGET],s=6,alpha=0.3,label=f'{f} rho={base:+.2f}')
ax.set_ylim(0,40); ax.set_xlabel('feature'); ax.set_ylabel('rmse_fin')
ax.set_title('INTERIOR feature vs rmse_fin')
ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig('EXP/exp105/verify_interior_geom.png',dpi=110)
print("\nsaved EXP/exp105/verify_interior_geom.png")
