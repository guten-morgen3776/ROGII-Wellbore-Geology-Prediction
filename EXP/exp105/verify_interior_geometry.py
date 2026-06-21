import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import japanize_matplotlib

w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
ALL = w.copy()
INT = w[w['frac_extrap']<0.1].copy()
print(f"interior n={len(INT)}  full n={len(ALL)}")

# bad = top tercile of rmse_fin (ORACLE target). Define within the subset.
def make_bad(df):
    q = df['rmse_fin'].quantile(2/3)
    return (df['rmse_fin']>q).astype(int), q

# ---------- PART A: reproduce analyst single-feature tercile AUC (in-sample, signed) ----------
# tercile AUC procedure: AUC of feature ranking vs bad label
def tercile_auc(df, feat, bad):
    x = df[feat].values
    m = np.isfinite(x)
    a = roc_auc_score(bad[m], x[m])
    return max(a, 1-a)  # direction-agnostic

bad_int, q_int = make_bad(INT)
feats_geo = ['align','nb_maxgap_deg','reach_ratio','nbR','nb_spread','nb_area_log']
feats_trust = ['knerr_min','knerr_wmean','max_absdrift_pred','dip_pred','mean_drift_pred','gr_tw_rmse_known']
print("\n[A] interior in-sample tercile AUC (analyst's procedure):")
for f in feats_geo+feats_trust:
    print(f"   {f:20s} {tercile_auc(INT,f,bad_int):.3f}")

# ---------- PART B: OOS single-feature AUC via GroupKFold ----------
def oos_single_auc(df, feat, bad, groups, k=5):
    x = df[[feat]].values
    y = bad.values
    g = groups.values
    m = np.isfinite(x[:,0])
    x,y,g = x[m],y[m],g[m]
    gkf = GroupKFold(n_splits=k)
    oof = np.full(len(y), np.nan)
    for tr,te in gkf.split(x,y,g):
        if len(np.unique(y[tr]))<2: continue
        clf = LogisticRegression(max_iter=1000)
        # standardize
        mu,sd = x[tr].mean(),x[tr].std()+1e-9
        clf.fit((x[tr]-mu)/sd, y[tr])
        oof[te] = clf.predict_proba((x[te]-mu)/sd)[:,1]
    mm = np.isfinite(oof)
    return roc_auc_score(y[mm], oof[mm])

print("\n[B] interior OOS single-feature AUC (GroupKFold tw_group, k=5):")
oos_int = {}
for f in feats_geo+feats_trust:
    a = oos_single_auc(INT,f,bad_int,INT['tw_group'])
    oos_int[f]=a
    print(f"   {f:20s} OOS AUC {a:.3f}")

# ---------- LENS (i): is knerr/drift secretly correlated with extrap/distance? ----------
print("\n[C] LENS(i) Spearman corr of trust feats vs extrap/distance (full 773):")
for f in feats_trust:
    r1,_ = spearmanr(ALL[f], ALL['frac_extrap'], nan_policy='omit')
    r2,_ = spearmanr(ALL[f], ALL['nbdist_mean'], nan_policy='omit')
    r3,_ = spearmanr(ALL[f], ALL['mean_h'], nan_policy='omit')
    print(f"   {f:20s} extrap {r1:+.3f}  nbdist {r2:+.3f}  mean_h {r3:+.3f}")
print("   (geometry feats for reference)")
for f in feats_geo:
    r1,_ = spearmanr(ALL[f], ALL['frac_extrap'], nan_policy='omit')
    print(f"   {f:20s} extrap {r1:+.3f}")

# ---------- LENS: partial corr controlling for extrap/distance (interior, vs ORACLE rmse_fin) ----------
def partial_spear(df, f, target, controls):
    sub = df[[f,target]+controls].dropna()
    from numpy.linalg import lstsq
    def resid(y, X):
        X1 = np.column_stack([np.ones(len(X)), X])
        b,_,_,_ = lstsq(X1, y, rcond=None)
        return y - X1@b
    # rank-transform for spearman-like
    R = sub.rank()
    C = R[controls].values
    rf = resid(R[f].values, C)
    rt = resid(R[target].values, C)
    if rf.std()<1e-9 or rt.std()<1e-9: return np.nan
    return np.corrcoef(rf,rt)[0,1]

print("\n[D] LENS partial Spearman (interior) feat vs rmse_fin, controlling extrap+nbdist+mean_h:")
ctrl=['frac_extrap','nbdist_mean','mean_h']
for f in feats_geo+feats_trust:
    raw,_ = spearmanr(INT[f], INT['rmse_fin'], nan_policy='omit')
    par = partial_spear(INT, f, 'rmse_fin', ctrl)
    print(f"   {f:20s} raw {raw:+.3f}  partial {par:+.3f}")

# ---------- LENS (iii): drop top groups -- is knerr OOS gain driven by a few groups? ----------
print("\n[E] LENS(iii) interior knerr_min OOS AUC, dropping largest groups one at a time:")
gsz = INT['tw_group'].value_counts()
base = oos_single_auc(INT,'knerr_min',bad_int,INT['tw_group'])
print(f"   base knerr_min OOS AUC {base:.3f}")
for gid in gsz.index[:3]:
    sub = INT[INT['tw_group']!=gid].copy()
    bads,_=make_bad(sub)
    a=oos_single_auc(sub,'knerr_min',bads,sub['tw_group'])
    print(f"   drop group {gid} (n={gsz[gid]}): {a:.3f}")
# drop top-5 groups together
top5=set(gsz.index[:5])
sub=INT[~INT['tw_group'].isin(top5)].copy()
bads,_=make_bad(sub)
print(f"   drop top5 groups (n_left={len(sub)}): {oos_single_auc(sub,'knerr_min',bads,sub['tw_group']):.3f}")

# ---------- LENS (ii) confirm no oracle leaking: build a multi-feat OOS model with ONLY leak-free geom vs trust ----------
def oos_multi_auc(df, feats, bad, groups, k=5):
    X = df[feats].values; y=bad.values; g=groups.values
    m=np.all(np.isfinite(X),axis=1)
    X,y,g=X[m],y[m],g[m]
    gkf=GroupKFold(k); oof=np.full(len(y),np.nan)
    for tr,te in gkf.split(X,y,g):
        if len(np.unique(y[tr]))<2: continue
        mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9
        clf=LogisticRegression(max_iter=2000)
        clf.fit((X[tr]-mu)/sd,y[tr])
        oof[te]=clf.predict_proba((X[te]-mu)/sd)[:,1]
    mm=np.isfinite(oof)
    return roc_auc_score(y[mm],oof[mm])
print("\n[F] interior OOS multivariate AUC (leak-free only):")
print(f"   geometry block  {oos_multi_auc(INT,feats_geo,bad_int,INT['tw_group']):.3f}")
print(f"   trust block     {oos_multi_auc(INT,feats_trust,bad_int,INT['tw_group']):.3f}")
print(f"   geom+trust      {oos_multi_auc(INT,feats_geo+feats_trust,bad_int,INT['tw_group']):.3f}")

# ---------- figure ----------
fig,ax=plt.subplots(1,2,figsize=(13,5))
order=feats_geo+feats_trust
insamp=[tercile_auc(INT,f,bad_int) for f in order]
oosv=[oos_int[f] for f in order]
y=np.arange(len(order))
ax[0].barh(y-0.2,insamp,0.4,label='in-sample',color='#bbb')
ax[0].barh(y+0.2,oosv,0.4,label='OOS GroupKFold',color='#c33')
ax[0].axvline(0.5,ls='--',c='k')
ax[0].set_yticks(y); ax[0].set_yticklabels(order); ax[0].set_xlim(0.45,0.75)
ax[0].set_title('interior 単一特徴 AUC (in-sample vs OOS)'); ax[0].legend()
# partial vs raw
raws=[abs(spearmanr(INT[f],INT['rmse_fin'],nan_policy='omit')[0]) for f in order]
pars=[abs(partial_spear(INT,f,'rmse_fin',ctrl)) for f in order]
ax[1].barh(y-0.2,raws,0.4,label='raw |spearman|',color='#bbb')
ax[1].barh(y+0.2,pars,0.4,label='partial (ctrl extrap/dist)',color='#36c')
ax[1].set_yticks(y); ax[1].set_yticklabels(order)
ax[1].set_title('interior feat vs rmse_fin 相関 (confound統制)'); ax[1].legend()
plt.tight_layout(); plt.savefig('EXP/exp105/verify_interior_geometry.png',dpi=110)
print("\nsaved fig")
