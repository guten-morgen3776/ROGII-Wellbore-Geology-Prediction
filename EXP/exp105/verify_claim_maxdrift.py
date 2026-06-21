"""
Adversarial verification: is max_absdrift_pred the strongest leak-free
discriminator of good/bad wells (rmse_fin), beating knerr & frac_extrap?

Skeptic lens = CONFOUND:
 (i)  is max_absdrift_pred secretly an extrapolation/distance proxy?
 (ii) is any oracle sneaking in? (we only use declared LEAK cols)
 (iii) is the OOS gain driven by a couple tw_groups? -> drop-top-group jackknife
Controls: partial corr, stratify by frac_extrap, leave-one-feature single-feature OOS,
          drop-top-groups robustness of permutation importance.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from scipy.stats import pearsonr, spearmanr

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")

LEAK = ["knerr_min","knerr_wmean","knerr_spread","knerr_nforms",
        "frac_extrap","mean_h","max_h","p90_h","h_start","h_end","md_cross0",
        "dip_pred","max_absdrift_pred","mean_drift_pred",
        "nbR","align","nbdist_mean","nb_maxgap_deg","nb_area_log","nb_spread","reach_ratio",
        "n_eval","md_len","well_len","n_known","md_known_len","anchor_tvt","z_range_eval",
        "gr_tw_rmse_known","gr_tw_corr_known","gr_tw_cov","group_size"]
ORACLE = ["rmse_raw","rmse_fin","rmse_flat","err_bias","err_trend","err_scatter",
          "err_lin_r2","level_frac","drift_frac","scatter_frac"]

X = w[LEAK].astype(float).values
y = w["rmse_fin"].values.astype(float)
groups = w["tw_group"].values
gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(X, groups=groups))

def gbr(): return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                            subsample=0.8, random_state=0)

def oos_pred(Xmat, yv, fold_list):
    pred = np.full(len(yv), np.nan)
    for tr,te in fold_list:
        m=gbr(); m.fit(Xmat[tr], yv[tr]); pred[te]=m.predict(Xmat[te])
    return pred

# ---------- A. Reproduce base OOS R2 + permutation importance ----------
base_pred = oos_pred(X, y, folds)
base_r2 = r2_score(y, base_pred)
NREP=10
def perm_imp(cols, Xmat, yv, fold_list, base):
    out={}
    for col in cols:
        j=LEAK.index(col); drops=[]
        for rep in range(NREP):
            pred=np.full(len(yv),np.nan)
            for tr,te in fold_list:
                m=gbr(); m.fit(Xmat[tr], yv[tr])
                Xte=Xmat[te].copy()
                rs=np.random.RandomState(rep)
                Xte[:,j]=Xte[rs.permutation(len(te)),j]
                pred[te]=m.predict(Xte)
            drops.append(base - r2_score(yv,pred))
        out[col]=(np.mean(drops),np.std(drops))
    return out

key=["max_absdrift_pred","knerr_wmean","knerr_min","frac_extrap","mean_drift_pred","dip_pred"]
imp=perm_imp(key, X, y, folds, base_r2)
print("="*70); print("A. Reproduce permutation importance (target rmse_fin)")
print(f"base OOS R2 = {base_r2:.4f}")
for c in key: print(f"  {c:20s} deltaR2 = {imp[c][0]:+.4f} +/- {imp[c][1]:.4f}")

# ---------- B. Is max_absdrift_pred an extrapolation/distance proxy? ----------
print("="*70); print("B. CONFOUND (i): max_absdrift_pred vs extrapolation/distance features")
dist_feats=["frac_extrap","mean_h","max_h","p90_h","h_end","reach_ratio","nbdist_mean","md_len"]
mad=w["max_absdrift_pred"].values.astype(float)
for f in dist_feats:
    pe=pearsonr(mad, w[f].values.astype(float))[0]
    sp=spearmanr(mad, w[f].values.astype(float)).correlation
    print(f"  corr(max_absdrift_pred, {f:14s}) pearson={pe:+.3f} spearman={sp:+.3f}")

# ---------- B2. partial: does max_absdrift survive after residualizing on dist feats? ----------
# Single-feature OOS: predict rmse_fin from max_absdrift alone vs from extrap-block alone
def single_oos(cols):
    idx=[LEAK.index(c) for c in cols]
    Xs=X[:,idx]
    folds_s=list(GroupKFold(5).split(Xs,groups=groups))
    p=np.full(len(y),np.nan)
    for tr,te in folds_s:
        m=gbr(); m.fit(Xs[tr],y[tr]); p[te]=m.predict(Xs[te])
    return r2_score(y,p)
print("-"*70)
print(f"  OOS R2 from max_absdrift_pred ALONE          = {single_oos(['max_absdrift_pred']):+.4f}")
print(f"  OOS R2 from frac_extrap ALONE                = {single_oos(['frac_extrap']):+.4f}")
print(f"  OOS R2 from extrap/dist block (8 feats)      = {single_oos(dist_feats):+.4f}")
print(f"  OOS R2 from knerr block (4 feats)            = {single_oos(['knerr_min','knerr_wmean','knerr_spread','knerr_nforms']):+.4f}")
print(f"  OOS R2 from max_absdrift + extrap block      = {single_oos(['max_absdrift_pred']+dist_feats):+.4f}")
# residualize max_absdrift on all dist feats, see if residual still predicts rmse_fin OOS
from numpy.linalg import lstsq
D=np.column_stack([w[f].values.astype(float) for f in dist_feats]+[np.ones(len(w))])
coef,_,_,_=lstsq(D, mad, rcond=None)
mad_resid=mad-D@coef
# OOS using ONLY the residual as single feature
Xr=mad_resid.reshape(-1,1)
folds_r=list(GroupKFold(5).split(Xr,groups=groups))
pr=np.full(len(y),np.nan)
for tr,te in folds_r:
    m=gbr(); m.fit(Xr[tr],y[tr]); pr[te]=m.predict(Xr[te])
print(f"  OOS R2 from max_absdrift RESIDUAL (dist removed) = {r2_score(y,pr):+.4f}")
print(f"  corr(mad_resid, rmse_fin) spearman = {spearmanr(mad_resid,y).correlation:+.3f}")

# ---------- C. CONFOUND (iii): driven by a couple tw_groups? ----------
print("="*70); print("C. CONFOUND (iii): drop-top-group robustness of max_absdrift importance")
# Identify groups with highest mad; recompute permutation importance after dropping top-3 groups
gmean=w.groupby("tw_group")["max_absdrift_pred"].mean().sort_values(ascending=False)
print("  top groups by mean max_absdrift_pred:", list(gmean.head(3).index), "means", list(gmean.head(3).round(1)))
for ndrop in [1,3,5]:
    drop_g=set(gmean.head(ndrop).index)
    keep=~w["tw_group"].isin(drop_g).values
    Xk=X[keep]; yk=y[keep]; gk=groups[keep]
    folds_k=list(GroupKFold(5).split(Xk,groups=gk))
    bp=oos_pred(Xk,yk,folds_k); br=r2_score(yk,bp)
    # permutation imp for the 4 key feats on this subset
    sub_imp={}
    for col in ["max_absdrift_pred","knerr_wmean","frac_extrap"]:
        j=LEAK.index(col); drops=[]
        for rep in range(NREP):
            pred=np.full(len(yk),np.nan)
            for tr,te in folds_k:
                m=gbr(); m.fit(Xk[tr],yk[tr])
                Xte=Xk[te].copy(); rs=np.random.RandomState(rep)
                Xte[:,j]=Xte[rs.permutation(len(te)),j]; pred[te]=m.predict(Xte)
            drops.append(br-r2_score(yk,pred))
        sub_imp[col]=np.mean(drops)
    print(f"  drop top-{ndrop} groups (n={keep.sum()}): baseR2={br:+.4f}  "
          f"mad={sub_imp['max_absdrift_pred']:+.4f} knerr_wmean={sub_imp['knerr_wmean']:+.4f} "
          f"frac_extrap={sub_imp['frac_extrap']:+.4f}")

# ---------- D. CONFOUND (ii): does max_absdrift correlate with ORACLE more than knerr? ----------
print("="*70); print("D. Sanity: feature corr with ORACLE rmse_fin & rmse_flat (mechanism, not leakage)")
for col in ["max_absdrift_pred","knerr_wmean","knerr_min","frac_extrap","mean_drift_pred","dip_pred"]:
    v=w[col].values.astype(float)
    print(f"  {col:20s}  Sp(.,rmse_fin)={spearmanr(v,y).correlation:+.3f}  "
          f"Sp(.,rmse_flat)={spearmanr(v,w['rmse_flat'].values).correlation:+.3f}  "
          f"Sp(.,frac_extrap)={spearmanr(v,w['frac_extrap'].values).correlation:+.3f}")

# ---------- FIGURE ----------
fig,ax=plt.subplots(1,3,figsize=(16,5))
ks=["max_absdrift_pred","knerr_wmean","knerr_min","frac_extrap","mean_drift_pred","dip_pred"]
vals=[imp[k][0] for k in ks]; errs=[imp[k][1] for k in ks]
ax[0].barh(ks[::-1],vals[::-1],xerr=errs[::-1],color="C0")
ax[0].axvline(0,color='k',lw=.6); ax[0].set_title(f"OOS perm importance (rmse_fin)\nbase R2={base_r2:.3f}")
ax[0].set_xlabel("deltaR2")
ax[1].scatter(mad,w["frac_extrap"],s=8,alpha=.4)
ax[1].set_xlabel("max_absdrift_pred"); ax[1].set_ylabel("frac_extrap")
ax[1].set_title(f"confound check Sp={spearmanr(mad,w['frac_extrap']).correlation:+.2f}")
ax[2].scatter(mad,y,s=8,alpha=.4); ax[2].set_xlabel("max_absdrift_pred"); ax[2].set_ylabel("rmse_fin(ORACLE)")
ax[2].set_title(f"mad vs rmse_fin Sp={spearmanr(mad,y).correlation:+.2f}")
plt.tight_layout(); plt.savefig("EXP/exp105/verify_claim_maxdrift.png",dpi=110)
print("\nsaved EXP/exp105/verify_claim_maxdrift.png")
