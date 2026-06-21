import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

w = pd.read_pickle('EXP/exp105/exp105_well.pkl')

LEAKFREE = ['knerr_min','knerr_wmean','knerr_spread','knerr_nforms','frac_extrap',
 'mean_h','max_h','p90_h','h_start','h_end','md_cross0','dip_pred','max_absdrift_pred',
 'mean_drift_pred','nbR','align','nbdist_mean','nb_maxgap_deg','nb_area_log','nb_spread',
 'reach_ratio','n_eval','md_len','well_len','n_known','md_known_len','anchor_tvt',
 'z_range_eval','gr_tw_rmse_known','gr_tw_corr_known','gr_tw_cov','group_size']
TARGET = 'rmse_fin'

interior = w[w['frac_extrap']<0.1].copy()
extrap   = w[w['frac_extrap']>0.3].copy()
print(f"INTERIOR n={len(interior)}  EXTRAP n={len(extrap)}")
print(f"INTERIOR rmse_fin: mean={interior[TARGET].mean():.2f} median={interior[TARGET].median():.2f} std={interior[TARGET].std():.2f}")
print(f"EXTRAP   rmse_fin: mean={extrap[TARGET].mean():.2f} median={extrap[TARGET].median():.2f} std={extrap[TARGET].std():.2f}")
print(f"INTERIOR top5% SSE share, EXTRAP tail check below")

# ---- shuffle GroupKFold helper (different from analyst: shuffle groups by seed) ----
def shuffled_groupkfold(df, seed, n_splits=5):
    """Assign each group to a fold via shuffle (analyst used default GroupKFold = deterministic).
       Returns list of (train_idx, test_idx)."""
    rng = np.random.RandomState(seed)
    groups = df['tw_group'].values
    uniq = np.array(sorted(df['tw_group'].unique()))
    rng.shuffle(uniq)
    fold_of_group = {g: i % n_splits for i, g in enumerate(uniq)}
    fold = np.array([fold_of_group[g] for g in groups])
    folds = []
    for k in range(n_splits):
        te = np.where(fold == k)[0]
        tr = np.where(fold != k)[0]
        if len(te) > 0 and len(tr) > 0:
            folds.append((tr, te))
    return folds

def oos_r2(df, feats, target, model_fn, folds):
    X = df[feats].fillna(df[feats].median()).values
    y = df[target].values
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        m = model_fn()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    mask = ~np.isnan(oof)
    # baseline = predict-the-mean (computed per-fold train mean, honest)
    oof_base = np.full(len(y), np.nan)
    for tr, te in folds:
        oof_base[te] = y[tr].mean()
    ss_res = np.sum((y[mask]-oof[mask])**2)
    ss_base = np.sum((y[mask]-oof_base[mask])**2)
    r2_vs_foldmean = 1 - ss_res/ss_base
    # also vs global mean (analyst style)
    ss_tot = np.sum((y[mask]-y[mask].mean())**2)
    r2_vs_globalmean = 1 - ss_res/ss_tot
    return r2_vs_foldmean, r2_vs_globalmean

models = {
    'HGB_d3': lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, random_state=0),
    'RF':     lambda: RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=0, n_jobs=4),
}

print("\n"+"="*70)
print("MULTI-SEED, MULTI-MODEL OOS R2 (vs PER-FOLD-MEAN baseline | vs global mean)")
print("="*70)
summary = {}
for regime_name, sub in [('INTERIOR',interior),('EXTRAP',extrap)]:
    feats = [f for f in LEAKFREE if sub[f].std()>1e-9]
    for mname, mfn in models.items():
        foldmean_list=[]; globalmean_list=[]
        for seed in [0,1,2,3,4,5,6,7]:
            folds = shuffled_groupkfold(sub, seed, n_splits=5)
            r2f, r2g = oos_r2(sub, feats, TARGET, mfn, folds)
            foldmean_list.append(r2f); globalmean_list.append(r2g)
        fm = np.array(foldmean_list); gm = np.array(globalmean_list)
        summary[(regime_name,mname)] = (fm, gm)
        print(f"{regime_name:9s} {mname:8s}  vsFoldMean R2: mean={fm.mean():+.3f} std={fm.std():.3f} range=[{fm.min():+.3f},{fm.max():+.3f}]"
              f"   | vsGlobalMean: mean={gm.mean():+.3f} range=[{gm.min():+.3f},{gm.max():+.3f}]")

# ---- Replicate analyst's exact setup (deterministic GroupKFold, global-mean R2) ----
print("\n"+"="*70)
print("REPLICATE ANALYST (deterministic GroupKFold default, vs GLOBAL mean)")
print("="*70)
def analyst_r2(sub):
    feats=[f for f in LEAKFREE if sub[f].std()>1e-9]
    X = sub[feats].fillna(sub[feats].median()).values
    y = sub[TARGET].values
    g = sub['tw_group'].values
    gkf = GroupKFold(n_splits=5)
    oof=np.zeros(len(y))
    for tr,te in gkf.split(X,y,g):
        m=HistGradientBoostingRegressor(max_depth=3,max_iter=200,learning_rate=0.05,random_state=0)
        m.fit(X[tr],y[tr]); oof[te]=m.predict(X[te])
    ss_res=np.sum((y-oof)**2); ss_tot=np.sum((y-y.mean())**2)
    return 1-ss_res/ss_tot
print(f"INTERIOR analyst-style R2 = {analyst_r2(interior):+.3f}  (analyst reported +0.116)")
print(f"EXTRAP   analyst-style R2 = {analyst_r2(extrap):+.3f}   (analyst reported -0.100)")

# ---- Robust median-style metric: OOS Spearman corr pred vs truth (less tail-sensitive) ----
from scipy.stats import spearmanr
print("\n"+"="*70)
print("OOS rank-correlation (Spearman pred vs truth), HGB, 8 seeds")
print("="*70)
for regime_name, sub in [('INTERIOR',interior),('EXTRAP',extrap)]:
    feats=[f for f in LEAKFREE if sub[f].std()>1e-9]
    X=sub[feats].fillna(sub[feats].median()).values; y=sub[TARGET].values
    rhos=[]
    for seed in [0,1,2,3,4,5,6,7]:
        folds=shuffled_groupkfold(sub,seed,5)
        oof=np.full(len(y),np.nan)
        for tr,te in folds:
            m=models['HGB_d3'](); m.fit(X[tr],y[tr]); oof[te]=m.predict(X[te])
        mask=~np.isnan(oof)
        rhos.append(spearmanr(oof[mask],y[mask]).correlation)
    rhos=np.array(rhos)
    print(f"{regime_name:9s} OOS Spearman: mean={rhos.mean():+.3f} std={rhos.std():.3f} range=[{rhos.min():+.3f},{rhos.max():+.3f}]")

# ---- knerr_min single-feature OOS rank corr (no model, pure leak-free signal) ----
print("\n"+"="*70)
print("Single leak-free feature OOS rank corr with rmse_fin (no model fit; full robustness)")
print("="*70)
for regime_name, sub in [('INTERIOR',interior),('EXTRAP',extrap)]:
    for f in ['knerr_min','knerr_wmean','gr_tw_rmse_known','frac_extrap','reach_ratio']:
        rho = spearmanr(sub[f], sub[TARGET], nan_policy='omit').correlation
        print(f"  {regime_name:9s} {f:20s} rho={rho:+.3f}")

# ============ FIGURE ============
fig,axs=plt.subplots(1,2,figsize=(13,5))
ax=axs[0]
labels=[]; ints=[]; exts=[]
for mname in models:
    labels.append(mname)
    ints.append(summary[('INTERIOR',mname)][0].mean())
    exts.append(summary[('EXTRAP',mname)][0].mean())
x=np.arange(len(labels))
ax.bar(x-0.2,ints,0.4,label='INTERIOR',color='C0')
ax.bar(x+0.2,exts,0.4,label='EXTRAP',color='C1')
# error bars = seed std
for i,mname in enumerate(models):
    ax.errorbar(i-0.2,summary[('INTERIOR',mname)][0].mean(),yerr=summary[('INTERIOR',mname)][0].std(),fmt='none',ecolor='k',capsize=4)
    ax.errorbar(i+0.2,summary[('EXTRAP',mname)][0].mean(),yerr=summary[('EXTRAP',mname)][0].std(),fmt='none',ecolor='k',capsize=4)
ax.axhline(0,color='k',ls=':')
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel('OOS R2 (vs per-fold mean)')
ax.set_title('OOS R2: INTERIOR vs EXTRAP\n(8 shuffled GroupKFold seeds, mean±std)')
ax.legend()

ax=axs[1]
fm_int=summary[('INTERIOR','HGB_d3')][1]
fm_ext=summary[('EXTRAP','HGB_d3')][1]
ax.boxplot([fm_int,fm_ext],labels=['INTERIOR','EXTRAP'])
ax.axhline(0,color='k',ls=':')
ax.axhline(0.116,color='C0',ls='--',alpha=0.6,label='analyst INT +0.116')
ax.axhline(-0.100,color='C1',ls='--',alpha=0.6,label='analyst EXT -0.100')
ax.set_ylabel('OOS R2 (vs global mean, HGB_d3)')
ax.set_title('OOS R2 across 8 fold-seeds (vs global mean)')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('EXP/exp105/verify_extrap_unpredictable.png',dpi=110)
print("\nsaved EXP/exp105/verify_extrap_unpredictable.png")
