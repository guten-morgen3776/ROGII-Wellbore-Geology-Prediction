import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr, pearsonr

np.random.seed(0)
w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
w['absdip'] = w['dip_pred'].abs()

# ---- PART 2 reproduction: EXTRAP regime, bottom vs top tercile rmse_fin ----
ex = w[w['frac_extrap'] > 0.3].copy()
print("n extrap wells:", len(ex))
q1, q2 = ex['rmse_fin'].quantile([1/3, 2/3])
good = ex['rmse_fin'] <= q1   # low rmse = good
bad  = ex['rmse_fin'] >= q2
sub = ex[good | bad].copy()
sub['is_bad'] = (sub['rmse_fin'] >= q2).astype(int)
print("good n:", good.sum(), "bad n:", bad.sum(), "tercile sub n:", len(sub))

LEAKFREE = ['knerr_min','knerr_wmean','knerr_spread','knerr_nforms',
            'frac_extrap','mean_h','max_h','p90_h','h_start','h_end','md_cross0',
            'dip_pred','max_absdrift_pred','mean_drift_pred','absdip',
            'nbR','align','nbdist_mean','nb_maxgap_deg','nb_area_log','nb_spread',
            'reach_ratio','n_eval','md_len','well_len','n_known','md_known_len',
            'anchor_tvt','z_range_eval','gr_tw_rmse_known','gr_tw_corr_known',
            'gr_tw_cov','group_size']

def mag_auc(feat, y):
    a = roc_auc_score(y, feat)
    return max(a, 1-a)

print("\n--- Single-feature magnitude AUC (good=0 / bad=1), reproduce analyst ---")
for f in ['max_absdrift_pred','absdip','dip_pred','knerr_min','knerr_wmean',
          'reach_ratio','nb_maxgap_deg','mean_drift_pred','frac_extrap','mean_h','max_h']:
    print(f"  {f:18s} AUC={mag_auc(sub[f].values, sub['is_bad'].values):.3f}")

# ============ LENS = CONFOUND ============
# Hypothesis (i): dip/drift_pred is secretly correlated with extrapolation/distance,
# so a geometry effect is mislabeled as "structural change".
print("\n--- (i) Is max_absdrift_pred / absdip correlated with distance/extrap features? ---")
for g in ['max_absdrift_pred','absdip']:
    for d in ['frac_extrap','mean_h','max_h','p90_h','md_len','reach_ratio','nbdist_mean','nb_maxgap_deg']:
        r,_ = spearmanr(ex[g], ex[d])
        print(f"  spearman({g:18s},{d:14s})={r:+.3f}")

# Hypothesis (ii) check: are dip_pred/drift_pred derived purely from leak-free geometry?
# Mechanism: UK predicted drift IS the structural change of the kriged surface over the eval span.
# Drift naturally scales with how far you extrapolate. So check partial: control distance.
print("\n--- Partial: does drift add over distance? (point-biserial style on tercile sub) ---")
from numpy.linalg import lstsq
def resid(yfeat, ctrl_cols):
    X = np.column_stack([np.ones(len(sub))] + [sub[c].values for c in ctrl_cols])
    b,_,_,_ = lstsq(X, sub[yfeat].values, rcond=None)
    return sub[yfeat].values - X@b
ctrl = ['frac_extrap','mean_h','md_len']
for g in ['max_absdrift_pred','absdip','knerr_min']:
    rg = resid(g, ctrl)
    auc = mag_auc(rg, sub['is_bad'].values)
    print(f"  {g:18s} AUC after residualizing on {ctrl}: {auc:.3f}")

# ============ NON-NEGOTIABLE: OUT-OF-SAMPLE GroupKFold ============
# AUC on a tercile split is in-sample-ish (selected on rmse_fin). The real test:
# OOS prediction of rmse_fin from each feature group, GroupKFold on tw_group, in EXTRAP regime.
print("\n=== OOS GroupKFold (extrap regime, n=%d), target=rmse_fin ===" % len(ex))
y = ex['rmse_fin'].values
groups = ex['tw_group'].values
gkf = GroupKFold(n_splits=5)

def oos_r2(cols):
    oof = np.full(len(ex), np.nan)
    Xall = ex[cols].values
    for tr, te in gkf.split(Xall, y, groups):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                          max_depth=3, random_state=0)
        m.fit(Xall[tr], y[tr])
        oof[te] = m.predict(Xall[te])
    ss_res = np.sum((y-oof)**2)
    ss_tot = np.sum((y-y.mean())**2)
    return 1 - ss_res/ss_tot

dip_feats   = ['dip_pred','max_absdrift_pred','mean_drift_pred','absdip']
trust_feats = ['knerr_min','knerr_wmean','knerr_spread','knerr_nforms']
hull_feats  = ['mean_h','max_h','p90_h','h_start','h_end','md_cross0','frac_extrap',
               'reach_ratio','nbR','align','nbdist_mean','nb_maxgap_deg','nb_area_log','nb_spread']

print(f"  baseline (predict mean) R2 = 0.000")
print(f"  DIP group OOS R2   = {oos_r2(dip_feats):.4f}")
print(f"  TRUST group OOS R2 = {oos_r2(trust_feats):.4f}")
print(f"  HULL group OOS R2  = {oos_r2(hull_feats):.4f}")
print(f"  ALL leakfree OOS R2= {oos_r2(LEAKFREE):.4f}")

# Single-feature OOS R2 (1 feature HGB is overkill; use OOS spearman of feature vs y via CV-free is fine,
# but to be fair do OOS: fit isotonic-ish via simple linear in CV)
print("\n--- Single-feature OOS R2 (linear, GroupKFold) ---")
def oos_r2_lin(col):
    oof = np.full(len(ex), np.nan)
    x = ex[col].values
    for tr, te in gkf.split(x, y, groups):
        b = np.polyfit(x[tr], y[tr], 1)
        oof[te] = np.polyval(b, x[te])
    ss_res = np.sum((y-oof)**2); ss_tot=np.sum((y-y.mean())**2)
    return 1-ss_res/ss_tot
for f in ['max_absdrift_pred','absdip','dip_pred','knerr_min','knerr_wmean',
          'reach_ratio','nb_maxgap_deg','frac_extrap']:
    print(f"  {f:18s} OOS R2={oos_r2_lin(f):+.4f}")

# ============ (iii) regression-to-mean / driven by a couple groups? ============
# Drop the groups containing the worst wells, re-check AUC of dip vs knerr.
print("\n--- (iii) Drop top-3 groups by mean rmse_fin (extrap), recompute tercile AUC ---")
gmean = ex.groupby('tw_group')['rmse_fin'].mean().sort_values(ascending=False)
drop = gmean.head(3).index.tolist()
print("  dropped groups:", drop)
ex2 = ex[~ex['tw_group'].isin(drop)].copy()
q1b,q2b = ex2['rmse_fin'].quantile([1/3,2/3])
sub2 = ex2[(ex2['rmse_fin']<=q1b)|(ex2['rmse_fin']>=q2b)].copy()
sub2['is_bad']=(sub2['rmse_fin']>=q2b).astype(int)
print("  sub2 n:", len(sub2))
for f in ['max_absdrift_pred','absdip','knerr_min','knerr_wmean','reach_ratio','nb_maxgap_deg']:
    print(f"  {f:18s} AUC={mag_auc(sub2[f].values, sub2['is_bad'].values):.3f}")

# ---- figure ----
fig,ax=plt.subplots(1,2,figsize=(12,4.5))
feats_p=['max_absdrift_pred','absdip','knerr_min','knerr_wmean','reach_ratio','nb_maxgap_deg']
aucs=[mag_auc(sub[f].values,sub['is_bad'].values) for f in feats_p]
aucs2=[mag_auc(sub2[f].values,sub2['is_bad'].values) for f in feats_p]
xx=np.arange(len(feats_p))
ax[0].bar(xx-0.2,aucs,0.4,label='全extrap井')
ax[0].bar(xx+0.2,aucs2,0.4,label='top3群除外')
ax[0].set_xticks(xx); ax[0].set_xticklabels(feats_p,rotation=40,ha='right')
ax[0].axhline(0.5,ls='--',c='gray'); ax[0].set_ylabel('magnitude AUC')
ax[0].set_title('tercile AUC (good vs bad, extrap regime)'); ax[0].legend()
grp=['DIP','TRUST','HULL','ALL']
r2s=[oos_r2(dip_feats),oos_r2(trust_feats),oos_r2(hull_feats),oos_r2(LEAKFREE)]
ax[1].bar(grp,r2s,color=['C0','C1','C2','C3'])
ax[1].axhline(0,ls='--',c='gray'); ax[1].set_ylabel('OOS R2 (GroupKFold)')
ax[1].set_title('真のOOSでのrmse_fin予測力 (extrap regime)')
for i,v in enumerate(r2s): ax[1].text(i,v,f'{v:.3f}',ha='center',va='bottom' if v>=0 else 'top')
plt.tight_layout()
plt.savefig('EXP/exp105/verify_dip_vs_trust.png',dpi=110)
print("\nsaved fig")
