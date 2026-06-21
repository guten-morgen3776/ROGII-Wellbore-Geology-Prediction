import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from scipy.stats import spearmanr, pearsonr

df = pd.read_pickle('EXP/exp105/exp105_well.pkl').copy()

q1, q2 = df['rmse_fin'].quantile([1/3, 2/3])
print(f"tercile cuts q1={q1:.3f} q2={q2:.3f} (analyst said 5.04 / 9.23)")

def bucket(r):
    if r > 20: return 'cat'
    if r <= q1: return 'good'
    if r <= q2: return 'mid'
    return 'bad'
df['bk'] = df['rmse_fin'].apply(bucket)

print("\n-- mean *_frac by bucket (good/mid/bad/cat) --")
for b in ['good','mid','bad','cat']:
    s = df[df.bk==b]
    print(f"{b:4s} n={len(s):3d}  level={s.level_frac.mean():.3f} drift={s.drift_frac.mean():.3f} scatter={s.scatter_frac.mean():.3f}")

print("\n-- spearman( *_frac , rmse_fin ) over all 773 (mechanism, both oracle) --")
for c in ['level_frac','drift_frac','scatter_frac']:
    rho,p = spearmanr(df[c], df['rmse_fin'])
    print(f"{c:13s} rho={rho:+.3f} p={p:.2e}")

mse = df['rmse_fin']**2
level_ft2 = mse*df.level_frac; drift_ft2=mse*df.drift_frac; scat_ft2=mse*df.scatter_frac
print("\n-- absolute component RMSE (sqrt mean ft^2) by bucket --")
for b in ['good','mid','bad','cat']:
    idx = df.bk==b
    print(f"{b:4s} level={np.sqrt(level_ft2[idx].mean()):6.2f} drift={np.sqrt(drift_ft2[idx].mean()):6.2f} scatter={np.sqrt(scat_ft2[idx].mean()):6.2f}")

print("\n-- LENS(i): partial spearman level_frac~rmse_fin controlling distance/extrap --")
def partial_spearman(a,b,controls):
    A = pd.Series(a).rank().values; B = pd.Series(b).rank().values
    C = np.column_stack([pd.Series(df[c]).rank().values for c in controls])
    C = np.column_stack([np.ones(len(A)), C])
    ra = A - C@np.linalg.lstsq(C,A,rcond=None)[0]
    rb = B - C@np.linalg.lstsq(C,B,rcond=None)[0]
    return pearsonr(ra,rb)
for ctrl in [['frac_extrap'],['mean_h'],['frac_extrap','mean_h','max_h','nbdist_mean']]:
    rho,p = partial_spearman(df.level_frac.values, df.rmse_fin.values, ctrl)
    print(f"  control={ctrl}: partial rho={rho:+.3f} p={p:.2e}")

print("\n-- LENS(ii): drop top-3 SSE tw_groups, recompute bucket level_frac --")
df['sse'] = mse*df['n_eval']
gsse = df.groupby('tw_group')['sse'].sum().sort_values(ascending=False)
top3 = gsse.head(3).index.tolist()
sub = df[~df.tw_group.isin(top3)]
print(f"  dropped groups {top3} ({(df.tw_group.isin(top3)).sum()} wells, {gsse.head(3).sum()/df.sse.sum()*100:.1f}% of SSE)")
for b in ['good','mid','bad','cat']:
    s = sub[sub.bk==b]
    if len(s): print(f"  {b:4s} n={len(s):3d} level={s.level_frac.mean():.3f} scatter={s.scatter_frac.mean():.3f}")

from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
leakfree = ['knerr_min','knerr_wmean','knerr_spread','knerr_nforms','frac_extrap','mean_h','max_h',
 'p90_h','h_start','h_end','md_cross0','dip_pred','max_absdrift_pred','mean_drift_pred','nbR','align',
 'nbdist_mean','nb_maxgap_deg','nb_area_log','nb_spread','reach_ratio','n_eval','md_len','well_len',
 'n_known','md_known_len','anchor_tvt','z_range_eval','gr_tw_rmse_known','gr_tw_corr_known','gr_tw_cov','group_size']
X = df[leakfree].values
gkf = GroupKFold(n_splits=5); groups = df['tw_group'].values

def oos_r2(y):
    pred = np.zeros(len(y))
    for tr,te in gkf.split(X,y,groups):
        m = HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_depth=3,random_state=0)
        m.fit(X[tr],y[tr]); pred[te]=m.predict(X[te])
    return 1-((y-pred)**2).sum()/((y-y.mean())**2).sum()

print("\n-- LENS/OOS: leak-free GBDT predicting level_frac, GroupKFold(tw_group) --")
print(f"  OOS R2(level_frac) = {oos_r2(df.level_frac.values):+.3f}  (vs predict-mean baseline 0)")

ybad = ((df.bk=='bad')|(df.bk=='cat')).astype(int).values
predp=np.zeros(len(ybad))
for tr,te in gkf.split(X,ybad,groups):
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_depth=3,random_state=0)
    m.fit(X[tr],ybad[tr]); predp[te]=m.predict_proba(X[te])[:,1]
print(f"  OOS AUC(bad-well classification) leak-free = {roc_auc_score(ybad,predp):.3f}")
print(f"\n  in-sample spearman(level_frac, bad-indicator) = {spearmanr(df.level_frac, ybad)[0]:+.3f}")

fig,axs=plt.subplots(1,2,figsize=(12,4.5))
bks=['good','mid','bad','cat']; x=np.arange(4)
lv=[df[df.bk==b].level_frac.mean() for b in bks]; dr=[df[df.bk==b].drift_frac.mean() for b in bks]; sc=[df[df.bk==b].scatter_frac.mean() for b in bks]
axs[0].plot(x,lv,'o-',label='level'); axs[0].plot(x,dr,'s-',label='drift'); axs[0].plot(x,sc,'^-',label='scatter')
axs[0].set_xticks(x); axs[0].set_xticklabels(bks); axs[0].legend(); axs[0].set_title('MSE分率 vs rmse_fin階層'); axs[0].set_ylabel('mean frac')
absl=[np.sqrt((mse*df.level_frac)[df.bk==b].mean()) for b in bks]; abss=[np.sqrt((mse*df.scatter_frac)[df.bk==b].mean()) for b in bks]; absd=[np.sqrt((mse*df.drift_frac)[df.bk==b].mean()) for b in bks]
axs[1].plot(x,absl,'o-',label='level'); axs[1].plot(x,absd,'s-',label='drift'); axs[1].plot(x,abss,'^-',label='scatter')
axs[1].set_xticks(x); axs[1].set_xticklabels(bks); axs[1].legend(); axs[1].set_title('絶対成分RMSE (ft)'); axs[1].set_ylabel('ft')
plt.tight_layout(); plt.savefig('EXP/exp105/verify_level_claim.png',dpi=110); print("\nsaved fig")
