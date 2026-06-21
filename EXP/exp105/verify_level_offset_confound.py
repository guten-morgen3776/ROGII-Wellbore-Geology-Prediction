import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import r2_score, roc_auc_score

w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
N = len(w)
print(f'N wells = {N}')

# analyst derivation
level_mse = w['level_frac'].values * (w['rmse_fin'].values**2)
loA = np.sqrt(np.clip(level_mse,0,None)) * np.sign(w['err_bias'].values)

# independent: mean SIGNED err_fin per well from raw points
d = np.load('EXP/exp104/exp104_point.npz', allow_pickle=True)
dfp = pd.DataFrame({'wid':d['wid'],'ef':d['err_fin'].astype(np.float64)})
mean_signed = dfp.groupby('wid')['ef'].mean()
loB = mean_signed.reindex(w.index).values

print('\n=== SANITY: analyst err_bias vs independent mean_signed err_fin ===')
print('corr(err_bias, loB) =', round(np.corrcoef(w['err_bias'].values, loB)[0,1],5))
print('max abs diff =', round(np.nanmax(np.abs(w["err_bias"].values - loB)),4))

# CLAIM 1: symmetry
fp_bias = np.mean(w['err_bias'].values > 0)*100
fp_loB  = np.mean(loB > 0)*100
med_bias = np.median(w['err_bias'].values); med_loB = np.median(loB)
print('\n=== SIGN / SYMMETRY ===')
print(f'err_bias %positive={fp_bias:.1f}  median={med_bias:.3f}  mean={w["err_bias"].mean():.3f}')
print(f'loB(indep) %positive={fp_loB:.1f}  median={med_loB:.3f}  mean={np.mean(loB):.3f}')

# CLAIM 2: corr anchor
c_bias = np.corrcoef(w['err_bias'].values, w['anchor_tvt'].values)[0,1]
c_loB  = np.corrcoef(loB, w['anchor_tvt'].values)[0,1]
print('\n=== corr(level_off, anchor_tvt) ===')
print(f'corr(err_bias,anchor_tvt)={c_bias:.4f}   corr(loB,anchor_tvt)={c_loB:.4f}')

# CLAIM 3: fixed global constant
rms_raw  = np.sqrt(np.mean(loB**2))
rms_dec  = np.sqrt(np.mean((loB - np.mean(loB))**2))
print('\n=== fixed GLOBAL constant ===')
print(f'RMS loB = {rms_raw:.3f}   after subtract global mean = {rms_dec:.3f}  (improve {rms_raw-rms_dec:.4f} ft)')

# CLAIM 4: std by tercile
order = np.argsort(w['rmse_fin'].values)
ter = np.zeros(N,dtype=int)
ter[order[:N//3]] = 0; ter[order[N//3:2*N//3]] = 1; ter[order[2*N//3:]] = 2
print('\n=== signed level-offset std by rmse_fin tercile ===')
for t,name in [(0,'GOOD'),(1,'MID'),(2,'BAD')]:
    m = ter==t
    print(f'{name}: n={m.sum()}  std(loB)={np.std(loB[m]):.3f}  std(err_bias)={np.std(w["err_bias"].values[m]):.3f}  std(loA)={np.std(loA[m]):.3f}')
thr = np.quantile(w['rmse_fin'].values, 0.95); tail = w['rmse_fin'].values>=thr
print(f'worst-5% tail (n={tail.sum()}): std(loB)={np.std(loB[tail]):.3f}  std(err_bias)={np.std(w["err_bias"].values[tail]):.3f}')

# ===== LENS = CONFOUND: OOS sign predictability =====
leakfree = ['knerr_min','knerr_wmean','knerr_spread','knerr_nforms','frac_extrap',
            'mean_h','max_h','p90_h','h_start','h_end','md_cross0','dip_pred',
            'max_absdrift_pred','mean_drift_pred','nbR','align','nbdist_mean',
            'nb_maxgap_deg','nb_area_log','nb_spread','reach_ratio','n_eval','md_len',
            'well_len','n_known','md_known_len','anchor_tvt','z_range_eval',
            'gr_tw_rmse_known','gr_tw_corr_known','gr_tw_cov','group_size']
X = w[leakfree].values
groups = w['tw_group'].values
gkf = GroupKFold(n_splits=5)
y_b = w['err_bias'].values

y_sign = (y_b > 0).astype(int)
oof_p = np.zeros(N)
for tr,te in gkf.split(X,y_sign,groups):
    clf = HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,random_state=0)
    clf.fit(X[tr],y_sign[tr]); oof_p[te]=clf.predict_proba(X[te])[:,1]
auc_sign = roc_auc_score(y_sign,oof_p)
print('\n=== LENS CONFOUND: OOS predictability ===')
print(f'(C1) OOS AUC predicting SIGN(err_bias) = {auc_sign:.3f}  (0.5=unpredictable)')

oof = np.zeros(N)
for tr,te in gkf.split(X,y_b,groups):
    reg = HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,random_state=0)
    reg.fit(X[tr],y_b[tr]); oof[te]=reg.predict(X[te])
r2_bias = r2_score(y_b,oof)
rms_before = np.sqrt(np.mean(y_b**2)); rms_after=np.sqrt(np.mean((y_b-oof)**2))
print(f'(C2) OOS R2 predicting SIGNED err_bias = {r2_bias:.3f}  (<=0 => no per-well correction)')
print(f'     RMS err_bias before={rms_before:.2f}  after leak-free correction={rms_after:.2f}')

y_mag = np.abs(y_b); oofm=np.zeros(N)
for tr,te in gkf.split(X,y_mag,groups):
    reg = HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,random_state=0)
    reg.fit(X[tr],y_mag[tr]); oofm[te]=reg.predict(X[te])
r2_mag = r2_score(y_mag,oofm)
print(f'(C3) OOS R2 predicting |err_bias| (magnitude) = {r2_mag:.3f}')

print('\n(C4) std(err_bias) frac_extrap-tercile x rmse-tercile:')
fe_t = pd.qcut(w['frac_extrap'].rank(method='first'),3,labels=[0,1,2]).astype(int).values
for fe,fname in [(0,'lowFE'),(1,'midFE'),(2,'hiFE')]:
    cells=[]
    for t,tn in [(0,'GOOD'),(1,'MID'),(2,'BAD')]:
        m=(fe_t==fe)&(ter==t); cells.append(f'{tn}:{np.std(y_b[m]):.1f}(n{m.sum()})')
    print(f'   {fname}: '+'  '.join(cells))

print('\n(C5) corr of bias with leak-free features:')
for f in ['frac_extrap','knerr_wmean','mean_h','nbdist_mean','reach_ratio']:
    cs=np.corrcoef(y_b,w[f].values)[0,1]; cm=np.corrcoef(y_mag,w[f].values)[0,1]
    print(f'   {f}: corr(signed)={cs:.3f}  corr(|bias|)={cm:.3f}')

gsse = w.groupby('tw_group').apply(lambda s:(s['err_bias']**2).sum(),include_groups=False).sort_values(ascending=False)
top5=gsse.head(5).index
sub=w[~w['tw_group'].isin(top5)]
so=np.argsort(sub['rmse_fin'].values); ns=len(sub); st=np.zeros(ns,dtype=int)
st[so[:ns//3]]=0; st[so[ns//3:2*ns//3]]=1; st[so[2*ns//3:]]=2
ebs=sub['err_bias'].values
print('\n(C6) drop top-5 SSE groups -> std(err_bias) by tercile:')
for t,name in [(0,'GOOD'),(1,'MID'),(2,'BAD')]:
    print(f'   {name}: std={np.std(ebs[st==t]):.2f} (n{(st==t).sum()})')

fig,ax=plt.subplots(2,2,figsize=(12,9))
ax[0,0].hist(loB,bins=60,color='steelblue',edgecolor='k',alpha=.7)
ax[0,0].axvline(0,color='r',ls='--'); ax[0,0].axvline(np.mean(loB),color='g',ls=':')
ax[0,0].set_title(f'符号付きレベルオフセット loB %正={fp_loB:.0f} 中央値={med_loB:.2f}')
ax[0,0].set_xlabel('mean signed err_fin (ft)')
for t,name,c in [(0,'GOOD','g'),(1,'MID','orange'),(2,'BAD','r')]:
    m=ter==t
    ax[0,1].hist(y_b[m],bins=40,alpha=.5,color=c,label=f'{name} std={np.std(y_b[m]):.1f}')
ax[0,1].legend(); ax[0,1].set_title('tercile別 err_bias'); ax[0,1].set_xlabel('err_bias (ft)')
ax[1,0].scatter(w['anchor_tvt'].values,y_b,s=6,alpha=.4)
ax[1,0].set_title(f'corr(err_bias,anchor_tvt)={c_bias:.3f}')
ax[1,0].set_xlabel('anchor_tvt'); ax[1,0].set_ylabel('err_bias')
ax[1,1].scatter(oof_p,y_b,s=6,alpha=.4)
ax[1,1].set_title(f'OOS符号予測 AUC={auc_sign:.3f}  OOS R2(bias)={r2_bias:.3f}')
ax[1,1].set_xlabel('OOS P(err_bias>0)'); ax[1,1].set_ylabel('err_bias')
plt.tight_layout(); plt.savefig('EXP/exp105/verify_level_offset_confound.png',dpi=110)
print('\nsaved EXP/exp105/verify_level_offset_confound.png')
