import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

np.random.seed(0)
w = pd.read_pickle('EXP/exp105/exp105_well.pkl')

LEAKFREE = ['knerr_min','knerr_wmean','knerr_spread','knerr_nforms','frac_extrap',
 'mean_h','max_h','p90_h','h_start','h_end','md_cross0','dip_pred','max_absdrift_pred',
 'mean_drift_pred','nbR','align','nbdist_mean','nb_maxgap_deg','nb_area_log','nb_spread',
 'reach_ratio','n_eval','md_len','well_len','n_known','md_known_len','anchor_tvt',
 'z_range_eval','gr_tw_rmse_known','gr_tw_corr_known','gr_tw_cov','group_size']
ORACLE = ['rmse_raw','rmse_fin','rmse_flat','err_bias','err_trend','err_scatter',
 'err_lin_r2','level_frac','drift_frac','scatter_frac']
TARGET='rmse_fin'

def oos_r2(df, feats, target=TARGET, depth=3, seed=0):
    X=df[feats].fillna(df[feats].median()).values
    y=df[target].values; g=df['tw_group'].values
    ns=min(5, df['tw_group'].nunique())
    gkf=GroupKFold(n_splits=ns); oof=np.full(len(y),np.nan)
    for tr,te in gkf.split(X,y,g):
        m=HistGradientBoostingRegressor(max_depth=depth,max_iter=200,
            learning_rate=0.05,random_state=seed)
        m.fit(X[tr],y[tr]); oof[te]=m.predict(X[te])
    ss_res=np.sum((y-oof)**2); ss_tot=np.sum((y-y.mean())**2)
    return 1-ss_res/ss_tot, oof

interior = w[w.frac_extrap<0.1].copy()
extrap   = w[w.frac_extrap>0.3].copy()
print(f"INTERIOR n={len(interior)}  EXTRAP n={len(extrap)}")

# ---------- STEP 0: reproduce analyst baseline ----------
print("\n=== STEP 0: reproduce baseline (target rmse_fin, all leak-free) ===")
feats=[f for f in LEAKFREE if w[f].std()>1e-9]
r2_int,_=oos_r2(interior,feats); r2_ext,_=oos_r2(extrap,feats)
print(f"INTERIOR OOS R2 = {r2_int:+.3f}")
print(f"EXTRAP   OOS R2 = {r2_ext:+.3f}")

# robustness to seeds
print("\n--- seed sensitivity ---")
for s in range(5):
    ri,_=oos_r2(interior,feats,seed=s); re,_=oos_r2(extrap,feats,seed=s)
    print(f"  seed {s}: INTERIOR {ri:+.3f}  EXTRAP {re:+.3f}")

# ---------- LENS (i): is the EXTRAP target just noisier (variance)? ----------
print("\n=== LENS i: target variance / difficulty of each regime ===")
print(f"INTERIOR rmse_fin std={interior.rmse_fin.std():.2f} mean={interior.rmse_fin.mean():.2f} cv={interior.rmse_fin.std()/interior.rmse_fin.mean():.2f}")
print(f"EXTRAP   rmse_fin std={extrap.rmse_fin.std():.2f} mean={extrap.rmse_fin.mean():.2f} cv={extrap.rmse_fin.std()/extrap.rmse_fin.mean():.2f}")

# ---------- LENS (ii): does an ORACLE leak help? sanity check it's NOT in feats ----------
print("\n=== LENS ii: confirm no oracle in feats (should be empty) ===")
print("oracle in feats:", [f for f in feats if f in ORACLE])

# ---------- LENS (iii): is the gap driven by a couple groups? jackknife drop-top-group ----------
print("\n=== LENS iii: drop-most-influential-group jackknife (EXTRAP & INTERIOR) ===")
def drop_group_jack(df):
    base,_=oos_r2(df,feats)
    rows=[]
    for grp,cnt in df.tw_group.value_counts().items():
        if cnt<2: continue
        sub=df[df.tw_group!=grp]
        if sub.tw_group.nunique()<5: continue
        r,_=oos_r2(sub,feats)
        rows.append((grp,cnt,r-base))
    rows.sort(key=lambda x:abs(x[2]),reverse=True)
    return base,rows
for name,df in [('EXTRAP',extrap),('INTERIOR',interior)]:
    base,rows=drop_group_jack(df)
    print(f" {name} base R2={base:+.3f}; top groups by |dR2| when dropped:")
    for grp,cnt,d in rows[:5]:
        print(f"   drop grp {grp} (n={cnt}): dR2={d:+.3f}")

# ---------- LENS (i') the REAL confound test: stratify by difficulty ----------
# Hypothesis: EXTRAP unpredictability is just because EXTRAP wells happen to be
# in a low-variance-of-signal regime, OR interior 'predictability' is regression-to-mean.
# Match the two regimes on rmse_flat distribution? rmse_flat is ORACLE so we cannot
# use it as feature, but we CAN use it to test whether the difficulty composition differs.
print("\n=== LENS i': difficulty composition (rmse_flat = how much well wanders) ===")
print(f"INTERIOR rmse_flat med={interior.rmse_flat.median():.2f}  q90={interior.rmse_flat.quantile(.9):.2f}")
print(f"EXTRAP   rmse_flat med={extrap.rmse_flat.median():.2f}  q90={extrap.rmse_flat.quantile(.9):.2f}")

# ---------- CRUCIAL: does INTERIOR predictability survive matching tail fraction? ----------
# The headline number could be tail-driven: a few easy interior wells inflate R2.
# Test: compute OOS R2 on INTERIOR after removing its worst-5% wells (the tail that
# drives SSE) -> if R2 collapses, interior 'predictability' was tail catching.
print("\n=== LENS: trim tails, is predictability robust? ===")
def trim_oos(df,q=0.95):
    cut=df.rmse_fin.quantile(q)
    sub=df[df.rmse_fin<=cut]
    r,_=oos_r2(sub,feats); return r,len(sub)
for name,df in [('INTERIOR',interior),('EXTRAP',extrap)]:
    r,n=trim_oos(df)
    print(f" {name} trim worst5% -> OOS R2={r:+.3f} (n={n})")

# ---------- key candidate confound features only ----------
print("\n=== single-feature OOS R2 for key candidate predictors per regime ===")
cand=['knerr_min','knerr_wmean','gr_tw_rmse_known','frac_extrap','max_h','reach_ratio','nb_maxgap_deg']
for name,df in [('INTERIOR',interior),('EXTRAP',extrap)]:
    print(f" {name}:")
    for f in cand:
        r,_=oos_r2(df,[f])
        print(f"   {f:20s} OOS R2={r:+.3f}")

# ---------- figure ----------
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
labels=['INTERIOR\n(frac<0.1)','EXTRAP\n(frac>0.3)']
seedmat=np.array([[oos_r2(interior,feats,seed=s)[0],oos_r2(extrap,feats,seed=s)[0]] for s in range(5)])
axs[0].bar([0,1],[seedmat[:,0].mean(),seedmat[:,1].mean()],
           yerr=[seedmat[:,0].std(),seedmat[:,1].std()],capsize=6,color=['#3a7','#c44'])
axs[0].axhline(0,color='k',lw=.8); axs[0].set_xticks([0,1]); axs[0].set_xticklabels(labels)
axs[0].set_ylabel('OOS GroupKFold R2'); axs[0].set_title('予測可能性 (rmse_fin, 5seed)')
axs[1].hist(interior.rmse_fin,bins=40,alpha=.5,density=True,label='INTERIOR',color='#3a7')
axs[1].hist(extrap.rmse_fin,bins=40,alpha=.5,density=True,label='EXTRAP',color='#c44')
axs[1].set_xlabel('rmse_fin (ft)'); axs[1].set_title('per-well RMSE 分布'); axs[1].legend()
axs[1].set_xlim(0,60)
plt.tight_layout(); plt.savefig('EXP/exp105/v_confound.png',dpi=110)
print("\nsaved EXP/exp105/v_confound.png")
