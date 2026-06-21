import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import japanize_matplotlib

RNG = 42
df = pd.read_pickle('EXP/exp105/exp105_well.pkl')

ORACLE = {'rmse_raw','rmse_fin','rmse_flat','err_bias','err_trend','err_scatter',
          'err_lin_r2','level_frac','drift_frac','scatter_frac'}
META = {'tw_group','group_size'}  # group_size is leak-free per spec but keep separate? spec lists it as leak-free. include.
# leak-free predictors per spec (group_size IS leak-free)
LEAKFREE = [c for c in df.columns if c not in ORACLE and c != 'tw_group']

TARGET = 'rmse_fin'
y = df[TARGET].values
groups = df['tw_group'].values
X = df[LEAKFREE].copy()

print("== sanity ==")
print("n wells", len(df), "n leak-free feats", len(LEAKFREE))
print("ORACLE excluded from X:", sorted(set(df.columns)&ORACLE))
assert not (set(X.columns)&ORACLE), "ORACLE LEAKED INTO X!"
print("group_size in X (leak-free per spec):", 'group_size' in X.columns)

gkf = GroupKFold(n_splits=5)

def oos_eval(Xmat, add_group_prior=False):
    oof = np.full(len(df), np.nan)
    for tr, te in gkf.split(Xmat, y, groups):
        Xtr = Xmat.iloc[tr].copy(); Xte = Xmat.iloc[te].copy()
        if add_group_prior:
            # group prior from TRAIN only; held-out groups -> global train mean
            gp = pd.Series(y[tr]).groupby(groups[tr]).mean()
            gmean = y[tr].mean()
            Xtr = Xtr.assign(group_prior=[gp.get(g, gmean) for g in groups[tr]])
            Xte = Xte.assign(group_prior=[gp.get(g, gmean) for g in groups[te]])
        m = HistGradientBoostingRegressor(random_state=RNG)
        m.fit(Xtr, y[tr])
        oof[te] = m.predict(Xte)
    ybar = y.mean()
    ss_res = np.sum((y-oof)**2); ss_tot = np.sum((y-ybar)**2)
    r2 = 1 - ss_res/ss_tot
    sp = spearmanr(y, oof).correlation
    return r2, sp, oof

r2_lf, sp_lf, oof_lf = oos_eval(X, add_group_prior=False)
r2_gp, sp_gp, oof_gp = oos_eval(X, add_group_prior=True)
print("\n== REPRODUCE ANALYST CLAIM ==")
print(f"all leak-free        : OOS R2={r2_lf:.3f}  Spearman={sp_lf:.3f}")
print(f"+group prior (GKF)   : OOS R2={r2_gp:.3f}  Spearman={sp_gp:.3f}")
print(f"delta R2={r2_gp-r2_lf:+.4f}  delta Spearman={sp_gp-sp_lf:+.4f}")

# group-prior-ALONE: does region carry ANY OOS signal at all? (under GKF it falls to global mean for held-out -> should be ~0)
oof_gpa = np.full(len(df), np.nan)
for tr,te in gkf.split(X,y,groups):
    gp = pd.Series(y[tr]).groupby(groups[tr]).mean(); gmean=y[tr].mean()
    oof_gpa[te] = [gp.get(g,gmean) for g in groups[te]]
ybar=y.mean()
r2_gpa = 1-np.sum((y-oof_gpa)**2)/np.sum((y-ybar)**2)
sp_gpa = spearmanr(y,oof_gpa).correlation
print(f"\ngroup-prior ALONE (GKF): OOS R2={r2_gpa:.3f}  Spearman={sp_gpa:.3f}  (held-out groups => global mean, expect ~0)")
# variance of held-out predictions: if all global mean, std~0
print("  std of group-prior-alone OOF preds:", np.std(oof_gpa[~np.isnan(oof_gpa)]))

# CONTROL: NON-GroupKFold (random KFold) group prior -> if region truly mattered WITHIN seen groups it would help here
from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True, random_state=RNG)
def oos_random(add_gp):
    oof=np.full(len(df),np.nan)
    for tr,te in kf.split(X):
        Xtr=X.iloc[tr].copy(); Xte=X.iloc[te].copy()
        if add_gp:
            gp=pd.Series(y[tr]).groupby(groups[tr]).mean(); gmean=y[tr].mean()
            Xtr=Xtr.assign(group_prior=[gp.get(g,gmean) for g in groups[tr]])
            Xte=Xte.assign(group_prior=[gp.get(g,gmean) for g in groups[te]])
        m=HistGradientBoostingRegressor(random_state=RNG); m.fit(Xtr,y[tr]); oof[te]=m.predict(Xte)
    return 1-np.sum((y-oof)**2)/np.sum((y-ybar)**2), spearmanr(y,oof).correlation
r2_rk_no,sp_rk_no = oos_random(False)
r2_rk_gp,sp_rk_gp = oos_random(True)
print("\n== CONTROL: random KFold (groups CAN appear in train+test) ==")
print(f"  leak-free          : R2={r2_rk_no:.3f} Sp={sp_rk_no:.3f}")
print(f"  +group prior(random): R2={r2_rk_gp:.3f} Sp={sp_rk_gp:.3f}  delta R2={r2_rk_gp-r2_rk_no:+.4f}")
print("  -> if region helps HERE but not under GKF, region=memorized labels not a transferable signal")

# LENS (i): is a leak-free feature secretly a stand-in for extrapolation/distance?
print("\n== LENS(i): leak-free feature corr with frac_extrap & distance ==")
for c in ['knerr_min','knerr_wmean','mean_h','reach_ratio','nbdist_mean','dip_pred','gr_tw_rmse_known']:
    pe = np.corrcoef(df[c], df['frac_extrap'])[0,1]
    print(f"  corr({c:18s}, frac_extrap)={pe:+.3f}")

# LENS (iii): is the group prior itself just regression-to-mean? correlation of TRUE per-group mean with size
gm_true = pd.Series(y).groupby(groups).mean()
gsz = df.groupby('tw_group').size()
print("\n== LENS(iii): group means vs size (regression-to-mean check) ==")
print(f"  corr(group_mean_rmse, group_size)={np.corrcoef(gm_true.values, gsz.loc[gm_true.index].values)[0,1]:+.3f}")
print(f"  group mean rmse spread: std={gm_true.std():.3f} range=[{gm_true.min():.2f},{gm_true.max():.2f}] vs global={ybar:.2f}")
# in-sample group prior R2 (how much region explains if you cheat) -> shows the illusion
ins = 1-np.sum((y - gm_true.loc[groups].values)**2)/np.sum((y-ybar)**2)
print(f"  IN-SAMPLE group-mean R2 (cheat)={ins:.3f}  vs OOS group-alone={r2_gpa:.3f}")

# robustness: drop top-2 groups by mean rmse, re-run delta
top2 = gm_true.sort_values(ascending=False).index[:2].tolist()
mask = ~df['tw_group'].isin(top2)
Xs=X[mask]; ys=y[mask]; gs=groups[mask]
def oos_sub(Xm,yy,gg,add_gp):
    oof=np.full(len(yy),np.nan); g2=GroupKFold(5)
    for tr,te in g2.split(Xm,yy,gg):
        Xtr=Xm.iloc[tr].copy();Xte=Xm.iloc[te].copy()
        if add_gp:
            gp=pd.Series(yy[tr]).groupby(gg[tr]).mean();gmean=yy[tr].mean()
            Xtr=Xtr.assign(group_prior=[gp.get(g,gmean) for g in gg[tr]])
            Xte=Xte.assign(group_prior=[gp.get(g,gmean) for g in gg[te]])
        m=HistGradientBoostingRegressor(random_state=RNG);m.fit(Xtr,yy[tr]);oof[te]=m.predict(Xte)
    yb=yy.mean();return 1-np.sum((yy-oof)**2)/np.sum((yy-yb)**2)
r2s_no=oos_sub(Xs,ys,gs,False); r2s_gp=oos_sub(Xs,ys,gs,True)
print(f"\n== robustness: drop top-2 groups by mean rmse {top2} ==")
print(f"  leak-free R2={r2s_no:.3f}  +group prior R2={r2s_gp:.3f}  delta={r2s_gp-r2s_no:+.4f}")

# figure
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
ax[0].bar(['leak-free','+group\nprior(GKF)','group prior\nALONE(GKF)','+group prior\n(random KF)'],
          [r2_lf,r2_gp,r2_gpa,r2_rk_gp],color=['#4477aa','#66ccee','#ee6677','#228833'])
ax[0].axhline(0,color='k',lw=.6); ax[0].set_ylabel('OOS R²'); ax[0].set_title('地域(group)事前は未知グループへ転移しない')
for i,v in enumerate([r2_lf,r2_gp,r2_gpa,r2_rk_gp]): ax[0].text(i,v,f'{v:.3f}',ha='center',va='bottom',fontsize=9)
gm_sorted=gm_true.sort_values()
ax[1].scatter(gsz.loc[gm_sorted.index].values, gm_sorted.values, s=18)
ax[1].axhline(ybar,color='r',ls='--',label=f'global mean {ybar:.2f}')
ax[1].set_xlabel('group size'); ax[1].set_ylabel('group mean rmse_fin'); ax[1].set_title('group平均 vs size'); ax[1].legend()
plt.tight_layout(); plt.savefig('EXP/exp105/verify_region_noprior.png',dpi=110)
print("\nsaved fig")
