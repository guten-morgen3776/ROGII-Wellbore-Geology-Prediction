import numpy as np, pandas as pd
from scipy import stats
from numpy.linalg import lstsq
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

df = pd.read_pickle('EXP/exp105/exp105_well.pkl')
np.random.seed(0)
y = df['rmse_fin']; g = df['tw_group']

def anova_eta2(yv, gv):
    yv = np.asarray(yv, float); gv = np.asarray(gv)
    grand = yv.mean(); ss_tot = ((yv-grand)**2).sum(); ssb = 0.0
    for k in np.unique(gv):
        yi = yv[gv==k]; ssb += len(yi)*(yi.mean()-grand)**2
    return ssb/ss_tot

# ---- 1. REPRODUCE analyst stats ----
eta2 = anova_eta2(y, g)
samples = [y.values[g.values==k] for k in np.unique(g.values)]
F, p = stats.f_oneway(*samples)
# ICC(1)
ni = np.array([len(s) for s in samples]); k=len(samples); n=len(y); grand=y.mean()
msb = sum(len(s)*(s.mean()-grand)**2 for s in samples)/(k-1)
msw = sum(((s-s.mean())**2).sum() for s in samples)/(n-k)
n0 = (n - (ni**2).sum()/n)/(k-1)
icc = (msb-msw)/(msb+(n0-1)*msw)
print(f"[REPRO] eta2={eta2:.4f}  ICC(1)={icc:.4f}  F={F:.3f}  p={p:.3e}")
m5 = df['group_size']>=5
eta2_5 = anova_eta2(y[m5], g[m5])
print(f"[REPRO] >=5wells: n_groups={g[m5].nunique()} n={m5.sum()} eta2={eta2_5:.4f}")

# ---- 2. CONFOUND (i): do groups differ because they differ in leak-free confounders? ----
for col in ['frac_extrap','knerr_min','knerr_wmean','rmse_flat(ORACLE)']:
    c = col.replace('(ORACLE)','')
    print(f"[CONFOUND] between-group eta2 of {c} = {anova_eta2(df[c], g):.4f}")

# partial out 12 leak-free confounders, re-run ANOVA on residual rmse_fin
conf = df[['frac_extrap','knerr_min','knerr_wmean','knerr_spread','mean_h','max_h',
           'p90_h','reach_ratio','nbdist_mean','nb_maxgap_deg','align','nbR']].copy()
conf = conf.fillna(conf.median())
X = np.column_stack([np.ones(len(df)), stats.zscore(conf.values, axis=0)])
beta,*_ = lstsq(X, y.values, rcond=None)
resid = y.values - X@beta
eta2_resid = anova_eta2(resid, g.values)
Fr, pr = stats.f_oneway(*[resid[g.values==kk] for kk in np.unique(g.values)])
print(f"[CONFOUND] eta2 AFTER partialling 12 leak-free confounders = {eta2_resid:.4f}  (F={Fr:.3f} p={pr:.3e})")

# also partial out rmse_flat (ORACLE difficulty) for MECHANISM understanding only
conf2 = conf.copy(); conf2['rmse_flat']=df['rmse_flat'].values
X2 = np.column_stack([np.ones(len(df)), stats.zscore(conf2.values, axis=0)])
b2,*_ = lstsq(X2, y.values, rcond=None); resid2 = y.values - X2@b2
print(f"[MECH] eta2 after also partialling rmse_flat(ORACLE) = {anova_eta2(resid2, g.values):.4f}")

# ---- 3. CONFOUND (iii): driven by a couple groups? ----
gm = df.groupby('tw_group')['rmse_fin'].mean().sort_values(ascending=False)
print("[TAIL] top5 worst group means:", [f"g{int(kk)}:{v:.1f}(n={int((g==kk).sum())})" for kk,v in gm.head(5).items()])
drop3 = gm.head(3).index
keep = ~df['tw_group'].isin(drop3)
print(f"[TAIL] eta2 after dropping 3 worst groups (n={keep.sum()}) = {anova_eta2(y[keep], g[keep]):.4f}")

# ---- 4. OOS: does the group label carry transferable signal? ----
# (a) shared-fold KFold: group label IS usable -> group-mean predictor R2
kf = KFold(5, shuffle=True, random_state=0); yv=y.values; gv=g.values
sg=sm=0.0
for tr,te in kf.split(yv):
    gmean = pd.Series(yv[tr]).groupby(gv[tr]).mean(); glob=yv[tr].mean()
    pg = np.array([gmean.get(kk,glob) for kk in gv[te]])
    sg += ((yv[te]-pg)**2).sum(); sm += ((yv[te]-glob)**2).sum()
print(f"[OOS shared-fold] group-mean predictor R2 vs global-mean = {1-sg/sm:.4f}")
# (b) leave-one-well-out group mean (matches existing script Method E)
pred=np.empty(n)
for i in range(n):
    same=(gv==gv[i]).copy(); same[i]=False
    pred[i]= yv[same].mean() if same.sum()>0 else np.delete(yv,i).mean()
print(f"[OOS LOO] leave-one-well-out group-mean R2 = {1-((yv-pred)**2).sum()/((yv-yv.mean())**2).sum():.4f}")

# ---- 5. permutation null for residual eta2 (is the surviving structure > chance?) ----
rng=np.random.default_rng(0); nb=2000; perm=np.empty(nb)
for i in range(nb): perm[i]=anova_eta2(rng.permutation(resid), g.values)
print(f"[PERM resid] obs={eta2_resid:.4f} null95={np.percentile(perm,95):.4f} p={(np.sum(perm>=eta2_resid)+1)/(nb+1):.4f}")

# ---- figure ----
fig,ax=plt.subplots(1,2,figsize=(12,5))
vals=[eta2,eta2_5,eta2_resid,anova_eta2(y[keep],g[keep])]
labs=['eta2 raw','eta2\n(>=5wells)','eta2 resid\n(12 confound out)','eta2\n(drop top3)']
ax[0].bar(labs,vals,color=['steelblue','steelblue','firebrick','orange'])
ax[0].set_ylabel('between-group eta^2'); ax[0].set_title('rmse_fin 群間説明率の confound 統制後生存')
for i,v in enumerate(vals): ax[0].text(i,v+0.002,f'{v:.3f}',ha='center')
ax[1].pie([eta2,1-eta2],labels=[f'群間\n{eta2*100:.1f}%',f'群内\n{(1-eta2)*100:.1f}%'],
          colors=['firebrick','lightgray'],startangle=90)
ax[1].set_title('rmse_fin 分散分解')
plt.tight_layout(); plt.savefig('EXP/exp105/verify_group_confound.png',dpi=110)
print('saved fig')
