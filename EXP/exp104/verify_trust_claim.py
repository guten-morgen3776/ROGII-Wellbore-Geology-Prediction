import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
print("n wells:", len(W))
print("columns:", list(W.columns))

# 8 leak-free per-well features (analyst's likely set). Pick the ones available.
feats = ["frac_extrap","mean_h","p90_h","knerr_min","knerr_wmean","dip_pred","nbR","align"]
feats = [f for f in feats if f in W.columns]
print("features used:", feats)

X = W[feats].copy()
# drop rows with NaN in features or target
mask = X.notna().all(axis=1) & W["rmse_fin"].notna()
X = X[mask]
y = W.loc[mask,"rmse_fin"].values
n = W.loc[mask,"n"].values  # point counts for weighting
print("rows after NaN drop:", len(X))

# ---- A) Reproduce analyst RF importance (same recipe) ----
rf = RandomForestRegressor(n_estimators=400,max_depth=6,min_samples_leaf=5,random_state=0)
rf.fit(X.values, y)
imp = dict(zip(feats, rf.feature_importances_))
print("\n[A] RF importance (analyst recipe, seed0):")
for f in sorted(imp, key=imp.get, reverse=True):
    print(f"   {f:14s} {imp[f]:.4f}")

# stability over seeds
imps = []
for s in range(10):
    r = RandomForestRegressor(n_estimators=400,max_depth=6,min_samples_leaf=5,random_state=s)
    r.fit(X.values,y)
    imps.append(r.feature_importances_)
imps = np.array(imps)
print("\n[A2] RF importance mean +/- std over 10 seeds:")
order = np.argsort(-imps.mean(0))
for i in order:
    print(f"   {feats[i]:14s} {imps[:,i].mean():.4f} +/- {imps[:,i].std():.4f}")

# ---- B) Univariate Spearman (unweighted, analyst method) ----
print("\n[B] Spearman (unweighted) feature vs rmse_fin:")
sp = {}
for f in feats:
    rho,p = spearmanr(X[f], y)
    sp[f]=rho
    print(f"   {f:14s} rho={rho:+.3f}  p={p:.2e}")

# ---- C) DIFFERENT METHOD 1: weighted Spearman (weight by point count n) ----
def weighted_spearman(a,b,w):
    ra = pd.Series(a).rank().values
    rb = pd.Series(b).rank().values
    wm_a = np.average(ra,weights=w); wm_b=np.average(rb,weights=w)
    cov = np.average((ra-wm_a)*(rb-wm_b),weights=w)
    va = np.average((ra-wm_a)**2,weights=w); vb=np.average((rb-wm_b)**2,weights=w)
    return cov/np.sqrt(va*vb)
print("\n[C] POINT-WEIGHTED Spearman (weight=n eval pts):")
for f in feats:
    print(f"   {f:14s} rho_w={weighted_spearman(X[f].values,y,n):+.3f}")

# ---- D) DIFFERENT METHOD 2: permutation importance (model-agnostic, breaks splitcorr bias) ----
from sklearn.inspection import permutation_importance
rf2 = RandomForestRegressor(n_estimators=400,max_depth=6,min_samples_leaf=5,random_state=0)
rf2.fit(X.values,y)
pi = permutation_importance(rf2, X.values, y, n_repeats=30, random_state=0, scoring="neg_mean_squared_error")
print("\n[D] Permutation importance (neg_mse, 30 repeats):")
order = np.argsort(-pi.importances_mean)
for i in order:
    print(f"   {feats[i]:14s} {pi.importances_mean[i]:.4f} +/- {pi.importances_std[i]:.4f}")

# ---- E) DIFFERENT METHOD 3: gradient boosting importance (different learner) ----
from sklearn.ensemble import HistGradientBoostingRegressor
# HGB doesn't give simple importances; use permutation on it
hgb = HistGradientBoostingRegressor(max_depth=4,learning_rate=0.05,max_iter=400,random_state=0)
hgb.fit(X.values,y)
pi2 = permutation_importance(hgb, X.values, y, n_repeats=30, random_state=0, scoring="neg_mean_squared_error")
print("\n[E] HGB permutation importance:")
order = np.argsort(-pi2.importances_mean)
for i in order:
    print(f"   {feats[i]:14s} {pi2.importances_mean[i]:.4f} +/- {pi2.importances_std[i]:.4f}")

# ---- F) Rank checks for the CLAIM ----
print("\n[F] CLAIM CHECKS:")
# Claim1: knerr_min is dominant (top) predictor
rf_top = max(imp,key=imp.get)
perm_top = feats[np.argmax(pi.importances_mean)]
sp_top = max(sp,key=lambda f:abs(sp[f]))
print(f"   RF top = {rf_top}; perm top = {perm_top}; |Spearman| top = {sp_top}")
# Claim2: frac_extrap is WEAKEST
rf_bot = min(imp,key=imp.get)
perm_bot = feats[np.argmin(pi.importances_mean)]
sp_bot = min(sp,key=lambda f:abs(sp[f]))
print(f"   RF bottom = {rf_bot}; perm bottom = {perm_bot}; |Spearman| bottom = {sp_bot}")
print(f"   knerr_min RF={imp['knerr_min']:.3f} rank={sorted(imp.values(),reverse=True).index(imp['knerr_min'])+1}/{len(feats)}")
print(f"   frac_extrap RF={imp['frac_extrap']:.3f} rank(from bottom)={sorted(imp.values()).index(imp['frac_extrap'])+1}/{len(feats)}")
print(f"   Spearman: knerr_min={sp['knerr_min']:+.3f}  frac_extrap={sp['frac_extrap']:+.3f}")

# ---- Plot ----
fig,axes = plt.subplots(1,2,figsize=(13,5))
ax=axes[0]
order=np.argsort(imps.mean(0))
ax.barh([feats[i] for i in order], imps.mean(0)[order], xerr=imps[:,order].std(0), color="steelblue")
ax.set_title("RF importance (10 seeds) for rmse_fin")
ax.axvline(0,color="k",lw=0.5)
ax=axes[1]
rhos=[sp[f] for f in feats]; rhow=[weighted_spearman(X[f].values,y,n) for f in feats]
o=np.argsort(np.abs(rhos))
yy=np.arange(len(feats))
ax.barh(yy-0.2,[rhos[i] for i in o],0.4,label="unweighted",color="darkorange")
ax.barh(yy+0.2,[rhow[i] for i in o],0.4,label="point-weighted",color="seagreen")
ax.set_yticks(yy); ax.set_yticklabels([feats[i] for i in o])
ax.axvline(0,color="k",lw=0.5); ax.legend(); ax.set_title("Spearman rho vs rmse_fin")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_trust_claim.png",dpi=110)
print("\nsaved figure")
