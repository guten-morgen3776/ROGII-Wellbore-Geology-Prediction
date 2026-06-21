import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
print("n wells:", len(W))
y = W["rmse_fin"].values

# 8 leak-free features the analyst likely used (exclude rmse_* and *_first/last which are outcome leakage)
feats = ["frac_extrap","mean_h","max_h","p90_h","knerr_min","knerr_wmean","dip_pred","nbR"]
# verify they exist
for f in feats:
    assert f in W.columns, f
X = W[feats].fillna(W[feats].median()).values

# --- RF importance ---
rf = RandomForestRegressor(n_estimators=400,max_depth=6,min_samples_leaf=5,random_state=0)
rf.fit(X,y)
imp = dict(zip(feats, rf.feature_importances_))
print("\n=== RF feature_importances_ (rmse_fin) ===")
for f in sorted(imp, key=lambda k:-imp[k]):
    print(f"  {f:14s} {imp[f]:.3f}")

# --- univariate Spearman ---
print("\n=== univariate Spearman vs rmse_fin ===")
sp = {}
for f in feats:
    r,p = spearmanr(W[f], y, nan_policy="omit")
    sp[f]=r
    print(f"  {f:14s} {r:+.3f}  (p={p:.2e})")

# --- CONFOUND HUNT ---
# Is knerr_min just a proxy for extrapolation? correlate the two predictors.
print("\n=== predictor cross-correlation (Spearman) ===")
for a,b in [("knerr_min","frac_extrap"),("knerr_min","mean_h"),("knerr_min","p90_h"),
            ("frac_extrap","mean_h"),("knerr_min","dip_pred")]:
    r,_=spearmanr(W[a],W[b],nan_policy="omit")
    print(f"  {a:12s} vs {b:12s}: {r:+.3f}")

# Partial Spearman: knerr_min vs rmse_fin controlling for frac_extrap (and vice versa)
def partial_spearman(df, x, y, z):
    d = df[[x,y,z]].dropna()
    rx = rankdata(d[x]); ry=rankdata(d[y]); rz=rankdata(d[z])
    # residualize ranks linearly on rz
    def resid(a):
        A=np.c_[np.ones_like(rz),rz]
        beta=np.linalg.lstsq(A,a,rcond=None)[0]
        return a-A@beta
    ex=resid(rx); ey=resid(ry)
    return np.corrcoef(ex,ey)[0,1]

print("\n=== partial Spearman (control confounder) ===")
print(f"  knerr_min ~ rmse_fin | frac_extrap : {partial_spearman(W,'knerr_min','rmse_fin','frac_extrap'):+.3f}")
print(f"  frac_extrap ~ rmse_fin | knerr_min : {partial_spearman(W,'frac_extrap','rmse_fin','knerr_min'):+.3f}")
print(f"  knerr_min ~ rmse_fin | mean_h      : {partial_spearman(W,'knerr_min','rmse_fin','mean_h'):+.3f}")
print(f"  knerr_min ~ rmse_fin | p90_h       : {partial_spearman(W,'knerr_min','rmse_fin','p90_h'):+.3f}")
print(f"  mean_h    ~ rmse_fin | knerr_min   : {partial_spearman(W,'mean_h','rmse_fin','knerr_min'):+.3f}")

# Stratify by extrapolation tertiles: does knerr_min effect survive within strata?
print("\n=== stratified Spearman knerr_min vs rmse_fin within frac_extrap tertiles ===")
q=W["frac_extrap"].quantile([1/3,2/3]).values
bins=[-1,q[0],q[1],2]
W["_strat"]=pd.cut(W["frac_extrap"],bins=bins,labels=["low","mid","high"])
for g in ["low","mid","high"]:
    sub=W[W["_strat"]==g]
    r,_=spearmanr(sub["knerr_min"],sub["rmse_fin"],nan_policy="omit")
    print(f"  extrap {g:4s} (n={len(sub)}): knerr_min r={r:+.3f}")

# RF importance permutation robustness over seeds
print("\n=== RF importance across seeds (knerr_min vs frac_extrap rank) ===")
ranks_kn=[]; ranks_fe=[]; imp_kn=[]; imp_fe=[]
for s in range(10):
    rf2=RandomForestRegressor(n_estimators=400,max_depth=6,min_samples_leaf=5,random_state=s).fit(X,y)
    fi=rf2.feature_importances_
    order=np.argsort(-fi)
    rk={feats[i]:list(order).index(i) for i in range(len(feats))}
    ranks_kn.append(rk["knerr_min"]); ranks_fe.append(rk["frac_extrap"])
    imp_kn.append(fi[feats.index("knerr_min")]); imp_fe.append(fi[feats.index("frac_extrap")])
print(f"  knerr_min   imp mean={np.mean(imp_kn):.3f} rank(0=top) mean={np.mean(ranks_kn):.1f}")
print(f"  frac_extrap imp mean={np.mean(imp_fe):.3f} rank mean={np.mean(ranks_fe):.1f}")

# --- figure ---
fig,ax=plt.subplots(1,2,figsize=(13,5))
order=sorted(imp,key=lambda k:imp[k])
ax[0].barh([f for f in order],[imp[f] for f in order],color="steelblue")
ax[0].set_title("RF importance (rmse_fin)")
ax[0].axvline(0,color="k",lw=.5)
spo=sorted(sp,key=lambda k:sp[k])
ax[1].barh([f for f in spo],[sp[f] for f in spo],color="indianred")
ax[1].set_title("univariate Spearman vs rmse_fin")
ax[1].axvline(0,color="k",lw=.5)
plt.tight_layout()
plt.savefig("EXP/exp104/verify_claim_trust.png",dpi=110)
print("\nsaved fig")
