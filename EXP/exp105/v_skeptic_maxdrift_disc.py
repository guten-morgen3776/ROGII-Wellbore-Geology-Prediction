"""
SKEPTIC verification of claim:
  "strongest leak-free discriminator of good/bad wells = max_absdrift_pred,
   not knerr, not frac_extrap"
Analyst: OOS perm dR2 (rmse_fin, GBR, 5-fold seed default): max_absdrift_pred=+0.178,
         knerr_wmean=+0.050, knerr_min=+0.028, frac_extrap=-0.0005, base R2=0.156.

My DIFFERENT method:
 1. Different fold seed/count: use GroupShuffleSplit-style repeated GroupKFold w/ shuffled groups,
    multiple seeds; also try n_splits=10. Confirm stability (not lucky split).
 2. Two independent importance methods:
    (A) OOS permutation dR2 (like analyst but DIFFERENT fold seeds & more reps).
    (B) Single-feature OOS R2 (univariate GBR per feature) -- a totally different slicing.
    (C) Drop-column OOS dR2 (refit without the column).
 3. Robust target: also rank on Spearman to reduce tail leverage.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
w["gain"] = w["rmse_fin"] - w["rmse_flat"]

LEAK = ["knerr_min","knerr_wmean","knerr_spread","knerr_nforms",
        "frac_extrap","mean_h","max_h","p90_h","h_start","h_end","md_cross0",
        "dip_pred","max_absdrift_pred","mean_drift_pred",
        "nbR","align","nbdist_mean","nb_maxgap_deg","nb_area_log","nb_spread","reach_ratio",
        "n_eval","md_len","well_len","n_known","md_known_len","anchor_tvt","z_range_eval",
        "gr_tw_rmse_known","gr_tw_corr_known","gr_tw_cov","group_size"]
FOCUS = ["max_absdrift_pred","knerr_wmean","knerr_min","frac_extrap","mean_drift_pred","dip_pred"]

Xall = w[LEAK].astype(float).values
groups = w["tw_group"].values
uniq = np.unique(groups)
y = w["rmse_fin"].values.astype(float)

def gbr(): return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                            subsample=0.8, random_state=0)

def make_folds(n_splits, seed):
    # shuffle group order, then GroupKFold (which is deterministic on group order)
    rs = np.random.RandomState(seed)
    perm = rs.permutation(uniq)
    remap = {g:i for i,g in enumerate(perm)}
    g2 = np.array([remap[g] for g in groups])
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(Xall, groups=g2)), g2

def oos_pred(X, folds):
    pred = np.full(len(y), np.nan)
    for tr,te in folds:
        m = gbr(); m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    return pred

# ---- method A: OOS permutation importance, several fold seeds ----
print("="*72)
print("METHOD A: OOS permutation dR2 (rmse_fin), DIFFERENT fold seeds")
print("="*72)
permA = {c:[] for c in FOCUS}
baseA = []
for seed in [11,23,37,53]:
    folds,_ = make_folds(5, seed)
    base_pred = oos_pred(Xall, folds)
    base_r2 = r2_score(y, base_pred); baseA.append(base_r2)
    for c in FOCUS:
        j = LEAK.index(c)
        drops=[]
        for rep in range(8):
            pred = np.full(len(y), np.nan)
            for tr,te in folds:
                m = gbr(); m.fit(Xall[tr], y[tr])
                Xte = Xall[te].copy()
                rs = np.random.RandomState(1000+rep)
                Xte[:,j] = Xte[rs.permutation(len(te)), j]
                pred[te] = m.predict(Xte)
            drops.append(base_r2 - r2_score(y, pred))
        permA[c].append(np.mean(drops))
print(f"base OOS R2 across seeds: {np.mean(baseA):.4f} (min {min(baseA):.4f} max {max(baseA):.4f})")
for c in FOCUS:
    v=np.array(permA[c]); print(f"  {c:20s} dR2 mean={v.mean():+.4f}  per-seed={np.round(v,3)}")

# ---- method A2: n_splits=10 ----
print("\nMETHOD A2: same but n_splits=10, seed=99")
folds10,_ = make_folds(10, 99)
base_pred10 = oos_pred(Xall, folds10); base_r2_10 = r2_score(y, base_pred10)
print(f"base OOS R2 (10-fold) = {base_r2_10:.4f}")
for c in FOCUS:
    j=LEAK.index(c); drops=[]
    for rep in range(8):
        pred=np.full(len(y),np.nan)
        for tr,te in folds10:
            m=gbr(); m.fit(Xall[tr],y[tr]); Xte=Xall[te].copy()
            rs=np.random.RandomState(2000+rep); Xte[:,j]=Xte[rs.permutation(len(te)),j]
            pred[te]=m.predict(Xte)
        drops.append(base_r2_10 - r2_score(y,pred))
    print(f"  {c:20s} dR2={np.mean(drops):+.4f}")

# ---- method B: univariate single-feature OOS R2 (totally different slicing) ----
print("\n"+"="*72)
print("METHOD B: univariate single-feature OOS R2 (GBR on ONE col), seed=11 5-fold")
print("="*72)
folds,_ = make_folds(5, 11)
uni={}
for c in LEAK:
    j=LEAK.index(c); Xj=Xall[:,[j]]
    pred=np.full(len(y),np.nan)
    for tr,te in folds:
        m=gbr(); m.fit(Xj[tr],y[tr]); pred[te]=m.predict(Xj[te])
    uni[c]=r2_score(y,pred)
for c,r in sorted(uni.items(),key=lambda kv:-kv[1])[:10]:
    star=" <<<" if c in FOCUS else ""
    print(f"  {c:20s} OOS R2={r:+.4f}{star}")
print("  -- focus features:")
for c in FOCUS:
    print(f"     {c:20s} univ OOS R2={uni[c]:+.4f}")

# ---- method C: drop-column OOS dR2 ----
print("\n"+"="*72)
print("METHOD C: drop-column OOS dR2 (refit WITHOUT the col), seed=23 5-fold")
print("="*72)
folds,_ = make_folds(5, 23)
base_pred = oos_pred(Xall, folds); base_r2 = r2_score(y, base_pred)
print(f"base OOS R2 = {base_r2:.4f}")
for c in FOCUS:
    j=LEAK.index(c)
    keep=[k for k in range(len(LEAK)) if k!=j]
    Xd=Xall[:,keep]
    pred=np.full(len(y),np.nan)
    for tr,te in folds:
        m=gbr(); m.fit(Xd[tr],y[tr]); pred[te]=m.predict(Xd[te])
    print(f"  drop {c:20s} dR2={base_r2 - r2_score(y,pred):+.4f}")

# ---- method D: rank-robust target (Spearman of OOS univariate) ----
print("\n"+"="*72)
print("METHOD D: univariate Spearman(OOS pred, true) -- tail-robust check")
print("="*72)
for c in FOCUS:
    j=LEAK.index(c); Xj=Xall[:,[j]]
    pred=np.full(len(y),np.nan)
    for tr,te in folds:
        m=gbr(); m.fit(Xj[tr],y[tr]); pred[te]=m.predict(Xj[te])
    print(f"  {c:20s} Spearman={spearmanr(pred,y).correlation:+.4f}")

# figure: per-seed permutation importance for focus features
fig,ax=plt.subplots(1,2,figsize=(13,5))
for c in FOCUS:
    ax[0].plot([11,23,37,53], permA[c], 'o-', label=c)
ax[0].set_xlabel("fold seed"); ax[0].set_ylabel("OOS perm dR2 (rmse_fin)")
ax[0].set_title("Permutation importance stability across fold seeds"); ax[0].legend(fontsize=8); ax[0].axhline(0,color='k',lw=.5)
order=sorted(uni.items(),key=lambda kv:kv[1])
ax[1].barh([c for c,_ in order],[r for _,r in order])
ax[1].set_xlabel("univariate OOS R2"); ax[1].set_title("Single-feature OOS R2 ranking")
for lbl in ax[1].get_yticklabels():
    if lbl.get_text() in FOCUS: lbl.set_color("red")
plt.tight_layout(); plt.savefig("EXP/exp105/v_skeptic_maxdrift_disc.png",dpi=110)
print("\nsaved EXP/exp105/v_skeptic_maxdrift_disc.png")
