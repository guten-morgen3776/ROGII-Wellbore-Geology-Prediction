"""
Adversarial verification of CLAIM:
 "'UK beats flat' is not separable OOS (almost all wells already beat flat),
  while catastrophic/bad-well triage is moderately usable."
Analyst stats: AUC gain<0=0.539 (prev .832); catastrophic(rmse_fin>20)=0.753; bad(top q)=0.698.
 @prec>=0.50: catastrophic recall=0.077, bad recall=0.381.

LENS = confound: hunt (i) leak-free feature secretly ~extrapolation/distance, (ii) oracle sneaking in,
 (iii) OOS gain driven by a couple groups / regression-to-mean. Control & report if it survives.

python = EXP/exp008/.venv/bin/python
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve
from scipy.stats import spearmanr

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
w["gain"] = w["rmse_fin"] - w["rmse_flat"]

LEAK = ["knerr_min","knerr_wmean","knerr_spread","knerr_nforms",
        "frac_extrap","mean_h","max_h","p90_h","h_start","h_end","md_cross0",
        "dip_pred","max_absdrift_pred","mean_drift_pred",
        "nbR","align","nbdist_mean","nb_maxgap_deg","nb_area_log","nb_spread","reach_ratio",
        "n_eval","md_len","well_len","n_known","md_known_len","anchor_tvt","z_range_eval",
        "gr_tw_rmse_known","gr_tw_corr_known","gr_tw_cov","group_size"]
ORACLE = ["rmse_raw","rmse_fin","rmse_flat","gain","err_bias","err_trend","err_scatter",
          "err_lin_r2","level_frac","drift_frac","scatter_frac"]
assert not (set(LEAK)&set(ORACLE))
assert not (set(LEAK)&set(["tw_group"]))

groups = w["tw_group"].values
gkf = GroupKFold(n_splits=5)

def gbc():
    return GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                                      subsample=0.8, random_state=0)

def oos_proba(Xmat, yb):
    folds = list(gkf.split(Xmat, groups=groups))
    pr = np.full(len(yb), np.nan)
    for tr,te in folds:
        m = gbc(); m.fit(Xmat[tr], yb[tr]); pr[te] = m.predict_proba(Xmat[te])[:,1]
    return pr

def op_recall(yb, pr, tgt_prec=0.50):
    prec, rec, thr = precision_recall_curve(yb, pr)
    idx = np.where(prec[:-1] >= tgt_prec)[0]
    if len(idx):
        i = idx[0]
        return prec[i], rec[i], thr[i]
    return np.nan, np.nan, np.nan

X = w[LEAK].astype(float).values
q75 = w["rmse_fin"].quantile(0.75)
tasks = {
    "gain<0 (UK beats flat)": (w["gain"].values<0).astype(int),
    "bad (top quartile)":     (w["rmse_fin"].values>=q75).astype(int),
    "catastrophic(>20)":      (w["rmse_fin"].values>20).astype(int),
}

print("="*72)
print("STEP 0: REPRODUCE analyst AUCs (full leak-free set, GBC, GroupKFold)")
print("="*72)
repro = {}
for name,yb in tasks.items():
    pr = oos_proba(X, yb); repro[name]=pr
    auc = roc_auc_score(yb,pr)
    p,r,t = op_recall(yb,pr,0.50)
    print(f"  {name:26s} prev={yb.mean():.3f}  AUC={auc:.4f}  @prec>=.50: prec={p:.3f} recall={r:.3f}")

print("\n"+"="*72)
print("STEP 1 (lens i): which leak-free features ARE extrapolation/distance proxies?")
print("="*72)
# extrapolation / distance family
geom = ["frac_extrap","mean_h","max_h","p90_h","h_start","h_end","md_cross0",
        "nbdist_mean","reach_ratio","md_len","z_range_eval","nb_maxgap_deg","nbR","align"]
# trust/typewell family (the claimed REAL signal)
trust = ["knerr_min","knerr_wmean","knerr_spread","knerr_nforms",
         "gr_tw_rmse_known","gr_tw_corr_known","gr_tw_cov"]
print(" geom/distance block:", geom)
print(" trust/typewell block:", trust)

def auc_subset(cols, yb):
    Xs = w[cols].astype(float).values
    pr = oos_proba(Xs, yb)
    return roc_auc_score(yb, pr), pr

print("\n  AUC with ONLY trust block vs ONLY geom block vs full:")
for name,yb in tasks.items():
    a_t,_ = auc_subset(trust, yb)
    a_g,_ = auc_subset(geom, yb)
    a_f = roc_auc_score(yb, repro[name])
    print(f"  {name:26s} trust={a_t:.3f}  geom={a_g:.3f}  full={a_f:.3f}")

print("\n"+"="*72)
print("STEP 2 (lens ii): is any ORACLE sneaking in? confirm LEAK set is clean +")
print("   check leak-free signal isn't just a relabeled rmse_flat (intrinsic difficulty)")
print("="*72)
# is bad/catastrophic triage just intrinsic-difficulty (rmse_flat) leaking via correlated leak-free feats?
flat = w["rmse_flat"].values.astype(float)
# correlation of OOS proba (catastrophic) with rmse_flat
for name in ["bad (top quartile)","catastrophic(>20)"]:
    sp = spearmanr(repro[name], flat).correlation
    print(f"  Spearman(OOS proba[{name}], ORACLE rmse_flat) = {sp:+.3f}")
# Does the triage survive when we STRATIFY out intrinsic difficulty?
# Partial: regress rmse_fin on rmse_flat, ask if leak-free predicts the RESIDUAL (the part UK adds)
# AUC of catastrophic among only HIGH-wander wells (where catastrophe is not just 'hard rock')
hi = flat >= np.median(flat)
print(f"\n  Controlling for intrinsic difficulty (rmse_flat): AUC within high-wander half only")
for name,yb in [("bad (top quartile)", tasks["bad (top quartile)"]),
                ("catastrophic(>20)", tasks["catastrophic(>20)"])]:
    pr = repro[name]
    if yb[hi].sum()>0 and yb[hi].sum()<hi.sum():
        a = roc_auc_score(yb[hi], pr[hi])
        print(f"    {name:26s} within high-wander (n={hi.sum()}, pos={yb[hi].sum()}): AUC={a:.3f}")
    a_lo = "n/a"
    lo = ~hi
    if yb[lo].sum()>0 and yb[lo].sum()<lo.sum():
        a_lo = f"{roc_auc_score(yb[lo], pr[lo]):.3f}"
    print(f"    {name:26s} within low-wander  (n={lo.sum()}, pos={yb[lo].sum()}): AUC={a_lo}")

print("\n"+"="*72)
print("STEP 3 (lens iii): is the triage AUC driven by a couple of tw_groups?")
print("  drop the top-K groups (by mean rmse_fin) and recompute OOS AUC.")
print("="*72)
grp_mean = w.groupby("tw_group")["rmse_fin"].mean().sort_values(ascending=False)
print("  top 5 worst groups (mean rmse_fin):")
for g,v in grp_mean.head(5).items():
    print(f"    group {g}: mean_rmse_fin={v:.2f}  n={int((w['tw_group']==g).sum())}")

for K in [0,2,5]:
    drop = set(grp_mean.head(K).index)
    keep = ~w["tw_group"].isin(drop)
    sub = w[keep].reset_index(drop=True)
    gsub = sub["tw_group"].values
    Xsub = sub[LEAK].astype(float).values
    gkf_s = GroupKFold(n_splits=5)
    folds_s = list(gkf_s.split(Xsub, groups=gsub))
    q75s = sub["rmse_fin"].quantile(0.75)
    tsub = {
        "gain<0": (sub["rmse_fin"].values - sub["rmse_flat"].values < 0).astype(int),
        "bad(topq)": (sub["rmse_fin"].values>=q75s).astype(int),
        "catastrophic(>20)": (sub["rmse_fin"].values>20).astype(int),
    }
    line=[]
    for name,yb in tsub.items():
        if yb.sum()==0 or yb.sum()==len(yb):
            line.append(f"{name}=n/a"); continue
        pr=np.full(len(yb),np.nan)
        for tr,te in folds_s:
            m=gbc(); m.fit(Xsub[tr],yb[tr]); pr[te]=m.predict_proba(Xsub[te])[:,1]
        line.append(f"{name}AUC={roc_auc_score(yb,pr):.3f}(prev{yb.mean():.2f})")
    print(f"  drop top {K} groups (n={keep.sum()}): "+ "  ".join(line))

print("\n"+"="*72)
print("STEP 4: SANITY on the 'gain<0 not separable' half of the claim")
print("  prevalence of gain<0, and is AUC~0.5 just because nearly all beat flat?")
print("="*72)
gneg = (w["gain"].values<0)
print(f"  frac of wells with gain<0 (UK beats flat) = {gneg.mean():.4f}  (n_pos={gneg.sum()}/{len(w)})")
print(f"  among NON-beaters (gain>=0, n={(~gneg).sum()}): mean gain={w['gain'][~gneg].mean():+.2f}")
# label-shuffle null for gain<0 AUC (does 0.539 differ from chance given group structure?)
rng=np.random.RandomState(1); nulls=[]
yb=tasks["gain<0 (UK beats flat)"]
for s in range(30):
    ys=rng.permutation(yb)
    pr=oos_proba(X,ys); nulls.append(roc_auc_score(ys,pr))
print(f"  gain<0 real AUC={roc_auc_score(yb,repro['gain<0 (UK beats flat)']):.4f}; "
      f"shuffled-label null AUC mean={np.mean(nulls):.3f} std={np.std(nulls):.3f} "
      f"(z={(roc_auc_score(yb,repro['gain<0 (UK beats flat)'])-np.mean(nulls))/np.std(nulls):+.2f})")

# ---------- FIGURE ----------
fig,ax=plt.subplots(2,2,figsize=(13,9))
from sklearn.metrics import roc_curve
for name in tasks:
    yb=tasks[name]; pr=repro[name]; fpr,tpr,_=roc_curve(yb,pr)
    ax[0,0].plot(fpr,tpr,label=f"{name} AUC={roc_auc_score(yb,pr):.3f}")
ax[0,0].plot([0,1],[0,1],'k--',lw=.7); ax[0,0].legend(fontsize=8)
ax[0,0].set_title("OOS ROC (reproduced)"); ax[0,0].set_xlabel("FPR"); ax[0,0].set_ylabel("TPR")

# trust vs geom AUC bars
names=list(tasks); xs=np.arange(len(names)); wbar=0.27
t_a=[auc_subset(trust,tasks[n])[0] for n in names]
g_a=[auc_subset(geom,tasks[n])[0] for n in names]
f_a=[roc_auc_score(tasks[n],repro[n]) for n in names]
ax[0,1].bar(xs-wbar,t_a,wbar,label="trust only")
ax[0,1].bar(xs,g_a,wbar,label="geom/dist only")
ax[0,1].bar(xs+wbar,f_a,wbar,label="full")
ax[0,1].axhline(0.5,color='k',lw=.6)
ax[0,1].set_xticks(xs); ax[0,1].set_xticklabels(names,rotation=15,fontsize=7); ax[0,1].legend(fontsize=8)
ax[0,1].set_ylabel("OOS AUC"); ax[0,1].set_title("Lens(i): trust vs geom block")

# drop-group robustness
Ks=[0,2,5]; cat_curve=[]; bad_curve=[]
for K in Ks:
    drop=set(grp_mean.head(K).index); keep=~w["tw_group"].isin(drop)
    sub=w[keep].reset_index(drop=True); gsub=sub["tw_group"].values
    Xsub=sub[LEAK].astype(float).values; folds_s=list(GroupKFold(5).split(Xsub,groups=gsub))
    for tgt,store in [((sub["rmse_fin"].values>20).astype(int),cat_curve),
                      ((sub["rmse_fin"].values>=sub["rmse_fin"].quantile(.75)).astype(int),bad_curve)]:
        pr=np.full(len(tgt),np.nan)
        for tr,te in folds_s:
            m=gbc(); m.fit(Xsub[tr],tgt[tr]); pr[te]=m.predict_proba(Xsub[te])[:,1]
        store.append(roc_auc_score(tgt,pr))
ax[1,0].plot(Ks,cat_curve,'o-',label="catastrophic(>20)")
ax[1,0].plot(Ks,bad_curve,'s-',label="bad(topq)")
ax[1,0].set_xlabel("# worst groups dropped"); ax[1,0].set_ylabel("OOS AUC")
ax[1,0].set_title("Lens(iii): robustness to top groups"); ax[1,0].legend(fontsize=8)
ax[1,0].axhline(0.5,color='k',lw=.6)

# proba vs rmse_flat (confound check)
pr=repro["catastrophic(>20)"]
ax[1,1].scatter(flat,pr,s=8,alpha=.35)
ax[1,1].set_xlabel("ORACLE rmse_flat (intrinsic wander)"); ax[1,1].set_ylabel("OOS proba catastrophic")
ax[1,1].set_title(f"confound: Sp(proba,rmse_flat)={spearmanr(pr,flat).correlation:+.2f}")
plt.tight_layout(); plt.savefig("EXP/exp105/verify_claim_confound.png",dpi=110)
print("\nsaved EXP/exp105/verify_claim_confound.png")
