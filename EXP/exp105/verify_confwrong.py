"""
Adversarial verification: "UK has PF-style confidently-wrong failures: low-knerr
(confident) wells that are nonetheless badly wrong, incl. UK doubling persistence."

LENS = confound. Hunt:
 (i)  is knerr_min secretly correlated with extrapolation/distance so the
      'confidently wrong' subset is really 'far-extrapolation' relabeled?
 (ii) does an ORACLE feature sneak in? (the claim is descriptive; no predictor
      model needed, but we check the gate-question OOS too)
 (iii) is the worst-well story driven by a couple groups / regression-to-mean?
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
w["gain"] = w["rmse_fin"] - w["rmse_flat"]
N = len(w)
groups = w["tw_group"].values
ne = w["n_eval"].values

print("=" * 72)
print("[0] REPRODUCE analyst's raw statistics (section [2])")
q25 = w["knerr_min"].quantile(0.25)
conf = w[w["knerr_min"] <= q25].copy()
print(f"  knerr_min Q25 threshold = {q25:.2f}   n_confident = {len(conf)}")
for thr in [10, 15]:
    cw = conf[conf["rmse_fin"] > thr]
    print(f"  confident & rmse_fin>{thr}ft : {len(cw):3d} ({100*len(cw)/len(conf):.1f}%)")
worse = conf[conf["rmse_fin"] > conf["rmse_flat"]]
print(f"  confident & UK worse than persistence: {len(worse)} ({100*len(worse)/len(conf):.1f}%)")
# UK doubling persistence
dbl = conf[conf["rmse_fin"] > 2 * conf["rmse_flat"]]
print(f"  confident & UK >= 2x persistence (rmse_fin>2*rmse_flat): "
      f"{len(dbl)} ({100*len(dbl)/len(conf):.1f}%)")
eg = conf.sort_values("rmse_fin", ascending=False).head(1)
print("  worst confident well:")
print("   ", eg[["knerr_min","rmse_fin","rmse_flat","frac_extrap"]].round(2).to_dict("records"))

# ============================================================
print("\n" + "=" * 72)
print("[i] CONFOUND: is knerr_min secretly ~ extrapolation/distance?")
# leak-free distance/extrap features
dist_feats = ["frac_extrap","mean_h","max_h","p90_h","md_cross0","nbdist_mean",
              "reach_ratio","nb_maxgap_deg","nbR","max_absdrift_pred"]
print("  Spearman(knerr_min, distance/extrap feature) over all 773:")
for f in dist_feats:
    r,_ = spearmanr(w["knerr_min"], w[f])
    print(f"    {f:18s}  rho={r:+.3f}")
# Are the confident-wrong wells actually flagged by extrapolation?
print("\n  Within the CONFIDENT subset (knerr<=Q25), do the wrong ones have"
      "\n  HIGHER frac_extrap/distance than the right ones?  (if yes -> mislabel)")
conf2 = conf.copy()
bad = conf2["rmse_fin"] > 10
for f in ["frac_extrap","mean_h","p90_h","max_absdrift_pred","reach_ratio","nb_maxgap_deg"]:
    mb = conf2.loc[bad, f].median(); mg = conf2.loc[~bad, f].median()
    r,_ = spearmanr(conf2[f], conf2["rmse_fin"])
    print(f"    {f:18s} median bad={mb:7.3f} good={mg:7.3f}  rho(.,rmse_fin)={r:+.3f}")

# ============================================================
print("\n" + "=" * 72)
print("[i-b] Does 'confidently wrong' SURVIVE controlling for extrapolation?")
print("  Stratify: keep only confident wells that are ALSO low-extrap")
print("  (frac_extrap <= its Q50). If they were really just far-extrap wells,")
print("  the badly-wrong rate should collapse here.")
fe50 = w["frac_extrap"].median()
print(f"  frac_extrap Q50 = {fe50:.3f}")
conf_low = conf[conf["frac_extrap"] <= fe50]
conf_hi  = conf[conf["frac_extrap"] >  fe50]
for name, sub in [("confident+LOW-extrap", conf_low), ("confident+HIGH-extrap", conf_hi)]:
    if len(sub)==0: continue
    r10 = 100*(sub["rmse_fin"]>10).mean()
    r15 = 100*(sub["rmse_fin"]>15).mean()
    wf  = 100*(sub["rmse_fin"]>sub["rmse_flat"]).mean()
    db  = 100*(sub["rmse_fin"]>2*sub["rmse_flat"]).mean()
    print(f"    {name:22s} n={len(sub):3d}  >10ft={r10:4.1f}%  >15ft={r15:4.1f}%  "
          f"worse-than-flat={wf:4.1f}%  >=2x={db:4.1f}%")

# partial correlation: corr(knerr, rmse_fin) controlling frac_extrap (rank/Spearman)
def partial_spearman(a, b, c):
    ra = pd.Series(a).rank(); rb = pd.Series(b).rank(); rc = pd.Series(c).rank()
    # residualize a and b on c (linear in ranks)
    def resid(y, x):
        x1 = np.c_[np.ones(len(x)), x]
        beta = np.linalg.lstsq(x1, y, rcond=None)[0]
        return y - x1@beta
    return pearsonr(resid(ra.values, rc.values), resid(rb.values, rc.values))[0]
pr = partial_spearman(w["knerr_min"].values, w["rmse_fin"].values, w["frac_extrap"].values)
raw,_ = spearmanr(w["knerr_min"], w["rmse_fin"])
print(f"\n  Spearman(knerr_min, rmse_fin)            = {raw:+.3f}")
print(f"  partial Spearman | frac_extrap          = {pr:+.3f}  (knerr still predicts? )")

# ============================================================
print("\n" + "=" * 72)
print("[iii] Is the confidently-wrong tail driven by a couple GROUPS?")
cw = conf[conf["rmse_fin"]>10]
print(f"  {len(cw)} confidently-wrong (>10ft) wells span "
      f"{cw['tw_group'].nunique()} of {conf['tw_group'].nunique()} confident-subset groups")
print("  top groups by count of confidently-wrong wells:")
print(cw["tw_group"].value_counts().head(5).to_string())
# drop the single biggest contributing group; does the rate persist?
topg = cw["tw_group"].value_counts().index[0]
conf_drop = conf[conf["tw_group"] != topg]
r10d = 100*(conf_drop["rmse_fin"]>10).mean()
wfd  = 100*(conf_drop["rmse_fin"]>conf_drop["rmse_flat"]).mean()
print(f"  drop biggest group {topg}: confident n={len(conf_drop)}  "
      f">10ft={r10d:.1f}%  worse-than-flat={wfd:.1f}%")

# ============================================================
print("\n" + "=" * 72)
print("[ii] OOS check: can a LEAK-FREE model that EXCLUDES knerr predict the")
print("     confidently-wrong wells? If frac_extrap/distance alone catches them")
print("     OOS, the failures are extrap-driven (confound), not 'confident'.")
y_bad = (w["rmse_fin"] > 15).astype(int).values
print(f"  base rate rmse_fin>15 = {y_bad.mean():.3f} ({y_bad.sum()} wells)")
gkf = GroupKFold(n_splits=5)
def oos_auc(feats):
    X = w[feats].values; oof=np.zeros(N)
    for tr,te in gkf.split(X,y_bad,groups):
        m=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,
                                         max_depth=3,random_state=0)
        m.fit(X[tr],y_bad[tr]); oof[te]=m.predict_proba(X[te])[:,1]
    return roc_auc_score(y_bad,oof)
extrap_only = ["frac_extrap","mean_h","max_h","p90_h","md_cross0","nbdist_mean",
               "reach_ratio","nb_maxgap_deg","nbR","nb_area_log","align"]
knerr_only  = ["knerr_min","knerr_wmean","knerr_spread"]
print(f"  OOS AUC  extrap/distance only (NO knerr) = {oos_auc(extrap_only):.3f}")
print(f"  OOS AUC  knerr only                      = {oos_auc(knerr_only):.3f}")
print(f"  OOS AUC  both                            = {oos_auc(extrap_only+knerr_only):.3f}")
# raw single-feature rank AUCs (low knerr expected -> if knerr were calibrated,
# HIGH knerr predicts bad; AUC with raw knerr should be >0.5)
print(f"  raw-rank AUC knerr_min (high->bad?)      = {roc_auc_score(y_bad, w['knerr_min']):.3f}")
print(f"  raw-rank AUC frac_extrap (high->bad?)    = {roc_auc_score(y_bad, w['frac_extrap']):.3f}")

# ============================================================
# FIGURE
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
a=ax[0]
sc=a.scatter(w["knerr_min"], w["rmse_fin"], c=w["frac_extrap"], cmap="viridis",
             s=16, alpha=0.7)
a.axvline(q25, color="k", ls=":", label=f"knerr Q25={q25:.1f}")
a.axhline(15, color="r", ls="--", label="rmse_fin=15")
a.plot([0,40],[0,40],"gray",lw=0.8)
a.set_xlim(0,40); a.set_ylim(0,45)
a.set_xlabel("knerr_min (confident=low)"); a.set_ylabel("rmse_fin (ft)")
a.set_title("confidently-wrong = lower-right\ncolor=frac_extrap (confound check)")
plt.colorbar(sc,ax=a,label="frac_extrap"); a.legend(fontsize=8); a.grid(alpha=.3)

a=ax[1]
cats=["all conf","conf+LOW\nextrap","conf+HIGH\nextrap"]
subs=[conf,conf_low,conf_hi]
r10s=[100*(s["rmse_fin"]>10).mean() for s in subs]
wfs =[100*(s["rmse_fin"]>s["rmse_flat"]).mean() for s in subs]
x=np.arange(len(cats)); width=0.38
a.bar(x-width/2,r10s,width,label=">10ft %",color="C3")
a.bar(x+width/2,wfs,width,label="worse-than-flat %",color="C0")
a.set_xticks(x); a.set_xticklabels(cats); a.set_ylabel("% of confident wells")
a.set_title("Does confidently-wrong survive low-extrap stratum?")
for xi,(v1,v2) in enumerate(zip(r10s,wfs)):
    a.text(xi-width/2,v1+0.3,f"{v1:.0f}",ha="center",fontsize=8)
    a.text(xi+width/2,v2+0.3,f"{v2:.0f}",ha="center",fontsize=8)
a.legend(fontsize=8); a.grid(alpha=.3,axis="y")
plt.tight_layout()
plt.savefig("EXP/exp105/verify_confwrong.png", dpi=110)
print("\nsaved EXP/exp105/verify_confwrong.png")
