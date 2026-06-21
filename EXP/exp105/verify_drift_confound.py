"""Confound controls for the max_absdrift_pred claim. LENS=confound."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
N = len(w); groups = w["tw_group"].values
y = (w["rmse_fin"] > 15).astype(int).values
KN = ["knerr_min","knerr_wmean","knerr_spread"]
gkf = GroupKFold(5)

def oos(feats, seed=0):
    X = w[feats].values; oof = np.zeros(N)
    for tr,te in gkf.split(X,y,groups):
        m=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_depth=3,random_state=seed)
        m.fit(X[tr],y[tr]); oof[te]=m.predict_proba(X[te])[:,1]
    return roc_auc_score(y,oof)

print("=== (C) is max_absdrift_pred a distance/extrap proxy? spearman ===")
for f in ["frac_extrap","max_h","mean_h","p90_h","reach_ratio","nbdist_mean",
          "md_len","n_eval","knerr_min","dip_pred","mean_drift_pred"]:
    print(f"  rho(max_absdrift_pred,{f:14s})={spearmanr(w['max_absdrift_pred'],w[f])[0]:+.3f}")
print(f"  rho(max_absdrift_pred,rmse_fin[oracle])={spearmanr(w['max_absdrift_pred'],w['rmse_fin'])[0]:+.3f}")
print(f"  rho(frac_extrap,      rmse_fin[oracle])={spearmanr(w['frac_extrap'],w['rmse_fin'])[0]:+.3f}")

print("\n=== (D) partial: does drift lift ON TOP of knerr+DIST block? ===")
DIST=["frac_extrap","max_h","p90_h","reach_ratio","nbdist_mean","nb_maxgap_deg","nbR"]
a0=oos(KN+DIST); a1=oos(KN+DIST+["max_absdrift_pred"])
print(f"  knerr+DIST           = {a0:.3f}")
print(f"  knerr+DIST+drift     = {a1:.3f}  lift {a1-a0:+.3f}")
print(f"  knerr+drift (no DIST)= {oos(KN+['max_absdrift_pred']):.3f}")
print(f"  knerr only           = {oos(KN):.3f}")

print("\n=== (E) drop-top-bad-group jackknife: is lift from a few groups? ===")
bad_by_grp = w[y==1].groupby("tw_group").size().sort_values(ascending=False)
print("  top groups by #bad:", dict(bad_by_grp.head(5)))
def lift_excl(dg):
    mask=~np.isin(groups,dg); sub=w[mask].reset_index(drop=True)
    g=sub["tw_group"].values; ys=(sub["rmse_fin"]>15).astype(int).values; nn=len(sub)
    def _a(feats):
        X=sub[feats].values; oof=np.zeros(nn)
        for tr,te in GroupKFold(5).split(X,ys,g):
            m=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,max_depth=3,random_state=0)
            m.fit(X[tr],ys[tr]); oof[te]=m.predict_proba(X[te])[:,1]
        return roc_auc_score(ys,oof)
    return _a(KN),_a(KN+["max_absdrift_pred"]),ys.sum(),nn
for k in [1,2,3]:
    dg=bad_by_grp.head(k).index.values
    a0,a1,nb,nn=lift_excl(dg)
    print(f"  drop top-{k} {list(dg)} (n={nn},nbad={nb}): knerr {a0:.3f} -> +drift {a1:.3f} lift {a1-a0:+.3f}")

print("\n=== (F) oracle-leak sanity ===")
ORACLE={"rmse_raw","rmse_fin","rmse_flat","gain","err_bias","err_trend","err_scatter",
        "err_lin_r2","level_frac","drift_frac","scatter_frac"}
allf=set(KN+["max_absdrift_pred","frac_extrap","gr_tw_rmse_known"])
print("  oracle in predictors:", sorted(allf & ORACLE) or "NONE (clean)")

# ---- figure ----
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
fig,ax=plt.subplots(1,2,figsize=(13,5))
a=ax[0]
labs=["knerr\nonly","knerr\n+DIST","knerr+DIST\n+drift","knerr\n+drift"]
vals=[oos(KN),oos(KN+DIST),oos(KN+DIST+["max_absdrift_pred"]),oos(KN+["max_absdrift_pred"])]
a.bar(labs,vals,color=["C0","C1","C2","C3"])
a.axhline(0.681,color="k",ls=":",label="knerr only (analyst 0.681)")
for i,v in enumerate(vals): a.text(i,v+0.005,f"{v:.3f}",ha="center")
a.set_ylim(0.5,0.85); a.set_ylabel("OOS AUC (rmse_fin>15)")
a.set_title("(D) drift survives controlling for distance/extrap block")
a.legend(fontsize=8); a.grid(alpha=0.3,axis="y")
a=ax[1]
sc=a.scatter(w["frac_extrap"],w["max_absdrift_pred"],c=y,cmap="coolwarm",s=14,alpha=0.6)
a.set_xlabel("frac_extrap"); a.set_ylabel("max_absdrift_pred")
a.set_title(f"(C) drift vs extrap (rho={spearmanr(w['frac_extrap'],w['max_absdrift_pred'])[0]:.2f})\nred=bad well (rmse_fin>15)")
a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("EXP/exp105/verify_drift_confound.png",dpi=110)
print("saved EXP/exp105/verify_drift_confound.png")
