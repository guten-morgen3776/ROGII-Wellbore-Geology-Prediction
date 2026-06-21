"""
Adversarial verification of CLAIM:
 "Per-well UK accuracy is predictable OUT-OF-SAMPLE but weakly;
  predicting gain is easier than predicting rmse_fin."
Analyst stat: GKF(tw_group,5) OOS R2 rmse_fin GBR=+0.156/Ridge=+0.204 ; gain GBR=+0.388/Ridge=+0.255

LENS = confound. Independent recompute + hunt confound/leakage/regression-to-mean.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import spearmanr, pearsonr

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

X = w[LEAK].astype(float).values
groups = w["tw_group"].values

def gbr(): return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                            subsample=0.8, random_state=0)
def ridge(): return Ridge(alpha=10.0)

def oos_pred(y, Xin, model_fn, folds, scale=False):
    pred=np.full(len(y),np.nan)
    for tr,te in folds:
        Xtr,Xte=Xin[tr],Xin[te]
        if scale:
            sc=StandardScaler().fit(Xtr); Xtr,Xte=sc.transform(Xtr),sc.transform(Xte)
        m=model_fn(); m.fit(Xtr,y[tr]); pred[te]=m.predict(Xte)
    return pred

# ---------- STEP 0: reproduce headline ----------
gkf=GroupKFold(n_splits=5); folds=list(gkf.split(X,groups=groups))
print("="*72); print("STEP 0  REPRODUCE headline (GKF tw_group 5-fold)"); print("="*72)
repro={}
for tgt in ["rmse_fin","gain"]:
    y=w[tgt].values.astype(float)
    pg=oos_pred(y,X,gbr,folds); pr=oos_pred(y,X,ridge,folds,scale=True)
    repro[tgt]=pg
    print(f"[{tgt:9s}] GBR R2={r2_score(y,pg):+.4f} Sp={spearmanr(pg,y).correlation:+.3f} | "
          f"Ridge R2={r2_score(y,pr):+.4f} Sp={spearmanr(pr,y).correlation:+.3f}")

# ---------- STEP 1: gain decomposition. gain=rmse_fin-rmse_flat ----------
# Is gain "easier" only because gain has LOWER VARIANCE / different scale? R2 is variance-normalized,
# so check: does predicting gain really beat predicting rmse_fin in *rank* (spearman) and per-group?
print("\n"+"="*72); print("STEP 1  Is gain genuinely more predictable, or scale artifact?"); print("="*72)
print(f" std(rmse_fin)={w['rmse_fin'].std():.3f}  std(gain)={w['gain'].std():.3f}  std(rmse_flat)={w['rmse_flat'].std():.3f}")
print(f" corr(rmse_fin, rmse_flat)={pearsonr(w['rmse_fin'],w['rmse_flat'])[0]:+.3f}")
print(f" corr(gain,     rmse_flat)={pearsonr(w['gain'],w['rmse_flat'])[0]:+.3f}")
# decompose pred error: MSE_pred(target) vs Var(target). The R2 difference can come from the
# rmse_flat component which is intrinsic difficulty.

# ---------- STEP 2: LEAKAGE check -- does ORACLE rmse_flat sneak in via leak-free features? ----------
print("\n"+"="*72); print("STEP 2  Does intrinsic difficulty (ORACLE rmse_flat) leak via leak-free X?"); print("="*72)
flat=w["rmse_flat"].values.astype(float)
p_flat=oos_pred(flat,X,gbr,folds)
r2_flat=r2_score(flat,p_flat)
print(f" OOS R2 predicting ORACLE rmse_flat from leak-free X (GBR) = {r2_flat:+.4f} Sp={spearmanr(p_flat,flat).correlation:+.3f}")
# top leak-free correlates with rmse_flat
cs=sorted([(c,spearmanr(w[c],flat).correlation) for c in LEAK], key=lambda t:-abs(t[1]))[:6]
print(" top leak-free <-> rmse_flat (Spearman):", ", ".join(f"{c}={s:+.2f}" for c,s in cs))

# ---------- STEP 3: CONFOUND -- is the OOS gain just a couple of groups? drop top groups by |gain| ----------
print("\n"+"="*72); print("STEP 3  Robustness: drop influential groups / change fold seed"); print("="*72)
# group-level contribution to gain R2: compute per-group SS contribution to OOS residual reduction
for tgt in ["rmse_fin","gain"]:
    y=w[tgt].values.astype(float)
    pg=repro[tgt]
    ybar=y.mean()
    # per group: (baseline SSE) and (model SSE)
    gdf=pd.DataFrame({"g":groups,"y":y,"p":pg})
    rows=[]
    for g,sub in gdf.groupby("g"):
        sse_base=((sub.y-ybar)**2).sum()
        sse_mod=((sub.y-sub.p)**2).sum()
        rows.append((g,len(sub),sse_base-sse_mod))  # positive = group helps R2
    gr=pd.DataFrame(rows,columns=["g","n","contrib"]).sort_values("contrib",ascending=False)
    tot=gr.contrib.sum()
    top3=gr.head(3).contrib.sum()
    print(f"[{tgt:9s}] total R2-num={tot:.1f}; top-3 groups contribute {100*top3/tot:.1f}% "
          f"(groups {list(gr.head(3).g)})")

# Re-run with multiple fold shufflings (GroupShuffle-like by permuting group->fold assignment)
print("\n  -- multi-seed GroupKFold (shuffle group order) GBR OOS R2 --")
uniq=np.unique(groups)
for tgt in ["rmse_fin","gain"]:
    y=w[tgt].values.astype(float); r2s=[]
    for seed in range(8):
        rs=np.random.RandomState(seed); perm=rs.permutation(uniq)
        g2f={g:(i%5) for i,g in enumerate(perm)}
        foldid=np.array([g2f[g] for g in groups])
        fs=[(np.where(foldid!=k)[0],np.where(foldid==k)[0]) for k in range(5)]
        p=oos_pred(y,X,gbr,fs); r2s.append(r2_score(y,p))
    print(f"   {tgt:9s}: mean R2={np.mean(r2s):+.4f}  std={np.std(r2s):.4f}  min={min(r2s):+.4f} max={max(r2s):+.4f}")

# ---------- STEP 4: drop top-contributing groups, does gain>rmse_fin survive? ----------
print("\n"+"="*72); print("STEP 4  Drop top-3 contributing groups, recompute (each target's own folds)"); print("="*72)
for tgt in ["rmse_fin","gain"]:
    y=w[tgt].values.astype(float); pg=repro[tgt]; ybar=y.mean()
    gdf=pd.DataFrame({"g":groups,"y":y,"p":pg})
    contrib={g:(((sub.y-ybar)**2).sum()-((sub.y-sub.p)**2).sum()) for g,sub in gdf.groupby("g")}
    top3=sorted(contrib,key=lambda k:-contrib[k])[:3]
    keep=~np.isin(groups,top3)
    Xk=X[keep]; yk=y[keep]; gk=groups[keep]
    fk=list(GroupKFold(5).split(Xk,groups=gk))
    pk=oos_pred(yk,Xk,gbr,fk)
    print(f"[{tgt:9s}] drop top3 groups -> OOS R2={r2_score(yk,pk):+.4f} (n={keep.sum()})")

# ---------- STEP 5: PARTIAL -- predict gain after removing intrinsic-difficulty (rmse_flat) info ----------
# If gain R2 is real signal (UK skill) not just intrinsic difficulty: residualize gain on rmse_flat
# is illegal (oracle). Instead: does leak-free X predict gain BETTER than it predicts rmse_fin
# even though both share the rmse_flat term? Quantify in COMMON UNITS: RMSE of OOS pred (ft).
print("\n"+"="*72); print("STEP 5  Common-units: OOS prediction RMSE (ft) -- the absolute skill"); print("="*72)
for tgt in ["rmse_fin","gain"]:
    y=w[tgt].values.astype(float); pg=repro[tgt]
    rmse_pred=np.sqrt(((y-pg)**2).mean())
    rmse_base=np.sqrt(((y-y.mean())**2).mean())
    print(f"[{tgt:9s}] OOS pred RMSE={rmse_pred:.3f}ft  baseline(std)={rmse_base:.3f}ft  reduction={100*(1-rmse_pred/rmse_base):.1f}%")

# ---------- FIGURE ----------
fig,ax=plt.subplots(1,3,figsize=(16,5))
for i,tgt in enumerate(["rmse_fin","gain"]):
    y=w[tgt].values.astype(float); pg=repro[tgt]
    ax[i].scatter(y,pg,s=9,alpha=0.4)
    lim=[min(y.min(),pg.min()),max(y.max(),pg.max())]; ax[i].plot(lim,lim,'r--',lw=1)
    ax[i].set_xlabel(f"true {tgt}"); ax[i].set_ylabel("OOS pred")
    ax[i].set_title(f"{tgt} OOS R2={r2_score(y,pg):+.3f} Sp={spearmanr(pg,y).correlation:+.2f}")
# multi-seed dispersion
ax[2].set_title("multi-seed GKF OOS R2 (8 seeds)")
data=[]
for tgt in ["rmse_fin","gain"]:
    y=w[tgt].values.astype(float); r2s=[]
    for seed in range(8):
        rs=np.random.RandomState(seed); perm=rs.permutation(uniq)
        g2f={g:(j%5) for j,g in enumerate(perm)}
        foldid=np.array([g2f[g] for g in groups])
        fs=[(np.where(foldid!=k)[0],np.where(foldid==k)[0]) for k in range(5)]
        p=oos_pred(y,X,gbr,fs); r2s.append(r2_score(y,p))
    data.append(r2s)
ax[2].boxplot(data,labels=["rmse_fin","gain"]); ax[2].axhline(0,color='k',lw=0.6)
ax[2].set_ylabel("OOS R2")
plt.tight_layout(); plt.savefig("EXP/exp105/verify_oos_confound.png",dpi=110)
print("\nsaved EXP/exp105/verify_oos_confound.png")
