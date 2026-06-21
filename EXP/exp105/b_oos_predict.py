"""
exp105 b_oos_predict: HONEST out-of-sample separation of good vs bad UK wells.

Rules:
- ONLY leak-free predictors. ORACLE cols (rmse_*, gain, err_*, *_frac) NEVER as input.
- Everything evaluated OUT-OF-SAMPLE via GroupKFold on tw_group.
- Full 773 wells.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, roc_auc_score, precision_recall_curve
from scipy.stats import spearmanr, pearsonr

rng = np.random.RandomState(0)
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
assert not (set(LEAK) & set(ORACLE))

X = w[LEAK].astype(float).values
groups = w["tw_group"].values
gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(X, groups=groups))

def oos_reg(y, model_fn, scale=False):
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]
        if scale:
            sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        m = model_fn(); m.fit(Xtr, y[tr]); pred[te] = m.predict(Xte)
    # baseline = predict train-mean per fold (proper OOS baseline)
    base = np.full(len(y), np.nan)
    for tr, te in folds:
        base[te] = y[tr].mean()
    r2_model = r2_score(y, pred)
    r2_base = r2_score(y, base)          # ~0 by construction (predict mean)
    # R2 of model relative to predict-mean baseline (standard r2 already does this w/ global mean)
    sp = spearmanr(pred, y).correlation
    return pred, r2_model, sp

def oos_clf(ybin, model_fn, scale=False):
    proba = np.full(len(ybin), np.nan)
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]
        if scale:
            sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        m = model_fn(); m.fit(Xtr, ybin[tr]); proba[te] = m.predict_proba(Xte)[:,1]
    auc = roc_auc_score(ybin, proba)
    return proba, auc

print("="*70)
print("PART 1: OOS REGRESSION of rmse_fin and gain")
print("="*70)

def gbr(): return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                            subsample=0.8, random_state=0)
def ridge(): return Ridge(alpha=10.0)

results_reg = {}
for tgt in ["rmse_fin","gain"]:
    y = w[tgt].values.astype(float)
    p_gb, r2_gb, sp_gb = oos_reg(y, gbr)
    p_ri, r2_ri, sp_ri = oos_reg(y, ridge, scale=True)
    results_reg[tgt] = dict(p_gb=p_gb, y=y)
    print(f"\n[{tgt}]  (baseline=predict-train-mean -> OOS R2=0 by definition)")
    print(f"  GBR   : OOS R2={r2_gb:+.4f}  Spearman(pred,true)={sp_gb:+.4f}")
    print(f"  Ridge : OOS R2={r2_ri:+.4f}  Spearman(pred,true)={sp_ri:+.4f}")

print("\n"+"="*70)
print("PART 2: OOS CLASSIFICATION")
print("="*70)

def gbc(): return GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                                             subsample=0.8, random_state=0)
def logit(): return LogisticRegression(max_iter=2000, C=1.0)

q75 = w["rmse_fin"].quantile(0.75)
tasks = {
    "(a) UK beats flat (gain<0)": (w["gain"].values < 0).astype(int),
    "(b) bad well (rmse_fin top quartile)": (w["rmse_fin"].values >= q75).astype(int),
    "(c) catastrophic (rmse_fin>20)": (w["rmse_fin"].values > 20).astype(int),
}
clf_proba = {}
for name, yb in tasks.items():
    prev = yb.mean()
    pr_gb, auc_gb = oos_clf(yb, gbc)
    pr_lo, auc_lo = oos_clf(yb, logit, scale=True)
    clf_proba[name] = pr_gb
    # operating point: pick threshold giving precision>=2x prevalence (or max F1) -> report recall there
    prec, rec, thr = precision_recall_curve(yb, pr_gb)
    # choose threshold where precision first >= max(2*prev, 0.5)
    tgt_prec = max(2*prev, 0.5) if prev<0.4 else 0.7
    idx = np.where(prec[:-1] >= tgt_prec)[0]
    if len(idx):
        i = idx[0]
        op = f"prec={prec[i]:.3f} recall={rec[i]:.3f} @thr={thr[i]:.3f}"
    else:
        op = f"never reaches prec>={tgt_prec:.2f}"
    print(f"\n{name}  (prevalence={prev:.3f})")
    print(f"  GBC   AUC={auc_gb:.4f}   Logit AUC={auc_lo:.4f}")
    print(f"  GBC operating point (target prec>={tgt_prec:.2f}): {op}")

print("\n"+"="*70)
print("PART 3: OOS PERMUTATION IMPORTANCE (target=rmse_fin, GBR)")
print("="*70)
# OOS permutation: for each fold, fit on train, permute one col in test, measure drop in R2 on pooled
y = w["rmse_fin"].values.astype(float)
base_pred = results_reg["rmse_fin"]["p_gb"]
base_r2 = r2_score(y, base_pred)
NREP = 10
imp = {}
for j, col in enumerate(LEAK):
    drops = []
    for rep in range(NREP):
        pred = np.full(len(y), np.nan)
        for tr, te in folds:
            m = gbr(); m.fit(X[tr], y[tr])
            Xte = X[te].copy()
            rs = np.random.RandomState(rep)
            Xte[:, j] = Xte[rs.permutation(len(te)), j]
            pred[te] = m.predict(Xte)
        drops.append(base_r2 - r2_score(y, pred))
    imp[col] = (np.mean(drops), np.std(drops))
imp_sorted = sorted(imp.items(), key=lambda kv: -kv[1][0])
print(f"base OOS R2 (rmse_fin, GBR) = {base_r2:.4f}")
print("col                    deltaR2(mean +/- std)  [importance = R2 lost when permuted]")
for col,(m,s) in imp_sorted:
    print(f"  {col:20s} {m:+.4f} +/- {s:.4f}")

print("\n"+"="*70)
print("PART 4: CEILING CHECK vs ORACLE rmse_flat (intrinsic difficulty)")
print("="*70)
flat = w["rmse_flat"].values.astype(float)
print("Pearson / Spearman of each leak-free feature with ORACLE rmse_flat:")
corrs = []
for col in LEAK:
    pe = pearsonr(w[col].values.astype(float), flat)[0]
    sp = spearmanr(w[col].values.astype(float), flat).correlation
    corrs.append((col, pe, sp))
for col,pe,sp in sorted(corrs, key=lambda t:-abs(t[2])):
    print(f"  {col:20s} pearson={pe:+.3f} spearman={sp:+.3f}")

# Best leak-free OOS prediction of rmse_fin vs using oracle rmse_flat as predictor of rmse_fin
# (1) leak-free GBR already computed
# (2) oracle: rmse_flat alone (Spearman + simple OOS linear fit)
p_orac = np.full(len(y), np.nan)
for tr,te in folds:
    a,b = np.polyfit(flat[tr], y[tr], 1)
    p_orac[te] = a*flat[te]+b
r2_orac = r2_score(y, p_orac)
sp_orac = spearmanr(p_orac, y).correlation
print(f"\nOOS R2 rmse_fin  -- leak-free GBR     = {base_r2:+.4f}  (Spearman {spearmanr(base_pred,y).correlation:+.3f})")
print(f"OOS R2 rmse_fin  -- ORACLE rmse_flat  = {r2_orac:+.4f}  (Spearman {sp_orac:+.3f})")
# how much intrinsic difficulty is leak-free-recoverable: OOS R2 predicting rmse_flat from leak-free
p_flat = np.full(len(flat), np.nan)
for tr,te in folds:
    m = gbr(); m.fit(X[tr], flat[tr]); p_flat[te]=m.predict(X[te])
r2_flat = r2_score(flat, p_flat)
print(f"OOS R2 predicting ORACLE rmse_flat from leak-free GBR = {r2_flat:+.4f} (Spearman {spearmanr(p_flat,flat).correlation:+.3f})")

# ---------------- FIGURE ----------------
fig, ax = plt.subplots(2,3, figsize=(17,10))

# (0,0) OOS pred vs true rmse_fin
yv = results_reg["rmse_fin"]["y"]; pv = results_reg["rmse_fin"]["p_gb"]
ax[0,0].scatter(yv, pv, s=10, alpha=0.4)
lim=[0,max(yv.max(),pv.max())]; ax[0,0].plot(lim,lim,'r--',lw=1)
ax[0,0].set_xlabel("true rmse_fin"); ax[0,0].set_ylabel("OOS pred")
ax[0,0].set_title(f"OOS rmse_fin  R2={base_r2:+.3f} Sp={spearmanr(pv,yv).correlation:+.2f}")

# (0,1) decile reliability: bin OOS pred into deciles, plot mean true
order=np.argsort(pv); dec=np.array_split(order,10)
mt=[yv[d].mean() for d in dec]; mp=[pv[d].mean() for d in dec]
ax[0,1].plot(mp,mt,'o-'); ax[0,1].plot(lim,lim,'r--',lw=1)
ax[0,1].set_xlabel("mean OOS pred (decile)"); ax[0,1].set_ylabel("mean true rmse_fin")
ax[0,1].set_title("Decile reliability (good/bad separation)")

# (0,2) classification ROC-ish: prevalence vs captured for catastrophic & bad
from sklearn.metrics import roc_curve
for name,col in [("bad (top q)","(b) bad well (rmse_fin top quartile)"),
                 ("catastrophic","(c) catastrophic (rmse_fin>20)"),
                 ("UK beats flat","(a) UK beats flat (gain<0)")]:
    yb = tasks[col]; pr=clf_proba[col]
    fpr,tpr,_=roc_curve(yb,pr)
    ax[0,2].plot(fpr,tpr,label=f"{name} AUC={roc_auc_score(yb,pr):.2f}")
ax[0,2].plot([0,1],[0,1],'k--',lw=0.8); ax[0,2].legend(fontsize=8)
ax[0,2].set_xlabel("FPR"); ax[0,2].set_ylabel("TPR"); ax[0,2].set_title("OOS classification ROC")

# (1,0) permutation importance top 15
top=imp_sorted[:15][::-1]
names=[c for c,_ in top]; vals=[v[0] for _,v in top]; errs=[v[1] for _,v in top]
ax[1,0].barh(names, vals, xerr=errs)
ax[1,0].set_xlabel("OOS deltaR2 (permutation importance)")
ax[1,0].set_title("OOS permutation importance (rmse_fin)")

# (1,1) feature corr with oracle rmse_flat top 15
cs=sorted(corrs,key=lambda t:-abs(t[2]))[:15][::-1]
ax[1,1].barh([c for c,_,_ in cs],[s for _,_,s in cs])
ax[1,1].axvline(0,color='k',lw=0.6)
ax[1,1].set_xlabel("Spearman with ORACLE rmse_flat")
ax[1,1].set_title("Leak-free recoverability of intrinsic difficulty")

# (1,2) ceiling bar
ax[1,2].bar(["leakfree GBR\n->rmse_fin","oracle rmse_flat\n->rmse_fin","leakfree GBR\n->rmse_flat"],
            [base_r2, r2_orac, r2_flat], color=["C0","C3","C2"])
ax[1,2].set_ylabel("OOS R2"); ax[1,2].set_title("Ceiling check")
for i,v in enumerate([base_r2,r2_orac,r2_flat]):
    ax[1,2].text(i, v, f"{v:.2f}", ha="center", va="bottom" if v>=0 else "top")

plt.tight_layout()
plt.savefig("EXP/exp105/b_oos_predict.png", dpi=110)
print("\nsaved EXP/exp105/b_oos_predict.png")
