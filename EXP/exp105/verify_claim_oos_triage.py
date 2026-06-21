"""
Adversarial verification of CLAIM:
 "'UK beats flat' is not separable OOS (almost all wells already beat flat),
  while catastrophic/bad-well triage is moderately usable."
Analyst stats: OOS AUC gain<0=0.539 (prev0.832); catastrophic(rmse_fin>20)=0.753;
  bad-well(top quartile)=0.698. At prec>=0.50: catastrophic recall=0.077, bad recall=0.381.

Independent method:
 - DIFFERENT model: RandomForest (analyst used GradientBoosting)
 - MULTIPLE fold seeds: shuffle groups -> GroupKFold mapping, 8 seeds, report mean+/-std AUC
 - also a second model HistGradientBoosting as cross-check
 - recompute prec>=0.50 recall on pooled OOS proba (each seed) -> distribution
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve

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
assert not (set(LEAK) & set(ORACLE)), "leak!"

X = w[LEAK].astype(float).values
groups_raw = w["tw_group"].values
uniq = np.unique(groups_raw)
print(f"N wells={len(w)}  N tw_groups={len(uniq)}  N features={len(LEAK)}")

q75 = w["rmse_fin"].quantile(0.75)
tasks = {
    "UK_beats_flat(gain<0)": (w["gain"].values < 0).astype(int),
    "bad_well(top_quartile)": (w["rmse_fin"].values >= q75).astype(int),
    "catastrophic(rmse_fin>20)": (w["rmse_fin"].values > 20).astype(int),
}
for n,y in tasks.items():
    print(f"  prevalence {n}: {y.mean():.4f}  (npos={y.sum()})")

def make_folds(seed, nsplits=5):
    """Different fold assignment: shuffle group->fold round-robin by a permutation."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(uniq)
    g2f = {g: i % nsplits for i, g in enumerate(perm)}
    fold_id = np.array([g2f[g] for g in groups_raw])
    folds = []
    for k in range(nsplits):
        te = np.where(fold_id == k)[0]
        tr = np.where(fold_id != k)[0]
        if len(te) and len(np.unique(y_all[te])) and y_all[tr].sum() > 0:
            folds.append((tr, te))
    return folds

def rf():
    return RandomForestClassifier(n_estimators=400, max_depth=None, min_samples_leaf=5,
                                  max_features="sqrt", n_jobs=-1, random_state=0)
def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          max_depth=3, random_state=0)

def oos_clf(y, folds, model_fn):
    proba = np.full(len(y), np.nan)
    for tr, te in folds:
        m = model_fn(); m.fit(X[tr], y[tr]); proba[te] = m.predict_proba(X[te])[:,1]
    ok = ~np.isnan(proba)
    return proba, ok

def recall_at_prec(y, proba, ok, target=0.50):
    yb = y[ok]; pr = proba[ok]
    prec, rec, thr = precision_recall_curve(yb, pr)
    idx = np.where(prec[:-1] >= target)[0]
    if len(idx) == 0:
        return np.nan
    # best recall among thresholds achieving prec>=target
    return rec[idx].max()

SEEDS = list(range(8))
summary = {}
for name, y_all in tasks.items():
    aucs_rf, aucs_hgb, recs = [], [], []
    for s in SEEDS:
        folds = make_folds(s, nsplits=5)
        # RF
        pr, ok = oos_clf(y_all, folds, rf)
        aucs_rf.append(roc_auc_score(y_all[ok], pr[ok]))
        recs.append(recall_at_prec(y_all, pr, ok, 0.50))
        # HGB cross-check (fewer seeds for speed: first 4)
        if s < 4:
            prh, okh = oos_clf(y_all, folds, hgb)
            aucs_hgb.append(roc_auc_score(y_all[okh], prh[okh]))
    summary[name] = dict(rf=np.array(aucs_rf), hgb=np.array(aucs_hgb), rec=np.array(recs))
    print(f"\n=== {name} ===")
    print(f"  RF  OOS AUC over {len(SEEDS)} seeds: mean={np.mean(aucs_rf):.4f}  "
          f"std={np.std(aucs_rf):.4f}  min={np.min(aucs_rf):.4f}  max={np.max(aucs_rf):.4f}")
    print(f"  HGB OOS AUC over {len(aucs_hgb)} seeds: mean={np.mean(aucs_hgb):.4f}  std={np.std(aucs_hgb):.4f}")
    rr = np.array(recs); rr_valid = rr[~np.isnan(rr)]
    print(f"  recall@prec>=0.50 (RF) over seeds: mean={np.nanmean(rr):.4f}  "
          f"std={np.nanstd(rr):.4f}  range=[{np.nanmin(rr) if len(rr_valid) else np.nan:.4f},"
          f"{np.nanmax(rr) if len(rr_valid) else np.nan:.4f}]  "
          f"n_seeds_reaching_prec0.5={len(rr_valid)}/{len(SEEDS)}")

# Figure
fig, ax = plt.subplots(1,2, figsize=(13,5))
names = list(summary.keys())
xpos = np.arange(len(names))
rf_means = [summary[n]['rf'].mean() for n in names]
rf_stds  = [summary[n]['rf'].std() for n in names]
analyst = {"UK_beats_flat(gain<0)":0.539,"bad_well(top_quartile)":0.698,"catastrophic(rmse_fin>20)":0.753}
ax[0].bar(xpos-0.18, rf_means, width=0.34, yerr=rf_stds, capsize=4, label="my RF (8 seeds)", color="C0")
ax[0].bar(xpos+0.18, [analyst[n] for n in names], width=0.34, label="analyst GBC", color="C3", alpha=0.8)
ax[0].axhline(0.5, color="k", lw=0.6, ls="--")
ax[0].set_xticks(xpos); ax[0].set_xticklabels([n.split("(")[0] for n in names], rotation=12, fontsize=9)
ax[0].set_ylabel("OOS AUC"); ax[0].set_title("OOS AUC: my recompute vs analyst"); ax[0].legend(fontsize=8)
for i,(m,s) in enumerate(zip(rf_means,rf_stds)):
    ax[0].text(i-0.18, m+s+0.005, f"{m:.3f}", ha="center", fontsize=8)

# recall@prec0.5 distribution
data = [summary[n]['rec'][~np.isnan(summary[n]['rec'])] for n in names]
data = [d if len(d) else np.array([0.0]) for d in data]
ax[1].boxplot(data, labels=[n.split("(")[0] for n in names])
anr = {"UK_beats_flat":None,"bad_well":0.381,"catastrophic":0.077}
for i,n in enumerate(names):
    key=n.split("(")[0]
    if anr.get(key) is not None:
        ax[1].scatter([i+1],[anr[key]], color="C3", zorder=5, label="analyst" if i==1 else None)
ax[1].set_ylabel("recall @ prec>=0.50 (RF, per seed)")
ax[1].set_title("Recall at precision>=0.50"); ax[1].legend(fontsize=8)
ax[1].tick_params(axis='x', rotation=12)
plt.tight_layout(); plt.savefig("EXP/exp105/verify_claim_oos_triage.png", dpi=110)
print("\nsaved EXP/exp105/verify_claim_oos_triage.png")
