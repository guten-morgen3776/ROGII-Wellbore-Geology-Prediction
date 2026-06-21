"""
Adversarial verification of claim:
"Most intrinsic difficulty is irreducible leak-free: oracle rmse_flat predicts
 rmse_fin far better than any leak-free model, and leak-free recovery of rmse_flat
 runs almost entirely through max_absdrift_pred."

Independent method choices vs analyst:
- Analyst used GroupKFold (unshuffled, n=5) + GradientBoostingRegressor.
- Here: shuffled GroupKFold via multiple random seeds (manual group-shuffle), n_splits=5,
  AND a 2nd model family: RandomForest + ElasticNet (NOT GBR) to test model-robustness.
- Stability: report OOS R2 across 5 different fold seeds (mean +/- std + range).
- Independent Spearman recompute with leave-one-out style? -> just direct full-sample
  spearman (these are descriptive, not OOS; the OOS part is the GBR->rmse_flat recovery).
- Also: drop max_absdrift_pred from the leak-free set and re-measure OOS R2 of rmse_flat
  recovery, to test the "almost entirely through max_absdrift_pred" mechanism claim.
"""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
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

groups = w["tw_group"].values
ugroups = np.unique(groups)
y_fin  = w["rmse_fin"].values.astype(float)
y_flat = w["rmse_flat"].values.astype(float)

def shuffled_group_folds(seed, n_splits=5):
    """Assign whole groups to folds randomly (different from sklearn GroupKFold order)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(ugroups)
    fold_of_group = {g: i % n_splits for i, g in enumerate(perm)}
    fold_id = np.array([fold_of_group[g] for g in groups])
    folds = []
    for k in range(n_splits):
        te = np.where(fold_id == k)[0]
        tr = np.where(fold_id != k)[0]
        folds.append((tr, te))
    return folds

def rf():  # different model family than analyst's GBR
    return RandomForestRegressor(n_estimators=400, max_depth=6, min_samples_leaf=5,
                                 max_features=0.5, random_state=0, n_jobs=-1)

def oos_r2_model(X, y, folds, scale=False):
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]
        if scale:
            sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
            m = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)
        else:
            m = rf()
        m.fit(Xtr, y[tr]); pred[te] = m.predict(Xte)
    return r2_score(y, pred), spearmanr(pred, y).correlation, pred

def oos_r2_oracle_linear(y, folds):
    """rmse_flat (oracle) as single predictor of rmse_fin via per-fold linear fit."""
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        a, b = np.polyfit(y_flat[tr], y[tr], 1)
        pred[te] = a * y_flat[te] + b
    return r2_score(y, pred), spearmanr(pred, y).correlation

Xfull = w[LEAK].astype(float).values
# leak-free set WITHOUT max_absdrift_pred (mechanism test)
LEAK_no_drift = [c for c in LEAK if c != "max_absdrift_pred"]
Xnd = w[LEAK_no_drift].astype(float).values
# ONLY max_absdrift_pred
Xonly = w[["max_absdrift_pred"]].astype(float).values

seeds = [11, 23, 37, 51, 77]
print("="*72)
print("STABILITY ACROSS 5 SHUFFLED GROUP-FOLD SEEDS (model=RandomForest, not GBR)")
print("="*72)

res = {k: [] for k in ["lf_fin_rf","lf_fin_en","orac_fin",
                       "lf_flat_rf","lf_flat_nodrift_rf","lf_flat_only_drift",
                       "lf_flat_en"]}
sp_res = {k: [] for k in ["lf_fin_rf","orac_fin","lf_flat_rf"]}

for s in seeds:
    folds = shuffled_group_folds(s)
    r, sp, _ = oos_r2_model(Xfull, y_fin, folds);            res["lf_fin_rf"].append(r); sp_res["lf_fin_rf"].append(sp)
    r2, _, _ = oos_r2_model(Xfull, y_fin, folds, scale=True);res["lf_fin_en"].append(r2)
    ro, spo  = oos_r2_oracle_linear(y_fin, folds);           res["orac_fin"].append(ro); sp_res["orac_fin"].append(spo)
    rf1, spf,_ = oos_r2_model(Xfull, y_flat, folds);         res["lf_flat_rf"].append(rf1); sp_res["lf_flat_rf"].append(spf)
    rnd,_,_  = oos_r2_model(Xnd,   y_flat, folds);           res["lf_flat_nodrift_rf"].append(rnd)
    rod,_,_  = oos_r2_model(Xonly, y_flat, folds);           res["lf_flat_only_drift"].append(rod)
    ren,_,_  = oos_r2_model(Xfull, y_flat, folds, scale=True);res["lf_flat_en"].append(ren)

def summ(name, key):
    a = np.array(res[key])
    print(f"  {name:42s} OOS R2 = {a.mean():+.4f} +/- {a.std():.4f}  range[{a.min():+.4f},{a.max():+.4f}]")

print("\n-- Predict rmse_fin --")
summ("leak-free RF", "lf_fin_rf")
summ("leak-free ElasticNet", "lf_fin_en")
summ("ORACLE rmse_flat (linear)", "orac_fin")
print("\n-- Predict rmse_flat (leak-free recovery of intrinsic difficulty) --")
summ("leak-free RF (all feats)", "lf_flat_rf")
summ("leak-free RF (DROP max_absdrift_pred)", "lf_flat_nodrift_rf")
summ("ONLY max_absdrift_pred (RF)", "lf_flat_only_drift")
summ("leak-free ElasticNet (all feats)", "lf_flat_en")

print("\nSpearman(OOS pred,true) means:")
for k in sp_res:
    print(f"  {k:18s} {np.mean(sp_res[k]):+.3f}")

print("\n"+"="*72)
print("FULL-SAMPLE Spearman of each leak-free feat with ORACLE rmse_flat (descriptive)")
print("="*72)
corrs = []
for col in LEAK:
    sp = spearmanr(w[col].values.astype(float), y_flat).correlation
    pe = pearsonr(w[col].values.astype(float), y_flat)[0]
    corrs.append((col, pe, sp))
for col, pe, sp in sorted(corrs, key=lambda t: -abs(t[2]))[:12]:
    print(f"  {col:20s} spearman={sp:+.3f}  pearson={pe:+.3f}")

print("\nknerr family spearman w/ rmse_flat:")
for col in ["knerr_min","knerr_wmean","knerr_spread","knerr_nforms"]:
    print(f"  {col:14s} {spearmanr(w[col].values.astype(float), y_flat).correlation:+.4f}")
print(f"frac_extrap spearman: {spearmanr(w['frac_extrap'].values.astype(float), y_flat).correlation:+.4f}")
print(f"max_absdrift_pred spearman: {spearmanr(w['max_absdrift_pred'].values.astype(float), y_flat).correlation:+.4f}")
