"""
Independent adversarial verification of CLAIM:
"Per-well UK accuracy is predictable OOS but weakly; predicting gain is easier
 than predicting rmse_fin."
Analyst: GroupKFold(tw_group,5): rmse_fin GBR=+0.156 / Ridge=+0.204;
         gain GBR=+0.388 / Ridge=+0.255. Spearman 0.39-0.46.

My independent take, DIFFERENT from analyst:
 - DIFFERENT models: RandomForest, ElasticNet, plus reproduce GBR/Ridge as sanity.
 - DIFFERENT fold assignment: shuffle groups with MANY seeds; report
   distribution of OOS R2 across seeds (stability, not a lucky split).
 - DIFFERENT split count: also try 4-fold and 10-fold.
 - Leak audit: confirm gain = rmse_fin - rmse_flat, and that NO oracle col is in X.
"""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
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
ORACLE = ["rmse_raw","rmse_fin","rmse_flat","gain","err_bias","err_trend","err_scatter",
          "err_lin_r2","level_frac","drift_frac","scatter_frac"]
assert not (set(LEAK) & set(ORACLE)), "LEAK/ORACLE overlap!"
print("leak audit: no oracle col in predictors -> OK")
print("gain==rmse_fin-rmse_flat exact:",
      np.allclose(w["gain"], w["rmse_fin"]-w["rmse_flat"]))

X = w[LEAK].astype(float).values
groups = w["tw_group"].values
ngrp = len(np.unique(groups))
print(f"n_wells={len(w)} n_groups={ngrp}")

def make_folds(groups, nsplits, seed):
    """GroupKFold but with shuffled group->fold assignment (sklearn GroupKFold is deterministic)."""
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(uniq)
    fold_of = {g: i % nsplits for i, g in enumerate(perm)}
    assign = np.array([fold_of[g] for g in groups])
    folds = []
    for f in range(nsplits):
        te = np.where(assign == f)[0]
        tr = np.where(assign != f)[0]
        folds.append((tr, te))
    return folds

def oos(y, X, folds, model_fn, scale=False):
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]
        if scale:
            sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        m = model_fn(); m.fit(Xtr, y[tr]); pred[te] = m.predict(Xte)
    return r2_score(y, pred), spearmanr(pred, y).correlation

def gbr():  return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                             subsample=0.8, random_state=0)
def ridge():return Ridge(alpha=10.0)
def rf():   return RandomForestRegressor(n_estimators=400, max_depth=None, min_samples_leaf=5,
                                         random_state=0, n_jobs=-1)
def enet(): return ElasticNet(alpha=0.5, l1_ratio=0.3, max_iter=5000)

print("\n=== A) Reproduce analyst exactly (sklearn GroupKFold, 5 folds) ===")
gkf = GroupKFold(n_splits=5)
folds_det = list(gkf.split(X, groups=groups))
for tgt in ["rmse_fin","gain"]:
    y = w[tgt].values.astype(float)
    r2g,spg = oos(y,X,folds_det,gbr)
    r2r,spr = oos(y,X,folds_det,ridge,scale=True)
    print(f"  {tgt:9s} GBR R2={r2g:+.4f} Sp={spg:+.3f} | Ridge R2={r2r:+.4f} Sp={spr:+.3f}")

print("\n=== B) DIFFERENT models (RandomForest, ElasticNet), sklearn 5-fold ===")
for tgt in ["rmse_fin","gain"]:
    y = w[tgt].values.astype(float)
    r2f,spf = oos(y,X,folds_det,rf)
    r2e,spe = oos(y,X,folds_det,enet,scale=True)
    print(f"  {tgt:9s} RF  R2={r2f:+.4f} Sp={spf:+.3f} | ENet R2={r2e:+.4f} Sp={spe:+.3f}")

print("\n=== C) STABILITY across 20 shuffled fold assignments (5-fold), GBR & Ridge ===")
for tgt in ["rmse_fin","gain"]:
    y = w[tgt].values.astype(float)
    rg, rr = [], []
    for seed in range(20):
        fs = make_folds(groups, 5, seed)
        rg.append(oos(y,X,fs,gbr)[0])
        rr.append(oos(y,X,fs,ridge,scale=True)[0])
    rg=np.array(rg); rr=np.array(rr)
    print(f"  {tgt:9s} GBR  R2 mean={rg.mean():+.4f} sd={rg.std():.4f} "
          f"min={rg.min():+.4f} max={rg.max():+.4f} frac>0={(rg>0).mean():.2f}")
    print(f"  {tgt:9s} Ridge R2 mean={rr.mean():+.4f} sd={rr.std():.4f} "
          f"min={rr.min():+.4f} max={rr.max():+.4f} frac>0={(rr>0).mean():.2f}")

print("\n=== D) Different split counts (4-fold and 10-fold), GBR, mean over 10 seeds ===")
for ns in [4,10]:
    for tgt in ["rmse_fin","gain"]:
        y = w[tgt].values.astype(float)
        rs=[oos(y,X,make_folds(groups,ns,s),gbr)[0] for s in range(10)]
        rs=np.array(rs)
        print(f"  nsplits={ns:2d} {tgt:9s} GBR R2 mean={rs.mean():+.4f} sd={rs.std():.4f}")

print("\n=== E) Direct comparison: is gain genuinely easier than rmse_fin? ===")
print("  (paired across 20 shuffled 5-fold seeds, GBR)")
dg=[]
for seed in range(20):
    fs = make_folds(groups,5,seed)
    rfin = oos(w["rmse_fin"].values.astype(float),X,fs,gbr)[0]
    rgn  = oos(w["gain"].values.astype(float),X,fs,gbr)[0]
    dg.append(rgn-rfin)
dg=np.array(dg)
print(f"  mean(R2_gain - R2_rmse_fin) = {dg.mean():+.4f}  sd={dg.std():.4f}  "
      f"frac(gain easier)={(dg>0).mean():.2f}")
