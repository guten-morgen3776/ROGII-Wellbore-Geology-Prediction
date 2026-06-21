"""
Adversarial verification of CLAIM (skeptic):
  "max_absdrift_pred best catches confidently-wrong (rmse_fin>15); knerr+drift lifts
   OOS AUC most (knerr 0.681 -> +drift 0.777 ~= all 0.774; single drift 0.764 >
   knerr_min 0.721)."
DIFFERENT method: StratifiedGroupKFold shuffle over MANY seeds (analyst used
deterministic GroupKFold = single split, never tested fold-seed stability) +
2nd classifier (logistic). Unbuffered, incremental.
"""
import sys, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

def P(*a):
    print(*a); sys.stdout.flush()

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
N = len(w); groups = w["tw_group"].values
y = (w["rmse_fin"] > 15).astype(int).values
P(f"N={N}  base rate rmse_fin>15 = {y.mean():.3f} ({y.sum()} wells)  groups={w.tw_group.nunique()}")

knerr3 = ["knerr_min","knerr_wmean","knerr_spread"]
LEAKFREE = ["knerr_min","knerr_wmean","knerr_spread","frac_extrap","max_h","p90_h",
            "max_absdrift_pred","mean_drift_pred","dip_pred","nbR","align",
            "nb_maxgap_deg","nb_area_log","reach_ratio","gr_tw_rmse_known",
            "gr_tw_corr_known","group_size","n_eval"]

P("\n--- single-feature raw-rank AUC (no model, fully OOS, sign-corrected) ---")
for f in ["knerr_min","gr_tw_rmse_known","frac_extrap","max_absdrift_pred",
          "mean_drift_pred","dip_pred","knerr_wmean"]:
    a = roc_auc_score(y, w[f].values); a = max(a, 1-a)
    P(f"  {f:20s} rank-AUC = {a:.3f}")

feat_sets = {
    "knerr3":             knerr3,
    "knerr3+drift":       knerr3 + ["max_absdrift_pred"],
    "knerr3+frac_extrap": knerr3 + ["frac_extrap"],
    "knerr3+gr_tw":       knerr3 + ["gr_tw_rmse_known"],
    "knerr3+mean_drift":  knerr3 + ["mean_drift_pred"],
    "drift_only":         ["max_absdrift_pred"],
    "knerr_min_only":     ["knerr_min"],
    "ALL_leakfree":       LEAKFREE,
}
SEEDS = [0,1,2,3,4,5]

def oof_auc(feats, seed, clf_kind):
    X = w[feats].values; oof = np.zeros(N)
    sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in sp.split(X, y, groups):
        if clf_kind == "hgb":
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                               max_depth=3, random_state=seed)
        else:
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, C=1.0))
        m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:,1]
    return roc_auc_score(y, oof)

for clf_kind in ["hgb","logistic"]:
    P(f"\n=== OOS AUC, clf={clf_kind}, StratifiedGroupKFold shuffle x{len(SEEDS)} seeds ===")
    P(f"  {'feat_set':22s} {'mean':>6s} {'std':>6s} {'min':>6s} {'max':>6s}")
    for name, fs in feat_sets.items():
        aucs = np.array([oof_auc(fs, s, clf_kind) for s in SEEDS])
        P(f"  {name:22s} {aucs.mean():6.3f} {aucs.std():6.3f} {aucs.min():6.3f} {aucs.max():6.3f}")

P("\n=== reproduce analyst exact: GroupKFold(5) deterministic, HGB ===")
gkf = GroupKFold(n_splits=5)
def oof_auc_det(feats):
    X = w[feats].values; oof = np.zeros(N)
    for tr, te in gkf.split(X, y, groups):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                           max_depth=3, random_state=0)
        m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:,1]
    return roc_auc_score(y, oof)
for name, fs in feat_sets.items():
    P(f"  {name:22s} OOS AUC = {oof_auc_det(fs):.3f}")
P("\nDONE")
