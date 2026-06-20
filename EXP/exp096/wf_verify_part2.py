"""
Part 2: probe discrepancies + the deeper adversarial question.
1. Does the headline "R2 0.062 -> 0.431" reproduce? What base feature set gives 0.062?
2. Is frac_seed_div a legitimate PREDICTOR or just a restatement of the OUTCOME (circular)?
3. Reconcile the prior agent's exact quartile numbers vs mine.
"""
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv')
y = df['pf_rmse'].values

def std(a):
    a = np.asarray(a, float); return (a-a.mean())/a.std()
def r2_ols(cols, target=y):
    X = np.column_stack([np.ones(len(df))]+[std(df[c].values) for c in cols])
    yy = std(target)
    beta,*_ = np.linalg.lstsq(X, yy, rcond=None); pred=X@beta
    return 1 - np.sum((yy-pred)**2)/np.sum((yy-yy.mean())**2)

# The main loop said "standardized regression R^2 0.062 -> 0.431 adding frac_seed_div".
# 0.062 is LOWER than persist-alone (0.1285). What gives 0.062?
print("=== Reconcile headline 0.062 -> 0.431 ===")
# Candidate base sets (the M1/M2 priors, WITHOUT persist):
cand = {
 'pos_extrap+dip+pos_range+pos_lin_resid+pos_lin_r2': ['pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','pos_lin_r2'],
 'gr_match+pos_extrap+dip (M1+M2 core)': ['gr_match_oracle','pos_extrap_rmse','dip_mismatch'],
 'pos_extrap+dip only (pure M2 drift)': ['pos_extrap_rmse','dip_mismatch'],
 'gr_match_oracle alone (M1)': ['gr_match_oracle'],
}
for name, cols in cand.items():
    base = r2_ols(cols)
    withdiv = r2_ols(cols+['frac_seed_div'])
    print(f"  base={base:.4f} +div={withdiv:.4f}  [{name}]")

# Try the full set the main loop likely used
full = ['gr_match_oracle','pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','gs','gr_nan_frac_ev']
print(f"\n  full M1+M2 set (7 feats, no persist/div) R2 = {r2_ols(full):.4f}")
print(f"  full M1+M2 set + frac_seed_div          R2 = {r2_ols(full+['frac_seed_div']):.4f}")

# === CIRCULARITY: frac_seed_div is computed from the SAME 32 PF seeds whose ENSEMBLE is pf_rmse ===
# So a high frac_seed_div mechanically inflates ensemble pf_rmse. This is NOT an independent cause;
# it's a property of the same estimator. Test: is frac_seed_div explainable by M1/M2 priors?
print("\n=== Is frac_seed_div (the dominant 'driver') itself predicted by M1/M2 priors? ===")
fsd = df['frac_seed_div'].values
for c in ['gr_match_oracle','pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','persist_rmse','gs','gr_nan_frac_ev','n_eval']:
    rho = stats.spearmanr(fsd, df[c].values).correlation
    print(f"  frac_seed_div ~ {c:18s}: spearman={rho:+.4f}")

# logistic-ish: predict frac_seed_div>0 from priors
print("\n=== predict (frac_seed_div>0) from M1/M2 priors ===")
div = (df['frac_seed_div']>0).astype(int).values
from scipy.stats import pointbiserialr
for c in ['gr_match_oracle','pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','persist_rmse','gs','gr_nan_frac_ev']:
    r = pointbiserialr(div, df[c].values)[0]
    print(f"  corr(div>0, {c:18s}) = {r:+.4f}")

# What fraction of variance in frac_seed_div do ALL priors explain (OLS)?
allp = ['gr_match_oracle','pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','persist_rmse','gs','gr_nan_frac_ev']
print(f"\n  R2 of frac_seed_div ~ ALL 8 priors = {r2_ols(allp, target=fsd):.4f}")

# === KEY adversarial reframe ===
# If we want a PREDICTABLE-from-inputs explanation of pf failure (frac_seed_div is NOT an input,
# it's a re-run of the model), the best honest predictors are gr_match_oracle (M1) + pos_range/lin_resid.
# Compare R2 using ONLY non-circular features:
print("\n=== Honest (non-circular) feature R2 for pf_rmse ===")
honest = ['persist_rmse','gr_match_oracle','pos_range_eval','pos_lin_resid','pos_extrap_rmse','dip_mismatch','gs','gr_nan_frac_ev']
print(f"  R2 all honest inputs (no frac_seed_div) = {r2_ols(honest):.4f}")
print(f"  R2 persist + gr_match_oracle            = {r2_ols(['persist_rmse','gr_match_oracle']):.4f}")
print(f"  R2 persist + gr_match + pos_range       = {r2_ols(['persist_rmse','gr_match_oracle','pos_range_eval']):.4f}")
print(f"  R2 persist + gr_match + pos_range + pos_lin_resid = {r2_ols(['persist_rmse','gr_match_oracle','pos_range_eval','pos_lin_resid']):.4f}")

# Among honest inputs, dominance ranking by partial contribution (drop-one)
print("\n=== Drop-one importance among honest inputs (R2 loss) ===")
full_r2 = r2_ols(honest)
for c in honest:
    rem = [x for x in honest if x!=c]
    print(f"  drop {c:18s}: R2={r2_ols(rem):.4f}  loss={full_r2-r2_ols(rem):+.4f}")
