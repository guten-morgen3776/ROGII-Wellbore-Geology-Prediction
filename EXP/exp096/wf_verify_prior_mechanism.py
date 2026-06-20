"""
Adversarial verification of prior agent's "prior_mechanism" (M2) findings.
Independently reproduce key numbers and try to refute.
"""
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv')
print(f"n wells = {len(df)}")

# Sanity: pooled persistence and pooled PF (weighted by n_eval, sum of squared errors)
# pooled RMSE = sqrt( sum(n_eval * rmse^2) / sum(n_eval) )
def pooled(rmse_col):
    w = df['n_eval'].values
    r = df[rmse_col].values
    return np.sqrt(np.sum(w * r**2) / np.sum(w))
print("\n=== SANITY ===")
print(f"pooled flat persistence = {pooled('persist_rmse'):.4f}  (expect 15.9099)")
print(f"pooled PF               = {pooled('pf_rmse'):.4f}  (expect 11.169)")

y = df['pf_rmse'].values

def spearman(a, b):
    return stats.spearmanr(a, b).correlation
def pearson(a, b):
    return stats.pearsonr(a, b)[0]

# ---- raw spearman correlations with pf_rmse ----
print("\n=== RAW SPEARMAN pf~X ===")
for c in ['pos_extrap_rmse','dip_mismatch','gr_match_oracle','frac_seed_div',
          'persist_rmse','pos_range_eval','pos_lin_resid','pos_lin_r2']:
    rho = spearman(y, df[c].values)
    p = stats.spearmanr(y, df[c].values).pvalue
    print(f"  pf ~ {c:18s}: spearman={rho:+.4f}  p={p:.4g}")

# ---- partial spearman controlling for persist (rank-based partial corr) ----
def partial_spearman(x_col, control_cols, target='pf_rmse'):
    # rank-transform then linear partial correlation
    from numpy.linalg import lstsq
    cols = [target, x_col] + list(control_cols)
    R = df[cols].rank().values
    def resid(idx):
        Z = np.column_stack([np.ones(len(R))] + [R[:, j] for j in range(2, R.shape[1])])
        beta, *_ = lstsq(Z, R[:, idx], rcond=None)
        return R[:, idx] - Z @ beta
    ry = resid(0)
    rx = resid(1)
    return pearson(ry, rx)

print("\n=== PARTIAL SPEARMAN pf~X | persist ===")
for c in ['pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','gr_match_oracle']:
    pr = partial_spearman(c, ['persist_rmse'])
    print(f"  pf ~ {c:18s} | persist: partial_spearman={pr:+.4f}")

# ---- incremental R^2 (OLS on standardized features) ----
def std(a):
    a = np.asarray(a, float)
    return (a - a.mean()) / a.std()

def r2_ols(feature_cols):
    X = np.column_stack([np.ones(len(df))] + [std(df[c].values) for c in feature_cols])
    yy = std(y)
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    pred = X @ beta
    ss_res = np.sum((yy - pred)**2)
    ss_tot = np.sum((yy - yy.mean())**2)
    return 1 - ss_res/ss_tot

print("\n=== INCREMENTAL R^2 (standardized OLS) ===")
base = r2_ols(['persist_rmse'])
print(f"  R2 persist alone                       = {base:.4f}")
allpriors = ['pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','pos_lin_r2']
print(f"  R2 persist + pos_extrap_rmse           = {r2_ols(['persist_rmse','pos_extrap_rmse']):.4f}  (delta {r2_ols(['persist_rmse','pos_extrap_rmse'])-base:+.4f})")
print(f"  R2 persist + dip_mismatch              = {r2_ols(['persist_rmse','dip_mismatch']):.4f}  (delta {r2_ols(['persist_rmse','dip_mismatch'])-base:+.4f})")
print(f"  R2 persist + ALL5 priors               = {r2_ols(['persist_rmse']+allpriors):.4f}  (delta {r2_ols(['persist_rmse']+allpriors)-base:+.4f})")
print(f"  R2 persist + frac_seed_div (REFERENCE) = {r2_ols(['persist_rmse','frac_seed_div']):.4f}  (delta {r2_ols(['persist_rmse','frac_seed_div'])-base:+.4f})")
print(f"  R2 persist + gr_match_oracle(REFERENCE)= {r2_ols(['persist_rmse','gr_match_oracle']):.4f}  (delta {r2_ols(['persist_rmse','gr_match_oracle'])-base:+.4f})")

# Main loop claimed: full standardized regression R2 0.062 -> 0.431 adding frac_seed_div
print("\n=== MAIN-LOOP HEADLINE: R2 jump from adding frac_seed_div ===")
# Try: base regression = the 'prior' + gr set the main loop used? unclear; test a few.
print(f"  R2 frac_seed_div alone                 = {r2_ols(['frac_seed_div']):.4f}")
print(f"  pearson pf~frac_seed_div               = {pearson(y, df['frac_seed_div'].values):+.4f}  (expect 0.64)")

# ---- quartile analysis on pos_extrap_rmse (drift) ----
print("\n=== QUARTILE ANALYSIS: pos_extrap_rmse (prior drift) ===")
q = pd.qcut(df['pos_extrap_rmse'], 4, labels=[0,1,2,3])
for lab in [3,0]:
    sub = df[q==lab]
    name = 'TOP(worst drift)' if lab==3 else 'BOTTOM(best drift)'
    print(f"  {name:18s}: n={len(sub)} median pf={sub['pf_rmse'].median():.3f} "
          f"frac_pf<10={np.mean(sub['pf_rmse']<10):.3f} median pf_minus_pers={sub['pf_minus_pers'].median():+.3f}")

# worst 10% pos_extrap and dip_mismatch
print("\n=== WORST-10pct frac pf<10 ===")
for c in ['pos_extrap_rmse','dip_mismatch']:
    thr = df[c].quantile(0.90)
    sub = df[df[c] >= thr]
    print(f"  worst10% {c:18s}: n={len(sub)} frac_pf<10={np.mean(sub['pf_rmse']<10):.3f}")

# ---- ADVERSARIAL: is frac_seed_div circular? It's derived from the SAME PF seeds as pf_rmse ----
print("\n=== ADVERSARIAL: frac_seed_div circularity check ===")
print(f"  corr frac_seed_div ~ pf_seed_max  pearson = {pearson(df['frac_seed_div'], df['pf_seed_max']):+.4f}")
print(f"  corr frac_seed_div ~ pf_seed_med  pearson = {pearson(df['frac_seed_div'], df['pf_seed_med']):+.4f}")
# pf_rmse is the ENSEMBLE; frac_seed_div counts single seeds >30. Among wells with frac_seed_div==0:
z = df[df['frac_seed_div']==0]
nz = df[df['frac_seed_div']>0]
print(f"  wells frac_seed_div==0: n={len(z)}  median pf={z['pf_rmse'].median():.3f}  frac pf>10={np.mean(z['pf_rmse']>10):.3f}")
print(f"  wells frac_seed_div>0 : n={len(nz)} median pf={nz['pf_rmse'].median():.3f}  frac pf>10={np.mean(nz['pf_rmse']>10):.3f}")

# Among the NON-diverged wells (frac_seed_div==0), do M1/M2 priors now matter?
print("\n=== ADVERSARIAL: within frac_seed_div==0 subset, do priors predict pf? ===")
ysub = z['pf_rmse'].values
for c in ['gr_match_oracle','pos_extrap_rmse','dip_mismatch','pos_range_eval','pos_lin_resid','persist_rmse']:
    rho = stats.spearmanr(ysub, z[c].values).correlation
    print(f"  (subset) pf ~ {c:18s}: spearman={rho:+.4f}")

# ---- ADVERSARIAL: M1 partial controlling for persist AND frac_seed_div ----
print("\n=== ADVERSARIAL: gr_match_oracle partial | persist+frac_seed_div ===")
pr = partial_spearman('gr_match_oracle', ['persist_rmse','frac_seed_div'])
print(f"  pf ~ gr_match_oracle | persist,frac_seed_div = {pr:+.4f}")
pr2 = partial_spearman('pos_extrap_rmse', ['persist_rmse','frac_seed_div'])
print(f"  pf ~ pos_extrap_rmse | persist,frac_seed_div  = {pr2:+.4f}")

# ---- ADVERSARIAL: define "PF goes badly wrong" as pf_minus_pers>0 (PF WORSE than trivial) ----
print("\n=== ADVERSARIAL: outcome = pf WORSE than persistence (pf_minus_pers>0) ===")
bad = df['pf_minus_pers'] > 0
print(f"  n wells PF worse than trivial = {bad.sum()} ({bad.mean():.3f})")
from scipy.stats import pointbiserialr
for c in ['gr_match_oracle','pos_extrap_rmse','dip_mismatch','frac_seed_div','persist_rmse','pos_range_eval','gs','gr_nan_frac_ev']:
    r = pointbiserialr(bad.astype(int), df[c].values)[0]
    print(f"  corr(pf_worse_than_trivial, {c:18s}) = {r:+.4f}")

# ---- ADVERSARIAL: also outcome = big absolute failure pf>20 ----
print("\n=== ADVERSARIAL: outcome = pf_rmse>20 (catastrophic) ===")
cat = df['pf_rmse'] > 20
print(f"  n catastrophic = {cat.sum()}")
for c in ['gr_match_oracle','pos_extrap_rmse','dip_mismatch','frac_seed_div','persist_rmse','pos_range_eval']:
    r = pointbiserialr(cat.astype(int), df[c].values)[0]
    print(f"  corr(pf>20, {c:18s}) = {r:+.4f}")
