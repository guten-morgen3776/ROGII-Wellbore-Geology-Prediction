"""
Core skeptic test: is frac_seed_div an EXPLANATION or a near-tautology?
pf_rmse = likelihood-weighted ENSEMBLE of 32 seeds.
frac_seed_div = fraction of those same 32 seeds with single-seed RMSE>30.
If high ensemble RMSE basically IS 'many seeds diverged', then 'divergence drives
failure' is partly circular and NOT actionable in the way claimed.

Approach: regress out the seed-derived quantities and see what's left for M1/M2.
Also: does ensemble RMSE exceed seed_median? (ensembling should HELP, i.e. pf<=seed_med).
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")

# Does the ensemble actually beat the median single seed? If pf ~ seed_med always,
# ensembling is doing nothing and 'div control' is the only lever.
print("=== Does ensembling help? pf_rmse vs pf_seed_med ===")
better = df["pf_rmse"] < df["pf_seed_med"]
print(f"  ensemble beats single-seed median in {better.sum()}/{len(df)} ({100*better.mean():.1f}%) wells")
print(f"  median(pf - seed_med) = {(df['pf_rmse']-df['pf_seed_med']).median():.4f}")
print(f"  pooled pf={np.sqrt((df.n_eval*df.pf_rmse**2).sum()/df.n_eval.sum()):.4f}  "
      f"pooled seed_med={np.sqrt((df.n_eval*df.pf_seed_med**2).sum()/df.n_eval.sum()):.4f}")

# Among NO-divergence wells (frac_seed_div==0, n=661), the lever 'div control' is moot.
# What explains pf there? If M1 reappears, M1 IS real but masked by div in full set.
print("\n=== Within NO-DIV wells (frac_seed_div==0), what predicts pf? ===")
nd = df[df["frac_seed_div"]==0]
print(f"  n = {len(nd)}, pooled pf = {np.sqrt((nd.n_eval*nd.pf_rmse**2).sum()/nd.n_eval.sum()):.4f}")
for col in ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid","persist_rmse","gs"]:
    sp = spearmanr(nd["pf_rmse"], nd[col]).correlation
    pe = pearsonr(nd["pf_rmse"], nd[col])[0]
    print(f"  {col:18s} sp={sp:7.4f} pe={pe:7.4f}")

# Partial: does M1 add over frac_seed_div? (already in regression, but check unique contribution)
def r2(feats):
    X=df[feats].values.astype(float); y=df["pf_rmse"].values.astype(float)
    m=np.all(np.isfinite(X),1)&np.isfinite(y); X,y=X[m],y[m]
    Xs=(X-X.mean(0))/X.std(0); ys=(y-y.mean())/y.std()
    Xd=np.column_stack([np.ones(len(Xs)),Xs]); b,*_=np.linalg.lstsq(Xd,ys,rcond=None)
    return 1-np.sum((ys-Xd@b)**2)/np.sum((ys-ys.mean())**2)
print("\n=== Unique contribution of M1 over frac_seed_div ===")
print(f"  frac only                : {r2(['frac_seed_div']):.4f}")
print(f"  frac + gr_match          : {r2(['frac_seed_div','gr_match_oracle']):.4f}")
print(f"  frac + gr + pe + dip     : {r2(['frac_seed_div','gr_match_oracle','pos_extrap_rmse','dip_mismatch']):.4f}")
print(f"  frac + persist           : {r2(['frac_seed_div','persist_rmse']):.4f}")

# Is divergence just intrinsic difficulty? frac vs persist_rmse already pe=0.44.
# Build a model of pf WITHOUT any seed-derived var, using only HONEST predictors
# (things knowable before running PF / not derived from pf seeds):
honest = ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid",
          "persist_rmse","eval_md_len","gs","gr_nan_frac_ev","pos_range_eval"]
print("\n=== HONEST (non-seed) predictors of pf ===")
print(f"  R2(all honest) = {r2(honest):.4f}")
print(f"  R2(all honest + frac_seed_div) = {r2(honest+['frac_seed_div']):.4f}")
# Note: gr_match_oracle is ITSELF an oracle (uses true TVT) so 'honest' is loose here.
honest_real = ["pos_lin_resid","persist_rmse","eval_md_len","gs","gr_nan_frac_ev","pos_range_eval"]
print(f"  R2(truly-blind only, no oracles, no seed) = {r2(honest_real):.4f}")
