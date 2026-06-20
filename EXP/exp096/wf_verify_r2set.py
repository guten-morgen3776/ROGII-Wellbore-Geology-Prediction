"""Which feature set reproduces R2_without=0.0616 and R2_with=0.4313?
The 'main loop preliminary' likely used M1/M2 diagnostics only (the hypothesis vars).
Test several plausible sets to pin down what 0.0616 corresponds to."""
import numpy as np, pandas as pd
df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")

def r2(feats):
    X = df[feats].values.astype(float); y = df["pf_rmse"].values.astype(float)
    m = np.all(np.isfinite(X),1) & np.isfinite(y)
    X,y = X[m], y[m]
    Xs = (X-X.mean(0))/X.std(0); ys = (y-y.mean())/y.std()
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    b,*_ = np.linalg.lstsq(Xd, ys, rcond=None); p = Xd@b
    return 1 - np.sum((ys-p)**2)/np.sum((ys-ys.mean())**2)

# Candidate "M1/M2 hypothesis variable" sets (the user's two mechanisms only)
sets = {
  "gr+pe (pure M1+M2)": ["gr_match_oracle","pos_extrap_rmse"],
  "gr+pe+dip": ["gr_match_oracle","pos_extrap_rmse","dip_mismatch"],
  "gr+pe+dip+poslin": ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid"],
  "gr+pe+dip+poslin+posr2": ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid","pos_lin_r2"],
  "gr+pe+dip+gs+nan": ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","gs","gr_nan_frac_ev"],
  "gr+pe+dip+poslin+gs+nan": ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid","gs","gr_nan_frac_ev"],
}
print("R2 without frac_seed_div (search for 0.0616):")
for label, feats in sets.items():
    print(f"  {label:34s} R2={r2(feats):.4f}")

print("\nR2 with frac_seed_div appended (search for 0.4313):")
for label, feats in sets.items():
    print(f"  {label:34s} R2={r2(feats+['frac_seed_div']):.4f}")
