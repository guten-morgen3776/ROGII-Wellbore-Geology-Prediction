import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
print(f"n_rows = {len(df)}")

# --- sanity: pooled flat persistence & pooled PF (n_eval-weighted via MSE pooling) ---
# pooled RMSE = sqrt( sum(n_eval * rmse^2) / sum(n_eval) )
w = df["n_eval"].values
pooled_pers = np.sqrt(np.sum(w * df["persist_rmse"].values**2) / w.sum())
pooled_pf   = np.sqrt(np.sum(w * df["pf_rmse"].values**2) / w.sum())
print(f"pooled flat persistence = {pooled_pers:.4f}  (expect 15.9099)")
print(f"pooled PF               = {pooled_pf:.4f}  (expect ~11.169)")
print()

y = df["pf_rmse"].values
predictors = ["gr_match_oracle", "pos_extrap_rmse", "dip_mismatch",
              "pos_lin_resid", "frac_seed_div", "persist_rmse", "eval_md_len"]

print("=== Correlations of pf_rmse vs predictors ===")
print(f"{'predictor':<18}{'spearman':>12}{'pearson':>12}")
for p in predictors:
    x = df[p].values
    sr = spearmanr(x, y).correlation
    pr = pearsonr(x, y)[0]
    print(f"{p:<18}{sr:>12.4f}{pr:>12.4f}")
print()

# --- standardized OLS R^2 ---
def std_ols_r2(cols):
    X = df[cols].values.astype(float)
    X = (X - X.mean(0)) / X.std(0)
    Xd = np.column_stack([np.ones(len(X)), X])
    yc = y  # response left in original units; R^2 is scale-invariant
    beta, *_ = np.linalg.lstsq(Xd, yc, rcond=None)
    pred = Xd @ beta
    ss_res = np.sum((yc - pred)**2)
    ss_tot = np.sum((yc - yc.mean())**2)
    return 1 - ss_res/ss_tot

base_cols = ["gr_match_oracle", "pos_extrap_rmse", "eval_md_len"]
r2_wo = std_ols_r2(base_cols)
r2_w  = std_ols_r2(base_cols + ["frac_seed_div"])
print("=== Standardized OLS R^2 for pf_rmse ===")
print(f"WITHOUT frac_seed_div  [gr_match_oracle,pos_extrap_rmse,eval_md_len]        R^2 = {r2_wo:.4f}  (expect ~0.062)")
print(f"WITH    frac_seed_div  [+frac_seed_div]                                     R^2 = {r2_w:.4f}  (expect ~0.431)")
print()

# --- median pf_rmse in 4 quadrants of (gr_match_oracle median-split) x (pos_extrap_rmse median-split) ---
gm = df["gr_match_oracle"].values
pe = df["pos_extrap_rmse"].values
gm_med = np.median(gm)
pe_med = np.median(pe)
print(f"gr_match_oracle median = {gm_med:.4f}")
print(f"pos_extrap_rmse median = {pe_med:.4f}")
print()
print("=== Median pf_rmse by quadrant (gr_match_oracle x pos_extrap_rmse) ===")
print(f"{'':<22}{'pos_extrap LOW':>18}{'pos_extrap HIGH':>18}")
for glab, gmask in [("gr_match LOW", gm <= gm_med), ("gr_match HIGH", gm > gm_med)]:
    row = []
    for pmask in [pe <= pe_med, pe > pe_med]:
        m = gmask & pmask
        row.append((np.median(y[m]), m.sum()))
    print(f"{glab:<22}{row[0][0]:>12.4f} (n={row[0][1]:>3}){row[1][0]:>10.4f} (n={row[1][1]:>3})")
