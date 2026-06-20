import numpy as np, pandas as pd
from scipy import stats

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
print("n wells:", len(df))

def pooled_rmse_from_well(rmse_col, n_col="n_eval"):
    # pooled RMSE = sqrt( sum(n_i * rmse_i^2) / sum(n_i) )
    n = df[n_col].values
    r = df[rmse_col].values
    return np.sqrt(np.sum(n * r**2) / np.sum(n))

print("\n=== SANITY ===")
print("pooled flat persistence:", pooled_rmse_from_well("persist_rmse"))
print("pooled PF:", pooled_rmse_from_well("pf_rmse"))

def sp(a,b):
    m = df[[a,b]].dropna()
    return stats.spearmanr(m[a], m[b]).correlation
def pe(a,b):
    m = df[[a,b]].dropna()
    return stats.pearsonr(m[a], m[b])[0]

print("\n=== CONFOUND / DIFFICULTY ===")
print("spearman(pf,persist):", sp("pf_rmse","persist_rmse"))
r = pe("pf_rmse","persist_rmse")
print("pearson(pf,persist):", r, " R2:", r**2)

print("\n=== suppressor structure of pf_minus_pers ===")
print("spearman(pf_minus_pers,persist):", sp("pf_minus_pers","persist_rmse"))
print("spearman(pf_minus_pers,eval_md_len):", sp("pf_minus_pers","eval_md_len"))

print("\n=== raw spearman pf_minus_pers vs mechanisms ===")
for c in ["frac_seed_div","gr_match_oracle","pos_extrap_rmse","dip_mismatch"]:
    print(f"  raw  {c}: {sp('pf_minus_pers',c):.4f}")

# partial spearman controlling persist_rmse AND eval_md_len
def rankresid(y, X):
    # rank-transform all, regress y on X (with intercept), return residuals
    yr = stats.rankdata(y)
    Xr = np.column_stack([stats.rankdata(X[:,j]) for j in range(X.shape[1])])
    Xr = np.column_stack([np.ones(len(yr)), Xr])
    beta, *_ = np.linalg.lstsq(Xr, yr, rcond=None)
    return yr - Xr @ beta

def partial_spearman(target, var, ctrls):
    sub = df[[target,var]+ctrls].dropna()
    yv = sub[target].values
    xv = sub[var].values
    Cv = sub[ctrls].values
    ry = rankresid(yv, Cv)
    rx = rankresid(xv, Cv)
    return stats.pearsonr(ry, rx)[0]

ctrls = ["persist_rmse","eval_md_len"]
print("\n=== partial spearman (control persist_rmse + eval_md_len) ===")
for c in ["frac_seed_div","gr_match_oracle","pos_extrap_rmse","dip_mismatch"]:
    print(f"  partial {c}: {partial_spearman('pf_minus_pers', c, ctrls):.4f}")

print("\n=== residual std after difficulty (pf ~ persist linear) ===")
m = df[["pf_rmse","persist_rmse"]].dropna()
X = np.column_stack([np.ones(len(m)), m["persist_rmse"].values])
beta,*_ = np.linalg.lstsq(X, m["pf_rmse"].values, rcond=None)
resid = m["pf_rmse"].values - X@beta
print("pf_residual_std_after_difficulty:", np.std(resid, ddof=0))

print("\n=== frac wells PF worse than persist ===")
print(np.mean(df["pf_minus_pers"]>0))

print("\n=== eval_md_len corr n_eval ===")
print("pearson(eval_md_len,n_eval):", pe("eval_md_len","n_eval"))
print("spearman(pos_extrap_rmse,eval_md_len):", sp("pos_extrap_rmse","eval_md_len"))

# R2 lift from adding frac_seed_div to standardized regression of pf_rmse
print("\n=== R2 lift (standardized OLS pf_rmse) ===")
def std_ols_r2(cols):
    sub = df[["pf_rmse"]+cols].dropna()
    y = (sub["pf_rmse"].values - sub["pf_rmse"].mean())/sub["pf_rmse"].std()
    Xs = []
    for c in cols:
        v = sub[c].values
        Xs.append((v-v.mean())/v.std())
    Xs = np.column_stack([np.ones(len(y))]+Xs)
    beta,*_ = np.linalg.lstsq(Xs, y, rcond=None)
    pred = Xs@beta
    ss_res = np.sum((y-pred)**2); ss_tot=np.sum((y-y.mean())**2)
    return 1-ss_res/ss_tot
base_feats = ["gr_match_oracle","pos_extrap_rmse","dip_mismatch"]
print("R2 base (M1+M2 feats):", std_ols_r2(base_feats))
print("R2 base + frac_seed_div:", std_ols_r2(base_feats+["frac_seed_div"]))

# Also the main-loop preliminary numbers
print("\n=== main-loop preliminary checks ===")
print("spearman(pf_rmse, gr_match_oracle):", sp("pf_rmse","gr_match_oracle"))
print("spearman(pf_rmse, pos_extrap_rmse):", sp("pf_rmse","pos_extrap_rmse"))
print("spearman(pf_rmse, dip_mismatch):", sp("pf_rmse","dip_mismatch"))
print("pearson(pf_rmse, frac_seed_div):", pe("pf_rmse","frac_seed_div"))

print("\n=== within-harm (pf_minus_pers>0) subset ===")
harm = df[df["pf_minus_pers"]>0]
print("n harm wells:", len(harm))
def sp_sub(sub,a,b):
    m=sub[[a,b]].dropna(); return stats.spearmanr(m[a],m[b]).correlation
print("within-harm spearman(pf_minus_pers,frac_seed_div):", sp_sub(harm,"pf_minus_pers","frac_seed_div"))
print("within-harm spearman(pf_minus_pers,gr_match_oracle):", sp_sub(harm,"pf_minus_pers","gr_match_oracle"))

print("\n=== damage concentration (SSE-based) ===")
# per-well SSE damage = n*(pf^2 - persist^2) ; positive = PF added error
dmg = df["n_eval"].values*(df["pf_rmse"].values**2 - df["persist_rmse"].values**2)
df2 = df.copy(); df2["dmg"]=dmg
pos = df2[df2["dmg"]>0]
total_pos = pos["dmg"].sum()
div = pos[pos["frac_seed_div"]>0]  # any divergence
print("frac harm wells that are seed-divergent (frac_seed_div>0):", np.mean(harm["frac_seed_div"]>0))
# 45/193?
print("n harm with frac_seed_div>0:", np.sum(harm["frac_seed_div"]>0), "/", len(harm))
print("divergent share of positive SSE damage (frac_seed_div>0):", div["dmg"].sum()/total_pos)

# harm wells add back % of gain
gain = np.sum(df["n_eval"].values*(df["persist_rmse"].values**2 - df["pf_rmse"].values**2))  # total SSE reduction
addback = np.sum(harm["n_eval"].values*(harm["pf_rmse"].values**2 - harm["persist_rmse"].values**2))
print("harm_wells_addback_pct_of_gain:", 100*addback/gain)

# pos_lin_r2 of worst-harm wells
worst = harm.sort_values("pf_minus_pers", ascending=False).head(20)
print("\nmedian pos_lin_r2 of top-20 worst-harm wells:", worst["pos_lin_r2"].median())
print("mean pos_lin_r2 of top-20 worst-harm wells:", worst["pos_lin_r2"].mean())
