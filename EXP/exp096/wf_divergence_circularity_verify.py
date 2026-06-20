import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
print("n wells:", len(df))

# --- Sanity: pooled RMSE reconstruction (weighted by n_eval, sum of squared err) ---
def pooled(rmse_col):
    sse = (df[rmse_col]**2 * df["n_eval"]).sum()
    return np.sqrt(sse / df["n_eval"].sum())
print("pooled flat persistence:", round(pooled("persist_rmse"),4))
print("pooled PF:", round(pooled("pf_rmse"),4))

pf = df["pf_rmse"].values
div = df["frac_seed_div"].values

print("\n--- correlations ---")
print("pearson(pf, frac_seed_div):", round(pearsonr(pf, div)[0],4))
print("spearman(pf, frac_seed_div):", round(spearmanr(pf, div)[0],4))

print("\n--- divergence buckets ---")
m05 = div > 0.5
print("wells with div>0.5:", int(m05.sum()))
print("among div>0.5: frac pf_rmse<8:", round((df.loc[m05,"pf_rmse"]<8).mean(),4))
m999 = div >= 0.999
print("wells div>=0.999:", int(m999.sum()))
print("among div>=0.999: frac pf_rmse<8:", round((df.loc[m999,"pf_rmse"]<8).mean(),4))
print("div>=0.999 pf_rmse values:", np.round(df.loc[m999,"pf_rmse"].values,2))

print("\n--- rescue work ---")
gap = df.loc[m05,"pf_rmse"] - df.loc[m05,"pf_seed_max"]
print("median(pf - pf_seed_max) for div>0.5:", round(gap.median(),3))
gapmed = df.loc[m05,"pf_rmse"] - df.loc[m05,"pf_seed_med"]
print("median(pf - pf_seed_med) for div>0.5:", round(gapmed.median(),3))
print("frac(pf < pf_seed_med) for div>0.5:", round((df.loc[m05,"pf_rmse"]<df.loc[m05,"pf_seed_med"]).mean(),4))

print("\n--- frac_seed_div vs M1/M2 proxies ---")
print("spearman(div ~ persist_rmse):", round(spearmanr(div, df["persist_rmse"])[0],4))
print("spearman(div ~ pos_lin_resid):", round(spearmanr(div, df["pos_lin_resid"])[0],4))
print("spearman(div ~ gr_match_oracle):", round(spearmanr(div, df["gr_match_oracle"])[0],4))

# --- regressions (standardized) ---
def zs(a):
    a = np.asarray(a, float)
    return (a - a.mean())/a.std()

# M1+M2 proxy set. Choose plausible: M1 = gr_match_oracle, gs, gr_nan_frac_ev
# M2 = pos_lin_resid, pos_lin_r2, dip_mismatch, pos_extrap_rmse
m1m2_cols = ["gr_match_oracle","gs","gr_nan_frac_ev","pos_lin_resid","pos_lin_r2","dip_mismatch","pos_extrap_rmse"]

def ols_r2(X, y):
    X = np.column_stack([np.ones(len(y))] + [zs(c) for c in X.T.tolist()]) if X.ndim>1 else None
    # build design
    pass

def fit_r2(cols, y, extra=None):
    feats = [zs(df[c].values) for c in cols]
    if extra is not None:
        for e in extra:
            feats.append(zs(e))
    Xd = np.column_stack([np.ones(len(y))] + feats)
    yv = np.asarray(y,float)
    beta, *_ = np.linalg.lstsq(Xd, yv, rcond=None)
    pred = Xd @ beta
    ss_res = ((yv-pred)**2).sum()
    ss_tot = ((yv-yv.mean())**2).sum()
    return 1 - ss_res/ss_tot, beta

r2_predict_div, _ = fit_r2(m1m2_cols, div)
print("\nR2 predicting frac_seed_div from M1+M2 proxies:", round(r2_predict_div,4))

r2_m1m2, _ = fit_r2(m1m2_cols, pf)
print("R2 M1+M2 only (predict pf):", round(r2_m1m2,4))

r2_m1m2_div, beta = fit_r2(m1m2_cols + ["frac_seed_div"], pf)
print("R2 M1+M2 + frac_seed_div (predict pf):", round(r2_m1m2_div,4))
print("beta on frac_seed_div (last coef):", round(beta[-1],4))

r2_div_alone, _ = fit_r2(["frac_seed_div"], pf)
print("R2 frac_seed_div ALONE (predict pf):", round(r2_div_alone,4))

# --- partial correlation pf vs div controlling M1+M2 ---
# residualize both pf and div on M1+M2, correlate residuals
def residualize(y, cols):
    feats = [zs(df[c].values) for c in cols]
    Xd = np.column_stack([np.ones(len(y))] + feats)
    yv = np.asarray(y,float)
    beta,*_ = np.linalg.lstsq(Xd, yv, rcond=None)
    return yv - Xd@beta
pf_res = residualize(pf, m1m2_cols)
div_res = residualize(div, m1m2_cols)
print("\npartial corr(pf, div | M1+M2):", round(pearsonr(pf_res, div_res)[0],4))

# --- SSE concentration ---
tot_sse = (df["pf_rmse"]**2 * df["n_eval"]).sum()
def sse_pct(mask):
    return round(100*((df.loc[mask,"pf_rmse"]**2 * df.loc[mask,"n_eval"]).sum())/tot_sse,2)
print("\n--- SSE concentration ---")
m0 = div > 0
print("n div>0:", int(m0.sum()), "pct SSE:", sse_pct(m0))
print("n div>0.5:", int(m05.sum()), "pct SSE:", sse_pct(m05))
print("pct eval points in div>0 wells:", round(100*df.loc[m0,"n_eval"].sum()/df["n_eval"].sum(),2))

# pooled PF excluding div>0.25
keep = df["frac_seed_div"] <= 0.25
sse_k = (df.loc[keep,"pf_rmse"]**2 * df.loc[keep,"n_eval"]).sum()
print("\npooled PF excluding div>0.25:", round(np.sqrt(sse_k/df.loc[keep,"n_eval"].sum()),4))
print("n kept:", int(keep.sum()), "n dropped:", int((~keep).sum()))

# --- Additional skeptical checks ---
print("\n=== SKEPTICAL CROSS-CHECKS ===")
# Direct M1/M2 correlations with pf (the preliminary claims)
print("spearman(pf, gr_match_oracle):", round(spearmanr(pf, df["gr_match_oracle"])[0],4))
print("spearman(pf, pos_extrap_rmse):", round(spearmanr(pf, df["pos_extrap_rmse"])[0],4))
print("spearman(pf, dip_mismatch):", round(spearmanr(pf, df["dip_mismatch"])[0],4))
print("pearson(pf, gr_match_oracle):", round(pearsonr(pf, df["gr_match_oracle"])[0],4))

# Is frac_seed_div nearly mechanically pf? check pf vs pf_seed_med corr
print("pearson(pf, pf_seed_med):", round(pearsonr(pf, df["pf_seed_med"])[0],4))
print("pearson(pf, pf_seed_max):", round(pearsonr(pf, df["pf_seed_max"])[0],4))

# distribution of div
print("div==0 count:", int((div==0).sum()))
print("div quantiles:", np.round(np.quantile(div,[0.5,0.9,0.95,0.99,1.0]),4))
