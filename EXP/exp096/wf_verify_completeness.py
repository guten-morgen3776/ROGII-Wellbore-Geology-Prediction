import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv")
print("n wells:", len(df))
print("cols:", list(df.columns))

# ---- Sanity: pooled flat persistence & pooled PF (weighted by n_eval) ----
# pooled RMSE = sqrt( sum(n_eval * rmse^2) / sum(n_eval) )
def pooled(rmse, w):
    return np.sqrt(np.sum(w * rmse**2) / np.sum(w))

w = df["n_eval"].values
print("\n=== SANITY ===")
print("pooled persist:", round(pooled(df["persist_rmse"].values, w), 4))
print("pooled pf     :", round(pooled(df["pf_rmse"].values, w), 4))

# ---- standardize helper ----
def z(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)

# Simple OLS R^2 via numpy
def ols_r2(X_cols, y):
    X = np.column_stack([np.ones(len(y))] + [z(c) for c in X_cols])
    yz = z(y)
    beta, *_ = np.linalg.lstsq(X, yz, rcond=None)
    pred = X @ beta
    ss_res = np.sum((yz - pred)**2)
    ss_tot = np.sum((yz - np.mean(yz))**2)
    return 1 - ss_res/ss_tot

pf = df["pf_rmse"].values
pfm = df["pf_minus_pers"].values
gr = df["gr_match_oracle"].values
pos = df["pos_extrap_rmse"].values
div = df["frac_seed_div"].values
smax = df["pf_seed_max"].values
pers = df["persist_rmse"].values

print("\n=== KEY CORRELATIONS (spearman) ===")
print("pf ~ gr_match_oracle:", round(stats.spearmanr(pf, gr).correlation, 4))
print("pf ~ pos_extrap_rmse:", round(stats.spearmanr(pf, pos).correlation, 4))
print("pf ~ dip_mismatch   :", round(stats.spearmanr(pf, df['dip_mismatch']).correlation, 4))
print("pf ~ frac_seed_div (pearson):", round(np.corrcoef(pf, div)[0,1], 4))

print("\n=== REGRESSION R^2 (standardized OLS) ===")
print("R2 pf ~ gr+pos          :", round(ols_r2([gr, pos], pf), 4))
print("R2 pf ~ gr+pos+div      :", round(ols_r2([gr, pos, div], pf), 4))
print("R2 pf ~ gr+pos+div+smax :", round(ols_r2([gr, pos, div, smax], pf), 4))
print("R2 pf ~ div only        :", round(ols_r2([div], pf), 4))
print("R2 pf ~ gr only         :", round(ols_r2([gr], pf), 4))
print("R2 pf ~ pos only        :", round(ols_r2([pos], pf), 4))
print("R2 pfm ~ gr+pos+div     :", round(ols_r2([gr, pos, div], pfm), 4))
print("R2 pfm ~ gr+pos+div+pers:", round(ols_r2([gr, pos, div, pers], pfm), 4))

# ---- WORST 20 by pf_rmse ----
print("\n=== WORST 20 by pf_rmse ===")
gr_thr = np.percentile(gr, 70)
pos_thr = np.percentile(pos, 70)
print("gr 70th pct:", round(gr_thr,3), " pos 70th pct:", round(pos_thr,3))
worst = df.sort_values("pf_rmse", ascending=False).head(20).copy()
worst["fM1"] = worst["gr_match_oracle"] > gr_thr
worst["fM2"] = worst["pos_extrap_rmse"] > pos_thr
worst["fDIV"] = worst["frac_seed_div"] > 0.1
worst["any"] = worst["fM1"] | worst["fM2"] | worst["fDIV"]
worst["m1m2"] = worst["fM1"] | worst["fM2"]
print("worst20 explained by any of GR/POS/DIV:", int(worst["any"].sum()))
print("worst20 unexplained                   :", int((~worst["any"]).sum()))
print("worst20 flagged DIV                   :", int(worst["fDIV"].sum()))
print("worst20 flagged M1 or M2              :", int(worst["m1m2"].sum()))
print("unexplained wells:", worst.loc[~worst["any"], "wid"].tolist())
# show the unexplained one's nan frac
une = worst.loc[~worst["any"]]
for _, r in une.iterrows():
    print(f"  {r['wid']}: pf={r['pf_rmse']:.2f} persist={r['persist_rmse']:.2f} pfm={r['pf_minus_pers']:.2f} gr_nan_frac_ev={r['gr_nan_frac_ev']:.3f}")

# ---- BOTH-GOOD wells (gr_match AND pos_extrap in bottom tercile) ----
print("\n=== BOTH-GOOD wells ===")
gr_t1 = np.percentile(gr, 100/3)
pos_t1 = np.percentile(pos, 100/3)
print("bottom tercile thr gr:", round(gr_t1,3), " pos:", round(pos_t1,3))
both_good = df[(df["gr_match_oracle"] <= gr_t1) & (df["pos_extrap_rmse"] <= pos_t1)].copy()
print("both_good total:", len(both_good))
bad_bg = both_good[both_good["pf_minus_pers"] > 0]
print("both_good with pf_minus_pers>0:", len(bad_bg))
print("  of those, frac_seed_div==0   :", int((bad_bg["frac_seed_div"]==0).sum()))
print("  mean persist of those bad    :", round(bad_bg["persist_rmse"].mean(),3))
print("  mean harm (pfm) of those bad :", round(bad_bg["pf_minus_pers"].mean(),3))
if len(bad_bg)>1:
    print("  spearman harm~pf_seed_max    :", round(stats.spearmanr(bad_bg["pf_minus_pers"], bad_bg["pf_seed_max"]).correlation,3))
    print("  spearman harm~gr_nan_frac_ev :", round(stats.spearmanr(bad_bg["pf_minus_pers"], bad_bg["gr_nan_frac_ev"]).correlation,3))

# ---- Persist-quintile table ----
print("\n=== PERSIST QUINTILE table ===")
df["pq"] = pd.qcut(df["persist_rmse"], 5, labels=["P1","P2","P3","P4","P5"])
tab = df.groupby("pq", observed=True).agg(
    n=("wid","size"),
    mean_persist=("persist_rmse","mean"),
    mean_pfm=("pf_minus_pers","mean"),
    frac_pf_worse=("pf_minus_pers", lambda s: (s>0).mean()),
)
print(tab.round(3))

print("\nfrac wells pf worse than persist (overall):", round((pfm>0).mean(),4))

# ---- divergence relations ----
print("\n=== DIVERGENCE relations ===")
print("spearman pf_seed_max ~ frac_seed_div:", round(stats.spearmanr(smax, div).correlation,4))
# residual of pf after gr+pos+div, correlate with seed_max
X = np.column_stack([np.ones(len(pf)), z(gr), z(pos), z(div)])
beta,*_ = np.linalg.lstsq(X, z(pf), rcond=None)
resid = z(pf) - X@beta
print("spearman resid(pf|gr,pos,div) ~ pf_seed_max:", round(stats.spearmanr(resid, smax).correlation,4))
