"""
Adversarial verification of exp096 M1/M2 vs seed-divergence claim.
Independently recompute every key number; try to refute.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
N = len(df)
print(f"N wells = {N}")

# ---------- SANITY: pooled RMSE ----------
# pooled RMSE = sqrt( sum(n_eval * rmse^2) / sum(n_eval) )
def pooled(rmse_col):
    w = df["n_eval"].values
    r = df[rmse_col].values
    return np.sqrt(np.sum(w * r**2) / np.sum(w))

pooled_pers = pooled("persist_rmse")
pooled_pf = pooled("pf_rmse")
print(f"\n=== SANITY (pooled, n_eval weighted) ===")
print(f"pooled flat persistence = {pooled_pers:.4f}  (expect 15.9099)")
print(f"pooled PF               = {pooled_pf:.4f}  (expect ~11.169)")

# Also try a naive unweighted version to make sure weighting is the right interpretation
def pooled_unw(rmse_col):
    r = df[rmse_col].values
    return np.sqrt(np.mean(r**2))
print(f"[unweighted check] pers={pooled_unw('persist_rmse'):.4f}  pf={pooled_unw('pf_rmse'):.4f}")

# ---------- CORRELATIONS vs pf_rmse ----------
def corr(col):
    sp = spearmanr(df["pf_rmse"], df[col]).correlation
    pe = pearsonr(df["pf_rmse"], df[col])[0]
    return sp, pe

print(f"\n=== CORRELATIONS with pf_rmse (spearman / pearson) ===")
checks = {
    "gr_match_oracle (M1)": "gr_match_oracle",
    "pos_extrap_rmse (M2)": "pos_extrap_rmse",
    "dip_mismatch (M2)": "dip_mismatch",
    "pos_lin_resid (M2)": "pos_lin_resid",
    "frac_seed_div": "frac_seed_div",
    "persist_rmse": "persist_rmse",
    "eval_md_len": "eval_md_len",
    "gs": "gs",
    "gr_nan_frac_ev": "gr_nan_frac_ev",
    "pos_lin_r2": "pos_lin_r2",
    "pf_seed_max": "pf_seed_max",
    "pf_seed_med": "pf_seed_med",
}
for label, col in checks.items():
    sp, pe = corr(col)
    print(f"  {label:28s}  sp={sp:7.4f}  pe={pe:7.4f}")

# ---------- Standardized OLS R^2 with / without frac_seed_div ----------
def standardized_ols_r2(feature_cols):
    X = df[feature_cols].copy().values.astype(float)
    # handle any nan
    y = df["pf_rmse"].values.astype(float)
    mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X = X[mask]; y = y[mask]
    # standardize
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    beta, *_ = np.linalg.lstsq(Xd, ys, rcond=None)
    pred = Xd @ beta
    ss_res = np.sum((ys - pred)**2)
    ss_tot = np.sum((ys - ys.mean())**2)
    return 1 - ss_res/ss_tot, mask.sum()

base_feats = ["gr_match_oracle", "pos_extrap_rmse", "dip_mismatch",
              "pos_lin_resid", "persist_rmse", "eval_md_len"]
r2_wo, n_wo = standardized_ols_r2(base_feats)
r2_w, n_w = standardized_ols_r2(base_feats + ["frac_seed_div"])
print(f"\n=== Standardized OLS R^2 ===")
print(f"R2 without frac_seed_div = {r2_wo:.4f}  (n={n_wo})  (expect ~0.0616)")
print(f"R2 with    frac_seed_div = {r2_w:.4f}  (n={n_w})  (expect ~0.4313)")

# Try alternative base feature sets to test robustness of the "6% -> 43%" claim
print("\n--- robustness of base R2 to feature choice ---")
alt_sets = {
    "M1+M2 only (gr,pe,dip)": ["gr_match_oracle","pos_extrap_rmse","dip_mismatch"],
    "M1+M2+pos_lin (no pers/len)": ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid"],
    "all base + frac": base_feats + ["frac_seed_div"],
    "frac alone": ["frac_seed_div"],
}
for label, feats in alt_sets.items():
    r2, n = standardized_ols_r2(feats)
    print(f"  {label:34s} R2={r2:.4f} (n={n})")

# ---------- 2x2 quadrant medians (M1 vs M2) ----------
print(f"\n=== 2x2 quadrant medians of pf_rmse ===")
gr_med = df["gr_match_oracle"].median()
pe_med = df["pos_extrap_rmse"].median()
print(f"gr_match_oracle median = {gr_med:.4f}  (expect 10.4202)")
print(f"pos_extrap_rmse median = {pe_med:.4f}  (expect 22.442)")
gr_low = df["gr_match_oracle"] <= gr_med
pe_low = df["pos_extrap_rmse"] <= pe_med
quad = {
    "grLOW_peLOW": gr_low & pe_low,
    "grLOW_peHIGH": gr_low & ~pe_low,
    "grHIGH_peLOW": ~gr_low & pe_low,
    "grHIGH_peHIGH": ~gr_low & ~pe_low,
}
for label, m in quad.items():
    print(f"  median_pf_{label:14s} = {df.loc[m,'pf_rmse'].median():.4f}  (n={m.sum()})")

# ---------- SKEPTIC PROBE: is frac_seed_div circular? ----------
# frac_seed_div is derived from the SAME 32 seeds whose ensemble = pf_rmse.
# Check how much overlap with pf_seed_max / pf_seed_med (mechanically related).
print(f"\n=== SKEPTIC: is frac_seed_div just a restatement of the outcome? ===")
print(f"  corr(pf_rmse, pf_seed_max)  pe={pearsonr(df['pf_rmse'],df['pf_seed_max'])[0]:.4f}")
print(f"  corr(pf_rmse, pf_seed_med)  pe={pearsonr(df['pf_rmse'],df['pf_seed_med'])[0]:.4f}")
print(f"  corr(frac_seed_div, pf_seed_max) pe={pearsonr(df['frac_seed_div'],df['pf_seed_max'])[0]:.4f}")
print(f"  frac_seed_div: #wells with >0 div = {(df['frac_seed_div']>0).sum()} / {N}")
print(f"  frac_seed_div: #wells ==0          = {(df['frac_seed_div']==0).sum()} / {N}")
print(f"  frac_seed_div describe:\n{df['frac_seed_div'].describe()}")

# What does pf look like when NO seeds diverge vs SOME diverge?
nodiv = df["frac_seed_div"]==0
print(f"\n  median pf | no div  = {df.loc[nodiv,'pf_rmse'].median():.4f}  (n={nodiv.sum()})")
print(f"  median pf | some div= {df.loc[~nodiv,'pf_rmse'].median():.4f}  (n={(~nodiv).sum()})")
print(f"  pooled  pf | no div  = {np.sqrt(np.sum(df.loc[nodiv,'n_eval']*df.loc[nodiv,'pf_rmse']**2)/df.loc[nodiv,'n_eval'].sum()):.4f}")
print(f"  pooled  pf | some div= {np.sqrt(np.sum(df.loc[~nodiv,'n_eval']*df.loc[~nodiv,'pf_rmse']**2)/df.loc[~nodiv,'n_eval'].sum()):.4f}")

# ---------- SKEPTIC PROBE: what DRIVES frac_seed_div? (M1/M2 may act through it) ----------
print(f"\n=== SKEPTIC: what predicts frac_seed_div? (does M1/M2 cause divergence?) ===")
for label, col in checks.items():
    if col == "frac_seed_div": continue
    sp = spearmanr(df["frac_seed_div"], df[col]).correlation
    pe = pearsonr(df["frac_seed_div"], df[col])[0]
    print(f"  fracdiv ~ {label:28s}  sp={sp:7.4f}  pe={pe:7.4f}")

# ---------- SKEPTIC PROBE: tail / worst wells ----------
# "PF goes badly wrong" = the tail. Look at top-40 worst pf_rmse wells.
print(f"\n=== SKEPTIC: top-40 worst pf wells, what distinguishes them? ===")
worst = df.nlargest(40, "pf_rmse")
rest = df.drop(worst.index)
for col in ["gr_match_oracle","pos_extrap_rmse","dip_mismatch","pos_lin_resid",
            "frac_seed_div","persist_rmse","gs","gr_nan_frac_ev","pf_minus_pers"]:
    print(f"  {col:18s} worst_med={worst[col].median():8.3f}  rest_med={rest[col].median():8.3f}  "
          f"ratio={worst[col].median()/ (rest[col].median()+1e-9):6.2f}")

# pf_minus_pers > 0 : PF made it WORSE than trivial. How common, and what drives it?
print(f"\n=== SKEPTIC: PF worse than persistence (pf_minus_pers>0) ===")
worse = df["pf_minus_pers"]>0
print(f"  #wells PF worse than persistence = {worse.sum()} / {N} ({100*worse.mean():.1f}%)")
for label, col in checks.items():
    if col in ("pf_seed_max","pf_seed_med"): continue
    sp = spearmanr(df["pf_minus_pers"], df[col]).correlation
    print(f"  pf_minus_pers ~ {label:28s}  sp={sp:7.4f}")
