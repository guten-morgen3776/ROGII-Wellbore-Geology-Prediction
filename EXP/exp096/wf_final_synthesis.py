#!/usr/bin/env python3
"""exp096 final synthesis verification.
Independently recompute the load-bearing numbers behind the M1/M2/divergence verdict.
Report EXACT numbers from real data.
"""
import numpy as np
import pandas as pd
from scipy import stats

def _ols_resid(y, X):
    """residuals of y on [1,X]; X is (n,k) or (n,)"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)
    return np.asarray(y, dtype=float) - A @ beta

def _ols_rsq(y, X):
    y = np.asarray(y, dtype=float)
    r = _ols_resid(y, X)
    ss_res = np.sum(r**2)
    ss_tot = np.sum((y - y.mean())**2)
    return 1 - ss_res / ss_tot

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
print(f"n wells = {len(df)}")

def pooled_rmse(per_well_rmse, n):
    # pooled = sqrt( sum(n_i * rmse_i^2) / sum(n_i) )
    return np.sqrt(np.sum(n * per_well_rmse**2) / np.sum(n))

# ---- SANITY: pooled RMSEs ----
ne = df["n_eval"].values
pooled_pers = pooled_rmse(df["persist_rmse"].values, ne)
pooled_pf = pooled_rmse(df["pf_rmse"].values, ne)
print("\n=== SANITY ===")
print(f"pooled flat persistence = {pooled_pers:.4f}  (expect 15.9099)")
print(f"pooled PF               = {pooled_pf:.4f}  (expect 11.169)")

def sp(a, b):
    return stats.spearmanr(df[a], df[b], nan_policy="omit").correlation
def pe(a, b):
    m = df[[a, b]].dropna()
    return stats.pearsonr(m[a], m[b])[0]

print("\n=== M1: GR-match premise ===")
print(f"spearman pf~gr_match_oracle = {sp('pf_rmse','gr_match_oracle'):.4f}  (expect 0.243)")
print(f"pearson  pf~gr_match_oracle = {pe('pf_rmse','gr_match_oracle'):.4f}  (expect 0.2334)")
print(f"spearman pf~gs (honest)     = {sp('pf_rmse','gs'):.4f}  (expect 0.0302)")
print(f"pearson  pf~gs (honest)     = {pe('pf_rmse','gs'):.4f}  (expect -0.0209)")
print(f"spearman pf~gr_nan_frac_ev  = {sp('pf_rmse','gr_nan_frac_ev'):.4f}  (expect 0.0423)")

print("\n=== M2: prior/anchor drift ===")
print(f"spearman pf~pos_extrap_rmse = {sp('pf_rmse','pos_extrap_rmse'):.4f}  (expect 0.0752)")
print(f"pearson  pf~pos_extrap_rmse = {pe('pf_rmse','pos_extrap_rmse'):.4f}  (expect 0.068)")
print(f"spearman pf~dip_mismatch    = {sp('pf_rmse','dip_mismatch'):.4f}  (expect 0.0446)")
print(f"spearman pf~pos_lin_resid   = {sp('pf_rmse','pos_lin_resid'):.4f}  (expect 0.1963)")
print(f"pearson  pf~pos_lin_resid   = {pe('pf_rmse','pos_lin_resid'):.4f}  (expect 0.2021)")
print(f"spearman pf~pos_range_eval  = {sp('pf_rmse','pos_range_eval'):.4f}")

print("\n=== Divergence ===")
print(f"spearman pf~frac_seed_div   = {sp('pf_rmse','frac_seed_div'):.4f}  (expect 0.3317)")
print(f"pearson  pf~frac_seed_div   = {pe('pf_rmse','frac_seed_div'):.4f}  (expect 0.6403)")
print(f"pearson  pf~persist_rmse    = {pe('pf_rmse','persist_rmse'):.4f}  (expect 0.3584)")
print(f"spearman pf~persist_rmse    = {sp('pf_rmse','persist_rmse'):.4f}  (expect 0.1573)")
print(f"pearson  pf~pf_seed_med     = {pe('pf_rmse','pf_seed_med'):.4f}")
print(f"spearman pf~pf_seed_med     = {sp('pf_rmse','pf_seed_med'):.4f}")

# ---- Standardized OLS R2 ----
def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)

def ols_r2(cols, target="pf_rmse"):
    sub = df[cols + [target]].dropna()
    X = np.column_stack([zscore(sub[c]).values for c in cols])
    y = zscore(sub[target]).values
    return _ols_rsq(y, X)

m1m2 = ["gr_match_oracle", "pos_extrap_rmse", "dip_mismatch"]
print("\n=== OLS R2 (standardized, pf_rmse) ===")
print(f"R2 M1/M2-only set {m1m2} = {ols_r2(m1m2):.4f}  (expect ~0.0616/0.059)")
print(f"R2 + frac_seed_div = {ols_r2(m1m2+['frac_seed_div']):.4f}  (expect ~0.4313/0.430)")

# honest-only set (no oracle, no seed-derived)
honest = ["gs", "gr_nan_frac_ev", "persist_rmse", "eval_md_len"]
print(f"R2 honest pre-PF set {honest} = {ols_r2(honest):.4f}  (claimed honest ceiling ~0.183)")
honest_full = ["gs", "gr_nan_frac_ev", "persist_rmse", "eval_md_len", "pos_extrap_rmse", "dip_mismatch", "pos_lin_resid", "pos_lin_r2", "pos_range_eval"]
print(f"R2 honest+oracle-geom set = {ols_r2(honest_full):.4f}")

# persist baseline incrementals
print(f"\nR2 persist alone = {ols_r2(['persist_rmse']):.4f}  (expect 0.1285)")
print(f"R2 persist+honestGR (gs,nan) = {ols_r2(['persist_rmse','gs','gr_nan_frac_ev']):.4f}  (expect ~0.129)")
print(f"R2 persist+frac_seed_div = {ols_r2(['persist_rmse','frac_seed_div']):.4f}  (expect ~0.417)")

# ---- Partial correlations controlling persist (+seeddiv) ----
def partial_spearman(x, y, controls):
    sub = df[[x, y] + controls].dropna()
    rx = sub[x].rank().values; ry = sub[y].rank().values
    rc = sub[controls].rank().values
    ex = _ols_resid(rx, rc)
    ey = _ols_resid(ry, rc)
    return stats.pearsonr(ex, ey)[0]

print("\n=== Partial spearman | persist_rmse ===")
print(f"gr_match_oracle = {partial_spearman('gr_match_oracle','pf_rmse',['persist_rmse']):.4f}  (expect 0.2245)")
print(f"gs              = {partial_spearman('gs','pf_rmse',['persist_rmse']):.4f}  (expect 0.0237)")
print(f"pos_extrap_rmse = {partial_spearman('pos_extrap_rmse','pf_rmse',['persist_rmse']):.4f}  (expect 0.0516)")
print(f"dip_mismatch    = {partial_spearman('dip_mismatch','pf_rmse',['persist_rmse']):.4f}  (expect 0.0294)")
print(f"pos_range_eval  = {partial_spearman('pos_range_eval','pf_rmse',['persist_rmse']):.4f}  (expect 0.203)")
print(f"pos_lin_resid   = {partial_spearman('pos_lin_resid','pf_rmse',['persist_rmse']):.4f}  (expect 0.161)")

print("\n=== Partial spearman | persist_rmse + frac_seed_div ===")
print(f"gr_match_oracle = {partial_spearman('gr_match_oracle','pf_rmse',['persist_rmse','frac_seed_div']):.4f}  (expect ~0.196)")
print(f"pos_extrap_rmse = {partial_spearman('pos_extrap_rmse','pf_rmse',['persist_rmse','frac_seed_div']):.4f}")

# ---- M1 within no-divergence subset ----
nodiv = df[df["frac_seed_div"] == 0]
print(f"\n=== Within no-divergence wells (n={len(nodiv)}) ===")
print(f"spearman pf~gr_match_oracle = {stats.spearmanr(nodiv['pf_rmse'],nodiv['gr_match_oracle']).correlation:.4f}  (expect ~0.19)")
print(f"spearman pf~pos_extrap_rmse = {stats.spearmanr(nodiv['pf_rmse'],nodiv['pos_extrap_rmse']).correlation:.4f}")

# ---- Circularity: ensemble rescue ----
print("\n=== Circularity / ensemble rescue ===")
beat_med = (df["pf_rmse"] < df["pf_seed_med"]).mean()
print(f"frac wells ensemble beats per-seed median = {beat_med:.4f}  (expect 0.868)")
pooled_seedmed = pooled_rmse(df["pf_seed_med"].values, ne)
print(f"pooled per-seed-median RMSE = {pooled_seedmed:.4f}  (expect 12.73)")

# div>0.5 wells
d5 = df[df["frac_seed_div"] > 0.5]
print(f"\nwells frac_seed_div>0.5 = {len(d5)}  (expect 25)")
print(f"  frac pf<8 (rescued) = {(d5['pf_rmse']<8).mean():.4f}  (expect 0.20)")
print(f"  median(pf - seed_max) = {(d5['pf_rmse']-d5['pf_seed_max']).median():.4f}  (expect -19.575)")
print(f"  frac pf < seed_med = {(d5['pf_rmse']<d5['pf_seed_med']).mean():.4f}  (expect 0.72)")
# M1 inside failure set
print(f"  spearman pf~gr_match_oracle (within div>0.5) = {stats.spearmanr(d5['pf_rmse'],d5['gr_match_oracle']).correlation:.4f}  (expect ~0.51)")
print(f"  spearman pf~persist_rmse (within div>0.5)    = {stats.spearmanr(d5['pf_rmse'],d5['persist_rmse']).correlation:.4f}")

# all-32-diverge
dall = df[df["frac_seed_div"] >= 0.999]
print(f"\nwells all-32-diverge (>=0.999) = {len(dall)}, pf range [{dall['pf_rmse'].min():.1f},{dall['pf_rmse'].max():.1f}]  (expect 3 wells, 43.6-60.0)")

# ---- 2x2 quadrant medians (M1 vs M2) ----
gr_med = df["gr_match_oracle"].median()
pe_med = df["pos_extrap_rmse"].median()
print(f"\n=== 2x2 quadrant medians (gr_match split={gr_med:.4f}, pos_extrap split={pe_med:.4f}) ===")
def qmed(grhi, pehi):
    mask = ((df["gr_match_oracle"] > gr_med) == grhi) & ((df["pos_extrap_rmse"] > pe_med) == pehi)
    return df.loc[mask, "pf_rmse"].median()
print(f"grLOW peLOW  = {qmed(False,False):.4f}  (expect 4.9893)")
print(f"grLOW peHIGH = {qmed(False,True):.4f}  (expect 5.0305)")
print(f"grHIGH peLOW = {qmed(True,False):.4f}  (expect 6.0606)")
print(f"grHIGH peHIGH= {qmed(True,True):.4f}  (expect 6.6336)")

# ---- pf_minus_pers (PF-specific harm) ----
print("\n=== pf_minus_pers (PF-specific harm) ===")
frac_worse = (df["pf_minus_pers"] > 0).mean()
print(f"frac wells PF worse than persistence = {frac_worse:.4f}  (expect 0.2497)")
print(f"spearman pf_minus_pers~persist_rmse (suppressor) = {sp('pf_minus_pers','persist_rmse'):.4f}  (expect -0.6639)")
print(f"raw spearman pf_minus_pers~frac_seed_div = {sp('pf_minus_pers','frac_seed_div'):.4f}  (expect 0.0603)")
# partial | persist + eval_md_len
print(f"partial pf_minus_pers~frac_seed_div |persist,md = {partial_spearman('frac_seed_div','pf_minus_pers',['persist_rmse','eval_md_len']):.4f}  (expect 0.3603)")
print(f"partial pf_minus_pers~gr_match_oracle |persist,md = {partial_spearman('gr_match_oracle','pf_minus_pers',['persist_rmse','eval_md_len']):.4f}  (expect 0.2075)")
print(f"partial pf_minus_pers~pos_extrap_rmse |persist,md = {partial_spearman('pos_extrap_rmse','pf_minus_pers',['persist_rmse','eval_md_len']):.4f}  (expect 0.0103)")
print(f"partial pf_minus_pers~dip_mismatch |persist,md = {partial_spearman('dip_mismatch','pf_minus_pers',['persist_rmse','eval_md_len']):.4f}  (expect 0.0225)")

# ---- 4th mode: PF over-moves on easy wells (persist quintiles) ----
print("\n=== 4th mode: PF harm by persist quintile ===")
df["pq"] = pd.qcut(df["persist_rmse"], 5, labels=[1,2,3,4,5])
for q in [1,2,3,4,5]:
    sub = df[df["pq"]==q]
    print(f"  P{q}: mean pf_minus_pers={sub['pf_minus_pers'].mean():+.3f}, frac PF worse={ (sub['pf_minus_pers']>0).mean():.3f}, mean pf={sub['pf_rmse'].mean():.3f}, mean persist={sub['persist_rmse'].mean():.3f}")

# ---- SSE concentration ----
print("\n=== SSE concentration ===")
sse = ne * df["pf_rmse"].values**2
tot = sse.sum()
div0 = df["frac_seed_div"] > 0
div25 = df["frac_seed_div"] > 0.25
print(f"frac wells div>0 = {div0.mean():.4f} ({div0.sum()} wells), share of SSE = {sse[div0.values].sum()/tot*100:.2f}%  (expect 56.69)")
print(f"frac wells div>0.5: share of SSE = {sse[(df['frac_seed_div']>0.5).values].sum()/tot*100:.2f}%  (expect 29.62)")
print(f"share of eval points in div>0 wells = {ne[div0.values].sum()/ne.sum()*100:.2f}%")
pooled_excl = pooled_rmse(df.loc[~div25,'pf_rmse'].values, ne[(~div25).values])
print(f"pooled PF excluding div>0.25 wells = {pooled_excl:.4f}  (expect 8.643)")

# ---- predicting frac_seed_div from M1/M2 ----
print("\n=== Can M1/M2 predict frac_seed_div? ===")
print(f"R2 frac_seed_div ~ (gr,gs,nan,pos_lin_resid,pos_lin_r2,dip,pos_extrap,persist) = {ols_r2(['gr_match_oracle','gs','gr_nan_frac_ev','pos_lin_resid','pos_lin_r2','dip_mismatch','pos_extrap_rmse','persist_rmse'],target='frac_seed_div'):.4f}  (expect ~0.2234)")
print(f"spearman frac_seed_div~persist_rmse = {sp('frac_seed_div','persist_rmse'):.4f}  (expect 0.2981)")
print(f"spearman frac_seed_div~pos_lin_resid = {sp('frac_seed_div','pos_lin_resid'):.4f}  (expect 0.2554)")
print(f"spearman frac_seed_div~gr_match_oracle = {sp('frac_seed_div','gr_match_oracle'):.4f}  (expect 0.1664)")

print("\nDONE")
