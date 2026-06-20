import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
N = len(df)
print(f"N wells = {N}")

# ---- sanity: pooled metrics (n_eval weighting => sqrt(sum(n*mse)/sum(n))) ----
def pooled(rmse, n):
    return np.sqrt(np.sum(n * rmse**2) / np.sum(n))
print("pooled persist =", round(pooled(df.persist_rmse.values, df.n_eval.values), 4))
print("pooled pf      =", round(pooled(df.pf_rmse.values, df.n_eval.values), 4))

# ---- percentile thresholds (70th pct) ----
p70_gr  = df.gr_match_oracle.quantile(0.70)
p70_pos = df.pos_extrap_rmse.quantile(0.70)
print(f"\n70th pct gr_match_oracle = {p70_gr:.4f}")
print(f"70th pct pos_extrap_rmse = {p70_pos:.4f}")

# tercile thresholds (bottom tercile = 'good'/small)
t33_gr  = df.gr_match_oracle.quantile(1/3)
t33_pos = df.pos_extrap_rmse.quantile(1/3)
print(f"bottom-tercile gr_match_oracle <= {t33_gr:.4f}")
print(f"bottom-tercile pos_extrap_rmse <= {t33_pos:.4f}")

# ============================================================
# (a) 20 worst pf_rmse wells: flag GR / prior / divergence
# ============================================================
print("\n" + "="*100)
print("(a) 20 WORST pf_rmse WELLS")
print("="*100)
worst = df.sort_values("pf_rmse", ascending=False).head(20).copy()
worst["f_GR"]  = worst.gr_match_oracle  > p70_gr
worst["f_POS"] = worst.pos_extrap_rmse  > p70_pos
worst["f_DIV"] = worst.frac_seed_div    > 0.1
worst["explained"] = worst.f_GR | worst.f_POS | worst.f_DIV
cols = ["wid","pf_rmse","persist_rmse","pf_minus_pers","frac_seed_div",
        "gr_match_oracle","pos_extrap_rmse","gs","gr_nan_frac_ev","pos_lin_resid",
        "f_GR","f_POS","f_DIV","explained"]
print(worst[cols].to_string(index=False))

nexp = int(worst.explained.sum())
print(f"\nExplained by any of {{GR,prior,div}} : {nexp}/20")
print(f"UNEXPLAINED                          : {20-nexp}/20")
print(f"  flagged by GR  (gr_match>70pct)    : {int(worst.f_GR.sum())}/20")
print(f"  flagged by POS (extrap>70pct)      : {int(worst.f_POS.sum())}/20")
print(f"  flagged by DIV (frac_div>0.1)      : {int(worst.f_DIV.sum())}/20")
print(f"  flagged by DIV ONLY (not GR/POS)   : {int((worst.f_DIV & ~worst.f_GR & ~worst.f_POS).sum())}/20")
print(f"  flagged by GR/POS (M1/M2 either)   : {int((worst.f_GR | worst.f_POS).sum())}/20")
print(f"  flagged by M1/M2 ONLY (no div)     : {int(((worst.f_GR|worst.f_POS) & ~worst.f_DIV).sum())}/20")

# Among the 20 worst, are the unexplained ones explained by divergence vs truly none?
unexp = worst[~worst.explained]
print("\nUNEXPLAINED worst wells (none of GR/POS/DIV):")
if len(unexp):
    print(unexp[cols].to_string(index=False))
else:
    print("  (none)")

# ============================================================
# (b) BOTH good (bottom tercile gr & pos) yet pf_rmse high
# ============================================================
print("\n" + "="*100)
print("(b) BOTH gr_match_oracle & pos_extrap_rmse in BOTTOM TERCILE ('good') yet PF bad")
print("="*100)
both_good = df[(df.gr_match_oracle <= t33_gr) & (df.pos_extrap_rmse <= t33_pos)].copy()
print(f"wells with BOTH good            : {len(both_good)}")
bad_pf   = both_good[both_good.pf_rmse > 12]
worse_th = both_good[both_good.pf_minus_pers > 0]
print(f"  of those, pf_rmse > 12         : {len(bad_pf)}")
print(f"  of those, pf_minus_pers > 0    : {len(worse_th)}")

# union: both-good AND (high pf OR worse than persistence)
bg_bad = both_good[(both_good.pf_rmse > 12) | (both_good.pf_minus_pers > 0)].copy()
bg_bad = bg_bad.sort_values("pf_rmse", ascending=False)
cols2 = ["wid","pf_rmse","persist_rmse","pf_minus_pers","frac_seed_div","pf_seed_max",
         "gr_match_oracle","pos_extrap_rmse","eval_md_len","n_eval",
         "gr_nan_frac_ev","pos_lin_resid","pos_lin_r2","gs","dip_mismatch","pos_range_eval"]
print(f"\nBOTH-good but PF-bad wells ({len(bg_bad)}) — top by pf_rmse:")
print(bg_bad[cols2].head(20).to_string(index=False))

# what distinguishes bg_bad from bg_good?
bg_good = both_good[(both_good.pf_rmse <= 12) & (both_good.pf_minus_pers <= 0)]
print(f"\nWithin BOTH-good group: comparison bad ({len(bg_bad)}) vs good ({len(bg_good)})")
probe = ["frac_seed_div","pf_seed_max","eval_md_len","gr_nan_frac_ev","pos_lin_resid","pos_lin_r2","gs","dip_mismatch","pos_range_eval","persist_rmse","n_eval"]
comp = pd.DataFrame({
    "bad_mean":  bg_bad[probe].mean(),
    "good_mean": bg_good[probe].mean(),
}).round(4)
comp["ratio_bad/good"] = (comp.bad_mean / comp.good_mean).round(3)
print(comp.to_string())

# how many bg_bad are flagged by divergence?
print(f"\nWithin BOTH-good but PF-bad: frac_seed_div>0.1 count = {int((bg_bad.frac_seed_div>0.1).sum())}/{len(bg_bad)}")
print(f"Within BOTH-good but PF-bad: frac_seed_div==0  count = {int((bg_bad.frac_seed_div==0).sum())}/{len(bg_bad)}")

# ============================================================
# (c) Hunt for failure modes outside {M1, M2, divergence}
# ============================================================
print("\n" + "="*100)
print("(c) FAILURE MODES OUTSIDE {M1=GR, M2=prior, divergence} ?")
print("="*100)

# Residual: regress pf_rmse on standardized {gr_match_oracle, pos_extrap_rmse, frac_seed_div}
def z(s):
    return (s - s.mean())/s.std(ddof=0)
X = np.column_stack([np.ones(N), z(df.gr_match_oracle), z(df.pos_extrap_rmse), z(df.frac_seed_div)])
y = df.pf_rmse.values
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
yhat = X @ beta
resid = y - yhat
ss_res = np.sum(resid**2); ss_tot = np.sum((y-y.mean())**2)
print(f"R^2 of pf ~ {{gr_match, pos_extrap, frac_div}} = {1-ss_res/ss_tot:.4f}")
print(f"  betas (intercept, gr, pos, div) = {np.round(beta,4)}")

# correlate the RESIDUAL (unexplained pf) with every other candidate
cands = ["eval_md_len","n_eval","persist_rmse","pf_seed_max","gs","gr_nan_frac_ev",
         "pos_lin_resid","pos_lin_r2","dip_known","dip_eval_true","dip_mismatch","pos_range_eval"]
print("\nSpearman of RESIDUAL (pf unexplained by GR/POS/DIV) vs candidates:")
rows=[]
for c in cands:
    sp = stats.spearmanr(resid, df[c]).correlation
    pe = stats.pearsonr(resid, df[c])[0]
    rows.append((c, sp, pe))
rr = pd.DataFrame(rows, columns=["cand","spearman_resid","pearson_resid"]).sort_values("spearman_resid", key=lambda s:s.abs(), ascending=False)
print(rr.to_string(index=False))

# Also raw spearman of pf_rmse vs everything (for reference)
print("\nRAW Spearman of pf_rmse vs candidates (reference):")
rows=[]
allc = ["frac_seed_div","gr_match_oracle","pos_extrap_rmse","persist_rmse","pf_seed_max",
        "eval_md_len","n_eval","gs","gr_nan_frac_ev","pos_lin_resid","pos_lin_r2",
        "dip_known","dip_eval_true","dip_mismatch","pos_range_eval"]
for c in allc:
    sp = stats.spearmanr(df.pf_rmse, df[c]).correlation
    rows.append((c, sp))
print(pd.DataFrame(rows, columns=["cand","spearman_pf"]).sort_values("spearman_pf", key=lambda s:s.abs(), ascending=False).to_string(index=False))

# Incremental R^2: add candidates one at a time on top of {gr,pos,div}
print("\nIncremental R^2 (each added singly on top of GR/POS/DIV standardized model):")
base_r2 = 1-ss_res/ss_tot
rows=[]
for c in cands:
    Xc = np.column_stack([X, z(df[c])])
    b,*_ = np.linalg.lstsq(Xc, y, rcond=None)
    r = y - Xc@b
    r2 = 1 - np.sum(r**2)/ss_tot
    rows.append((c, r2, r2-base_r2))
print(pd.DataFrame(rows, columns=["add_cand","R2","deltaR2"]).sort_values("deltaR2", ascending=False).to_string(index=False))

# persistence-difficulty channel: does pf track persist_rmse independent of the 3?
print("\nKey check: is intrinsic difficulty (persist_rmse) a 4th mechanism?")
print(f"  spearman pf~persist_rmse (raw)      = {stats.spearmanr(df.pf_rmse, df.persist_rmse).correlation:.4f}")
print(f"  spearman RESID~persist_rmse         = {stats.spearmanr(resid, df.persist_rmse).correlation:.4f}")

# pf_minus_pers: when does PF actively HURT vs baseline?
print("\nPF actively WORSE than persistence (pf_minus_pers>0):")
hurt = df[df.pf_minus_pers>0]
print(f"  count = {len(hurt)}/{N}  ({100*len(hurt)/N:.1f}%)")
for c in ["frac_seed_div","gr_match_oracle","pos_extrap_rmse","pos_lin_resid","gr_nan_frac_ev","eval_md_len"]:
    sp = stats.spearmanr(df.pf_minus_pers, df[c]).correlation
    print(f"  spearman pf_minus_pers ~ {c:18s} = {sp:.4f}")
