"""
exp096 hypothesis test: MECHANISM 2 (prior / anchor / pos-linearity).

Question: Does ANY prior metric predict pf_rmse BEYOND intrinsic difficulty
(partial correlation controlling persist_rmse)? And test the "GR rescues
prior drift" claim via quartiles of pos_extrap_rmse.

All numbers EXACT from real computation.
"""
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv')
N = len(df)
print(f"N wells = {N}")
print(f"pooled flat persistence (sqrt mean n*persist^2 / sum n) check ...")

# pooled RMSE sanity (weighted by n_eval, since metric is pooled-point RMSE)
def pooled_rmse(rmse, n):
    return np.sqrt(np.sum(n * rmse**2) / np.sum(n))
print("  pooled persist =", round(pooled_rmse(df.persist_rmse.values, df.n_eval.values), 4))
print("  pooled pf      =", round(pooled_rmse(df.pf_rmse.values, df.n_eval.values), 4))

OUT = 'pf_rmse'
CTRL = 'persist_rmse'
PRIORS = ['pos_extrap_rmse', 'dip_mismatch', 'pos_lin_resid', 'pos_range_eval', 'pos_lin_r2']
# reference / competing mechanisms
OTHERS = ['gr_match_oracle', 'frac_seed_div', 'gs', 'gr_nan_frac_ev']

y = df[OUT].values

def spearman(a, b):
    r, p = stats.spearmanr(a, b)
    return r, p

def pearson(a, b):
    r, p = stats.pearsonr(a, b)
    return r, p

def partial_spearman(x, y, z):
    """spearman partial corr of x,y controlling z (rank-based residualization)."""
    rx = stats.rankdata(x); ry = stats.rankdata(y); rz = stats.rankdata(z)
    # residualize ranks on rz (linear)
    def resid(a):
        A = np.column_stack([np.ones_like(rz), rz])
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ coef
    ex = resid(rx); ey = resid(ry)
    r, p = stats.pearsonr(ex, ey)
    return r, p

print("\n=== 1. Raw correlations with pf_rmse (Spearman, Pearson) ===")
for c in PRIORS + OTHERS + [CTRL]:
    sr, sp = spearman(df[c].values, y)
    pr, pp = pearson(df[c].values, y)
    print(f"  {c:18s}  spearman={sr:+.3f} (p={sp:.2e})   pearson={pr:+.3f} (p={pp:.2e})")

print("\n=== 2. PARTIAL spearman with pf_rmse controlling persist_rmse ===")
for c in PRIORS + OTHERS:
    pr, pp = partial_spearman(df[c].values, y, df[CTRL].values)
    sr, _ = spearman(df[c].values, y)
    print(f"  {c:18s}  raw_spearman={sr:+.3f} -> partial(|persist)={pr:+.3f} (p={pp:.2e})")

print("\n=== 3. Incremental R^2: standardized OLS, predicting pf_rmse ===")
def std(a):
    a = np.asarray(a, float); return (a - a.mean())/a.std()
def ols_r2(cols):
    X = np.column_stack([np.ones(N)] + [std(df[c].values) for c in cols])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = np.sum((y-pred)**2); ss_tot = np.sum((y-y.mean())**2)
    return 1 - ss_res/ss_tot, dict(zip(['const']+cols, coef))

r2_base, _ = ols_r2([CTRL])
print(f"  base [persist_rmse] R^2 = {r2_base:.4f}")
r2_priors_only, _ = ols_r2(PRIORS)
print(f"  priors only          R^2 = {r2_priors_only:.4f}")
r2_persist_priors, coefs = ols_r2([CTRL]+PRIORS)
print(f"  persist + ALL priors R^2 = {r2_persist_priors:.4f}   (delta over base = {r2_persist_priors-r2_base:+.4f})")
print("    standardized coefs:", {k: round(v,3) for k,v in coefs.items()})

# each prior incremental on top of persist
print("\n  --- each prior incremental over persist_rmse alone ---")
for c in PRIORS:
    r2c, _ = ols_r2([CTRL, c])
    print(f"    persist + {c:18s} R^2={r2c:.4f}  (delta={r2c-r2_base:+.4f})")

# reference: frac_seed_div incremental
r2_div, _ = ols_r2([CTRL, 'frac_seed_div'])
print(f"\n  REFERENCE persist + frac_seed_div R^2={r2_div:.4f} (delta={r2_div-r2_base:+.4f})")
r2_gr, _ = ols_r2([CTRL, 'gr_match_oracle'])
print(f"  REFERENCE persist + gr_match_oracle R^2={r2_gr:.4f} (delta={r2_gr-r2_base:+.4f})")
r2_all, _ = ols_r2([CTRL,'frac_seed_div','gr_match_oracle']+PRIORS)
print(f"  persist + div + gr_match + ALL priors R^2={r2_all:.4f}")

print("\n=== 4. 'GR rescues prior drift' quartile test (pos_extrap_rmse) ===")
q = df['pos_extrap_rmse']
q1 = q.quantile(0.25); q3 = q.quantile(0.75)
print(f"  pos_extrap_rmse quartile cuts: Q1={q1:.3f} Q3={q3:.3f}")
top = df[q >= q3]      # worst prior drift
bot = df[q <= q1]      # best prior (smallest drift)
for name, sub in [('TOP quartile (worst drift)', top), ('BOTTOM quartile (best prior)', bot)]:
    n = len(sub)
    med_pf = sub.pf_rmse.median()
    mean_pf = sub.pf_rmse.mean()
    frac_fine = (sub.pf_rmse < 10).mean()
    frac_bad = (sub.pf_rmse > 20).mean()
    med_pers = sub.persist_rmse.median()
    med_pmp = sub.pf_minus_pers.median()
    pooled = pooled_rmse(sub.pf_rmse.values, sub.n_eval.values)
    print(f"  {name}: n={n}")
    print(f"      median pf_rmse={med_pf:.3f}  mean={mean_pf:.3f}  pooled={pooled:.3f}")
    print(f"      frac pf<10 (still fine)={frac_fine:.3f}  ({int(frac_fine*n)}/{n})")
    print(f"      frac pf>20 (badly wrong)={frac_bad:.3f}  ({int(round(frac_bad*n))}/{n})")
    print(f"      median persist={med_pers:.3f}  median pf_minus_pers={med_pmp:+.3f}")

# Does prior drift hurt RELATIVE to baseline? Look at pf_minus_pers vs pos_extrap_rmse
print("\n=== 5. Does prior drift make PF WORSE THAN persistence? (pf_minus_pers) ===")
for c in PRIORS:
    sr, sp = spearman(df[c].values, df.pf_minus_pers.values)
    print(f"  pf_minus_pers ~ {c:18s} spearman={sr:+.3f} (p={sp:.2e})")
# quartile on pf_minus_pers
print("  pf_minus_pers by pos_extrap_rmse quartile:")
print(f"      TOP: median pf_minus_pers={top.pf_minus_pers.median():+.3f}, frac(pf>pers)={ (top.pf_minus_pers>0).mean():.3f}")
print(f"      BOT: median pf_minus_pers={bot.pf_minus_pers.median():+.3f}, frac(pf>pers)={ (bot.pf_minus_pers>0).mean():.3f}")

print("\n=== 6. Direct test: when prior drifts, does GR quality decide outcome? ===")
# Among TOP-drift wells, split by GR quality (gr_match_oracle) and see pf outcome
top_sorted = top.copy()
gr_med = top.gr_match_oracle.median()
good_gr = top[top.gr_match_oracle <= gr_med]
bad_gr  = top[top.gr_match_oracle >  gr_med]
print(f"  Within TOP drift quartile (n={len(top)}), split by gr_match_oracle median={gr_med:.3f}:")
print(f"      GOOD GR (low match_oracle): n={len(good_gr)} median pf={good_gr.pf_rmse.median():.3f} frac<10={(good_gr.pf_rmse<10).mean():.3f}")
print(f"      BAD  GR (high match_oracle): n={len(bad_gr)} median pf={bad_gr.pf_rmse.median():.3f} frac<10={(bad_gr.pf_rmse<10).mean():.3f}")

# Interaction: does pos_extrap_rmse matter MORE when GR is bad? (M2 conditional on M1)
print("\n=== 7. Conditional: pos_extrap effect on pf within GR-quality strata ===")
gr_all_med = df.gr_match_oracle.median()
for label, sub in [('GOOD GR half', df[df.gr_match_oracle<=gr_all_med]),
                   ('BAD  GR half', df[df.gr_match_oracle> gr_all_med])]:
    pr, pp = partial_spearman(sub.pos_extrap_rmse.values, sub.pf_rmse.values, sub.persist_rmse.values)
    print(f"  {label}: partial spearman(pos_extrap, pf | persist) = {pr:+.3f} (p={pp:.2e}, n={len(sub)})")

print("\nDONE")
