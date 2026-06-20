#!/usr/bin/env python
"""exp096 confound_pf_vs_pers: how much of pf_rmse is intrinsic difficulty,
and what predicts PF-SPECIFIC harm (pf_minus_pers)?"""
import numpy as np
import pandas as pd
from scipy import stats

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
n = len(df)
print(f"N wells = {n}")

# sanity: pooled RMSE (n_eval weighted, sqrt of mean of square)
def pooled(rmse_col):
    w = df["n_eval"].values
    return np.sqrt(np.sum(w * df[rmse_col].values**2) / w.sum())
print(f"pooled persist = {pooled('persist_rmse'):.4f}")
print(f"pooled pf      = {pooled('pf_rmse'):.4f}")

def sp(a, b):
    m = df[[a, b]].dropna()
    r, p = stats.spearmanr(m[a], m[b])
    return r, p, len(m)

def pe(a, b):
    m = df[[a, b]].dropna()
    r, p = stats.pearsonr(m[a], m[b])
    return r, p, len(m)

print("\n" + "="*70)
print("(a) How much of pf_rmse is just intrinsic difficulty?")
print("="*70)
r, p, k = sp("pf_rmse", "persist_rmse")
print(f"spearman(pf_rmse, persist_rmse)   = {r:.4f}  (p={p:.2e}, n={k})")
r2, p2, _ = pe("pf_rmse", "persist_rmse")
print(f"pearson (pf_rmse, persist_rmse)   = {r2:.4f}  (p={p2:.2e})  R^2={r2**2:.4f}")

# residual of pf after regressing out persistence difficulty (linear OLS)
x = df["persist_rmse"].values
y = df["pf_rmse"].values
A = np.vstack([x, np.ones_like(x)]).T
coef, *_ = np.linalg.lstsq(A, y, rcond=None)
yhat = A @ coef
resid = y - yhat
ss_res = np.sum(resid**2); ss_tot = np.sum((y - y.mean())**2)
print(f"OLS pf ~ persist: slope={coef[0]:.4f}, intercept={coef[1]:.4f}, R^2={1-ss_res/ss_tot:.4f}")
print(f"pf residual (after removing intrinsic difficulty): std={resid.std():.4f}, "
      f"mean={resid.mean():.4f}, max={resid.max():.2f}, min={resid.min():.2f}")
df["pf_resid"] = resid

# how does the leftover pf residual correlate with mechanisms?
print("\nResidual structure: spearman(pf_resid, X) -- what's left after intrinsic difficulty:")
for c in ["frac_seed_div", "gr_match_oracle", "pos_extrap_rmse", "dip_mismatch",
          "gs", "pos_lin_resid", "pos_lin_r2", "eval_md_len", "n_eval", "gr_nan_frac_ev"]:
    r, p, k = sp("pf_resid", c)
    print(f"   pf_resid ~ {c:18s} : {r:+.4f}  (p={p:.2e})")

print("\n" + "="*70)
print("(b) PF-SPECIFIC HARM: pf_minus_pers")
print("="*70)
harm = df["pf_minus_pers"].values
worse = (harm > 0)
print(f"frac wells PF WORSE than persistence (pf_minus_pers>0) = {worse.mean():.4f} "
      f"({worse.sum()}/{n})")
print(f"pf_minus_pers: mean={harm.mean():.4f}, median={np.median(harm):.4f}, "
      f"std={harm.std():.4f}, max={harm.max():.2f}, min={harm.min():.2f}")
# pooled-impact view: sum of (pf^2-pers^2)*w sign
print(f"frac wells PF BETTER (pf_minus_pers<0)                  = {(harm<0).mean():.4f}")

print("\nSpearman of pf_minus_pers vs mechanisms (full 773):")
mechs = ["gr_match_oracle", "pos_extrap_rmse", "dip_mismatch", "frac_seed_div",
         "eval_md_len", "n_eval", "gs", "pos_lin_resid", "pos_lin_r2",
         "persist_rmse", "gr_nan_frac_ev", "pos_range_eval"]
res_full = {}
for c in mechs:
    r, p, k = sp("pf_minus_pers", c)
    res_full[c] = r
    print(f"   pf_minus_pers ~ {c:18s} : {r:+.4f}  (p={p:.2e})")

# Restrict to the harmed subset only (where PF actually hurt)
sub = df[df["pf_minus_pers"] > 0].copy()
print(f"\nWITHIN harmed subset only (n={len(sub)}): spearman(pf_minus_pers, X):")
for c in mechs:
    m = sub[["pf_minus_pers", c]].dropna()
    r, p = stats.spearmanr(m["pf_minus_pers"], m[c])
    print(f"   pf_minus_pers ~ {c:18s} : {r:+.4f}  (p={p:.2e})")

print("\n" + "="*70)
print("(c) Is eval_md_len / n_eval a confound driving everything?")
print("="*70)
for tgt in ["pf_rmse", "persist_rmse", "pf_minus_pers", "frac_seed_div",
            "gr_match_oracle", "pos_extrap_rmse"]:
    r1, _, _ = sp(tgt, "eval_md_len")
    r2, _, _ = sp(tgt, "n_eval")
    print(f"   {tgt:16s}: spearman~eval_md_len={r1:+.4f}  ~n_eval={r2:+.4f}")
print(f"   corr(eval_md_len, n_eval) spearman = {sp('eval_md_len','n_eval')[0]:.4f}")

# Partial correlation: pf_minus_pers vs frac_seed_div controlling for eval_md_len & persist_rmse
def partial_spearman(target, x, controls):
    """rank-based partial correlation."""
    cols = [target, x] + controls
    m = df[cols].dropna()
    R = m.rank()
    def resid_of(col):
        Y = R[col].values
        X = np.column_stack([R[c].values for c in controls] + [np.ones(len(R))])
        b, *_ = np.linalg.lstsq(X, Y, rcond=None)
        return Y - X @ b
    rt = resid_of(target); rx = resid_of(x)
    rr, pp = stats.pearsonr(rt, rx)
    return rr, pp, len(m)

print("\nPartial spearman (control for eval_md_len AND persist_rmse):")
for x in ["frac_seed_div", "gr_match_oracle", "pos_extrap_rmse", "dip_mismatch", "gs"]:
    rr, pp, k = partial_spearman("pf_minus_pers", x, ["eval_md_len", "persist_rmse"])
    r0, _, _ = sp("pf_minus_pers", x)
    print(f"   pf_minus_pers ~ {x:16s}: raw={r0:+.4f}  partial={rr:+.4f}  (p={pp:.2e})")

print("\nPartial spearman for pf_resid (control eval_md_len only):")
for x in ["frac_seed_div", "gr_match_oracle", "pos_extrap_rmse", "dip_mismatch"]:
    rr, pp, k = partial_spearman("pf_resid", x, ["eval_md_len"])
    print(f"   pf_resid ~ {x:16s}: partial={rr:+.4f}  (p={pp:.2e})")

print("\n" + "="*70)
print("Standardized OLS regressions for pf_minus_pers (R^2 build-up)")
print("="*70)
def std_ols(cols):
    m = df[["pf_minus_pers"] + cols].dropna()
    Y = (m["pf_minus_pers"] - m["pf_minus_pers"].mean()) / m["pf_minus_pers"].std()
    Xs = []
    for c in cols:
        Xs.append((m[c] - m[c].mean()) / m[c].std())
    X = np.column_stack(Xs + [np.ones(len(m))])
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    yh = X @ b
    r2 = 1 - np.sum((Y - yh)**2) / np.sum((Y - Y.mean())**2)
    return r2, dict(zip(cols, b[:-1])), len(m)

for cols in [["gr_match_oracle"],
             ["pos_extrap_rmse"],
             ["dip_mismatch"],
             ["gr_match_oracle", "pos_extrap_rmse", "dip_mismatch"],
             ["frac_seed_div"],
             ["gr_match_oracle", "pos_extrap_rmse", "dip_mismatch", "frac_seed_div"],
             ["gr_match_oracle", "pos_extrap_rmse", "dip_mismatch", "frac_seed_div", "eval_md_len"]]:
    r2, betas, k = std_ols(cols)
    bs = ", ".join(f"{c}={betas[c]:+.3f}" for c in cols)
    print(f"   R^2={r2:.4f} | {bs}")

# How much of the pooled WORSENING (where PF is worse) comes from divergent wells?
print("\n" + "="*70)
print("Divergence link to harm")
print("="*70)
div = df["frac_seed_div"] > 0
print(f"wells with ANY seed divergence (frac_seed_div>0): {div.sum()} ({div.mean():.4f})")
print(f"  among them: frac PF worse than pers = {(df.loc[div,'pf_minus_pers']>0).mean():.4f}, "
      f"mean pf_minus_pers={df.loc[div,'pf_minus_pers'].mean():.4f}")
print(f"  no-div wells:  frac PF worse than pers = {(df.loc[~div,'pf_minus_pers']>0).mean():.4f}, "
      f"mean pf_minus_pers={df.loc[~div,'pf_minus_pers'].mean():.4f}")
