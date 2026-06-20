#!/usr/bin/env python
"""exp096 wf_gr_mechanism: Test MECHANISM 1 (GR premise) for "PF goes badly wrong".

(a) gr_match_oracle uses TRUE TVT -> assess circularity; re-test GR effect with HONEST
    proxies gs and gr_nan_frac_ev (no truth).
(b) Is GR effect on pf_rmse robust after controlling for intrinsic difficulty persist_rmse
    (partial spearman)?
(c) Does GR-bad raise pf_rmse DIRECTLY or only via frac_seed_div (partial controlling
    frac_seed_div)?
"""
import numpy as np
import pandas as pd
from scipy import stats

CSV = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"
df = pd.read_csv(CSV)
N = len(df)
print(f"N wells = {N}")

# ---- sanity: pooled (n_eval-weighted MS) reconstruct ----
def pooled_rmse(rmse_col):
    w = df["n_eval"].values
    return np.sqrt(np.sum(w * df[rmse_col].values**2) / np.sum(w))
print(f"pooled persist = {pooled_rmse('persist_rmse'):.4f}  (expect 15.9099)")
print(f"pooled PF      = {pooled_rmse('pf_rmse'):.4f}  (expect ~11.169)")
print()

def spearman(a, b):
    r, p = stats.spearmanr(df[a], df[b])
    return r, p

def pearson(a, b):
    r, p = stats.pearsonr(df[a], df[b])
    return r, p

# ---------- helper: partial spearman (rank-based partial correlation) ----------
def partial_spearman(x, y, controls):
    """Partial Spearman of x,y controlling for list `controls`.
    Rank-transform all vars, then linear partial correlation via residualization."""
    R = df[[x, y] + list(controls)].rank().values
    rx = R[:, 0]; ry = R[:, 1]; Z = R[:, 2:]
    # residualize rx and ry on Z (with intercept)
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    bx, *_ = np.linalg.lstsq(Z1, rx, rcond=None)
    by, *_ = np.linalg.lstsq(Z1, ry, rcond=None)
    ex = rx - Z1 @ bx
    ey = ry - Z1 @ by
    r, p = stats.pearsonr(ex, ey)
    # degrees of freedom for p with partials
    n = len(rx); k = Z.shape[1]
    dof = n - 2 - k
    if dof > 0 and abs(r) < 1:
        t = r * np.sqrt(dof / (1 - r**2))
        p = 2 * stats.t.sf(abs(t), dof)
    return r, p, dof

print("=" * 70)
print("(a) CIRCULARITY of gr_match_oracle + HONEST GR proxies")
print("=" * 70)
# gr_match_oracle uses TRUE TVT_eval. The OUTCOME pf_rmse is also error vs TRUE TVT.
# Both share dependence on how 'predictable/regular' the well is near truth -> can inflate.
r_orc, p_orc = spearman("gr_match_oracle", "pf_rmse")
print(f"spearman(gr_match_oracle, pf_rmse) = {r_orc:.4f}  p={p_orc:.2e}  [main-loop said 0.24]")

# Honest GR proxies (no truth):
for proxy in ["gs", "gr_nan_frac_ev"]:
    r, p = spearman(proxy, "pf_rmse")
    rp, pp = pearson(proxy, "pf_rmse")
    print(f"spearman({proxy:>15s}, pf_rmse) = {r:+.4f}  p={p:.2e}   pearson={rp:+.4f}")

# How does the honest proxy relate to the oracle one (is gs a faithful stand-in)?
r_gs_orc, _ = spearman("gs", "gr_match_oracle")
r_nan_orc, _ = spearman("gr_nan_frac_ev", "gr_match_oracle")
print(f"\nspearman(gs, gr_match_oracle)             = {r_gs_orc:+.4f}  (does honest gs track oracle?)")
print(f"spearman(gr_nan_frac_ev, gr_match_oracle) = {r_nan_orc:+.4f}")

# Circularity check: does the oracle measure carry EXTRA pf-signal beyond honest gs?
# If gr_match_oracle's correlation survives controlling for gs AND persist, the 'extra'
# is at least partly the truth-circularity (it knows TRUE TVT regularity).
rpar, ppar, dof = partial_spearman("gr_match_oracle", "pf_rmse", ["gs"])
print(f"\npartial spearman(gr_match_oracle, pf_rmse | gs) = {rpar:+.4f}  p={ppar:.2e} dof={dof}")
rpar2, ppar2, dof2 = partial_spearman("gr_match_oracle", "pf_rmse", ["gs", "persist_rmse"])
print(f"partial spearman(gr_match_oracle, pf_rmse | gs,persist) = {rpar2:+.4f}  p={ppar2:.2e}")

print()
print("=" * 70)
print("(b) GR effect ROBUST after controlling intrinsic difficulty persist_rmse?")
print("=" * 70)
r_pers, _ = spearman("persist_rmse", "pf_rmse")
print(f"spearman(persist_rmse, pf_rmse) = {r_pers:.4f}  (intrinsic difficulty baseline)")
for proxy in ["gs", "gr_nan_frac_ev", "gr_match_oracle"]:
    r0, _ = spearman(proxy, "pf_rmse")
    r1, p1, dof = partial_spearman(proxy, "pf_rmse", ["persist_rmse"])
    print(f"  {proxy:>15s}: raw={r0:+.4f} -> partial|persist={r1:+.4f}  p={p1:.2e}")
    # also: how much does this proxy just track persist?
    rpp, _ = spearman(proxy, "persist_rmse")
    print(f"  {'':>15s}   (spearman {proxy} vs persist = {rpp:+.4f})")

print()
print("=" * 70)
print("(c) DIRECT GR effect vs MEDIATED-via-frac_seed_div?")
print("=" * 70)
r_div, _ = spearman("frac_seed_div", "pf_rmse")
print(f"spearman(frac_seed_div, pf_rmse) = {r_div:.4f}  (dominant correlate per main loop)")
print()
for proxy in ["gs", "gr_nan_frac_ev", "gr_match_oracle"]:
    r0, _ = spearman(proxy, "pf_rmse")
    r1, p1, _ = partial_spearman(proxy, "pf_rmse", ["frac_seed_div"])
    # also does GR-bad PREDICT divergence (the proposed mediator path)?
    r_gd, p_gd = spearman(proxy, "frac_seed_div")
    print(f"  {proxy:>15s}: raw(pf)={r0:+.4f} -> partial|seed_div={r1:+.4f} p={p1:.2e}")
    print(f"  {'':>15s}   path GR->div: spearman({proxy}, frac_seed_div)={r_gd:+.4f} p={p_gd:.2e}")

# Full control: GR | persist + seed_div
print("\n  Full controls (persist_rmse + frac_seed_div):")
for proxy in ["gs", "gr_nan_frac_ev", "gr_match_oracle"]:
    r1, p1, dof = partial_spearman(proxy, "pf_rmse", ["persist_rmse", "frac_seed_div"])
    print(f"  {proxy:>15s}: partial|persist,seed_div = {r1:+.4f}  p={p1:.2e} dof={dof}")

print()
print("=" * 70)
print("STANDARDIZED OLS incremental R^2 (pf_rmse, honest features)")
print("=" * 70)
def std(v):
    return (v - v.mean()) / v.std(ddof=0)
y = std(df["pf_rmse"].values)
def ols_r2(cols):
    X = np.column_stack([np.ones(N)] + [std(df[c].values) for c in cols])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = np.sum((y - pred)**2); ss_tot = np.sum((y - y.mean())**2)
    return 1 - ss_res / ss_tot
print(f"R2[persist]                       = {ols_r2(['persist_rmse']):.4f}")
print(f"R2[persist+gs]                    = {ols_r2(['persist_rmse','gs']):.4f}")
print(f"R2[persist+gs+gr_nan_frac_ev]     = {ols_r2(['persist_rmse','gs','gr_nan_frac_ev']):.4f}")
print(f"R2[persist+frac_seed_div]         = {ols_r2(['persist_rmse','frac_seed_div']):.4f}")
print(f"R2[persist+seed_div+gs+nan]       = {ols_r2(['persist_rmse','frac_seed_div','gs','gr_nan_frac_ev']):.4f}")
print(f"R2[ALL honest+oracle GR]          = {ols_r2(['persist_rmse','frac_seed_div','gs','gr_nan_frac_ev','gr_match_oracle']):.4f}")

# Bonus: top-decile worst PF wells — are they GR-bad?
print()
print("=" * 70)
print("Top-decile WORST pf_rmse wells: GR profile vs rest")
print("=" * 70)
thr = df["pf_rmse"].quantile(0.90)
worst = df[df["pf_rmse"] >= thr]
rest = df[df["pf_rmse"] < thr]
for c in ["gs", "gr_nan_frac_ev", "gr_match_oracle", "persist_rmse", "frac_seed_div"]:
    print(f"  {c:>15s}: worst median={worst[c].median():.3f}  rest median={rest[c].median():.3f}")
