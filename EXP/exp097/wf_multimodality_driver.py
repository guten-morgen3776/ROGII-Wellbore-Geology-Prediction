#!/usr/bin/env python
"""
exp097 — multimodality_driver
Test claim (b): GR multimodality drives ensemble divergence once difficulty controlled.

Q: Is GR non-uniqueness (ambiguity of the GR=>TVT match) a REAL independent driver of
   particle-filter ensemble divergence (frac_seed_div), or does its apparent effect
   vanish once we control for well difficulty (persist_rmse) and positional
   extrapolation error (pos_lin_resid)?

We use Spearman throughout (rank-based) because several ambiguity proxies
(dominance_mean) have extreme heavy tails. We compute:
  (i)   partial spearman(frac_ambig, frac_seed_div | persist_rmse)
        + robustness: control BOTH persist_rmse AND pos_lin_resid
        + alt proxies: n_modes, dominance (min), dominance_mean, frac_argmax_far
  (ii)  threshold-artifact test: raw dominance_mean and dominance (no <1.3 cut)
  (iii) standardized multiple regression frac_seed_div ~ persist + pos_lin_resid
        + frac_ambig + gr_match_oracle ; which betas survive.
"""
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

DF = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097/merged.csv')
np.set_printoptions(suppress=True)


def rankz(x):
    """rank-transform then z-score (for spearman-style partials / standardized reg on ranks)."""
    r = stats.rankdata(x)
    return (r - r.mean()) / r.std(ddof=0)


def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std(ddof=0)


def partial_spearman(df, x, y, controls):
    """Partial Spearman: rank-transform all, OLS-residualize x and y on controls, corr residuals.
    Returns (r, p, n). p via Pearson on residuals with dof correction."""
    cols = [x, y] + list(controls)
    sub = df[cols].dropna()
    n = len(sub)
    R = {c: rankz(sub[c].values) for c in cols}
    C = np.column_stack([R[c] for c in controls]) if controls else None
    if C is not None:
        C1 = np.column_stack([np.ones(n), C])
        bx, *_ = np.linalg.lstsq(C1, R[x], rcond=None)
        by, *_ = np.linalg.lstsq(C1, R[y], rcond=None)
        rx = R[x] - C1 @ bx
        ry = R[y] - C1 @ by
    else:
        rx, ry = R[x], R[y]
    r = np.corrcoef(rx, ry)[0, 1]
    k = len(controls)
    dof = n - k - 2
    if abs(r) >= 1.0:
        p = 0.0
    else:
        t = r * np.sqrt(dof / (1 - r * r))
        p = 2 * stats.t.sf(abs(t), dof)
    return r, p, n


print("=" * 78)
print("exp097 multimodality_driver — does GR non-uniqueness drive divergence?")
print("=" * 78)
print(f"n wells = {len(DF)} | frac_seed_div>0: {(DF.frac_seed_div>0).sum()} "
      f"(>0.5: {(DF.frac_seed_div>0.5).sum()})  [zero-inflated]")

# ---------------------------------------------------------------------------
# (0) RAW spearman correlations with frac_seed_div (no controls)
# ---------------------------------------------------------------------------
print("\n" + "-" * 78)
print("(0) RAW spearman r with frac_seed_div (no controls)")
print("-" * 78)
proxies = ['frac_ambig', 'dominance', 'dominance_mean', 'n_modes',
           'frac_argmax_far', 'persist_rmse', 'pos_lin_resid', 'gr_match_oracle']
for p in proxies:
    r, pv = stats.spearmanr(DF[p], DF.frac_seed_div)
    print(f"  {p:18s} r={r:+.3f}  p={pv:.2e}")

# ---------------------------------------------------------------------------
# (i) Partial spearman: frac_ambig | persist ; then | persist+pos_lin_resid
#     + same for alternative ambiguity proxies
# ---------------------------------------------------------------------------
print("\n" + "-" * 78)
print("(i) PARTIAL spearman(proxy, frac_seed_div | controls)")
print("-" * 78)
print(f"{'proxy':18s} {'|none':>14s} {'|persist':>14s} {'|persist+poslin':>16s}")
# higher ambiguity should -> more divergence. Note sign convention:
#   frac_ambig, frac_argmax_far, n_modes  : larger = MORE ambiguous
#   dominance, dominance_mean            : larger = LESS ambiguous (so expect NEG r)
amb_proxies = ['frac_ambig', 'dominance', 'dominance_mean', 'n_modes', 'frac_argmax_far']
results_i = {}
for p in amb_proxies:
    r0, p0, _ = partial_spearman(DF, p, 'frac_seed_div', [])
    r1, p1, _ = partial_spearman(DF, p, 'frac_seed_div', ['persist_rmse'])
    r2, p2, _ = partial_spearman(DF, p, 'frac_seed_div', ['persist_rmse', 'pos_lin_resid'])
    results_i[p] = (r0, r1, r2, p0, p1, p2)
    print(f"{p:18s} {r0:+8.3f}(p{p0:.1e}) {r1:+8.3f}(p{p1:.1e}) {r2:+8.3f}(p{p2:.1e})")

print("\n  sign note: frac_ambig/n_modes/frac_argmax_far up = more ambiguous (expect +);")
print("             dominance/dominance_mean up = LESS ambiguous (expect -).")

# ---------------------------------------------------------------------------
# (ii) Threshold-artifact test: frac_ambig uses a <1.3 dominance cut.
#      Compare to raw continuous dominance_mean & dominance (no threshold).
# ---------------------------------------------------------------------------
print("\n" + "-" * 78)
print("(ii) THRESHOLD-ARTIFACT TEST: is frac_ambig's signal a <1.3 cut artifact?")
print("-" * 78)
print("  frac_ambig = frac eval-pts with dominance<1.3 (thresholded).")
print("  dominance (per-well min) and dominance_mean are CONTINUOUS, no threshold.")
print("  If continuous dominance shows the SAME partial signal => not a threshold artifact.")
for p in ['frac_ambig', 'dominance', 'dominance_mean']:
    r1, p1, _ = partial_spearman(DF, p, 'frac_seed_div', ['persist_rmse'])
    r2, p2, _ = partial_spearman(DF, p, 'frac_seed_div', ['persist_rmse', 'pos_lin_resid'])
    print(f"  {p:18s} |persist r={r1:+.3f}(p{p1:.1e})   |persist+poslin r={r2:+.3f}(p{p2:.1e})")

# threshold sweep: recompute "frac_ambig" effect at different thresholds is not possible
# (we only have point summaries). Instead test sensitivity of frac_ambig's partial to
# whether we restrict to wells with frac_ambig<1 (non-saturated).
sat = (DF.frac_ambig >= 1.0).sum()
print(f"\n  NOTE: frac_ambig is SATURATED at 1.0 for {sat}/{len(DF)} wells "
      f"({sat/len(DF)*100:.0f}%). Only {len(DF)-sat} wells carry frac_ambig variation.")
nonsat = DF[DF.frac_ambig < 1.0]
if len(nonsat) > 30:
    r_ns, p_ns = stats.spearmanr(nonsat.frac_ambig, nonsat.frac_seed_div)
    print(f"  Within non-saturated wells (n={len(nonsat)}): "
          f"spearman(frac_ambig, frac_seed_div)={r_ns:+.3f} (p={p_ns:.2e})")

# ---------------------------------------------------------------------------
# (iii) Standardized multiple regression (on RANKS) of frac_seed_div
#       ~ persist + pos_lin_resid + frac_ambig + gr_match_oracle
#       Which standardized betas survive? Also OLS on raw z (for comparison).
# ---------------------------------------------------------------------------
print("\n" + "-" * 78)
print("(iii) STANDARDIZED multiple regression: frac_seed_div ~ "
      "persist + pos_lin_resid + frac_ambig + gr_match_oracle")
print("-" * 78)

preds = ['persist_rmse', 'pos_lin_resid', 'frac_ambig', 'gr_match_oracle']
target = 'frac_seed_div'


def std_regression(df, preds, target, on='rank'):
    sub = df[preds + [target]].dropna()
    n = len(sub)
    if on == 'rank':
        Y = rankz(sub[target].values)
        X = np.column_stack([rankz(sub[c].values) for c in preds])
    else:
        Y = zscore(sub[target].values)
        X = np.column_stack([zscore(sub[c].values) for c in preds])
    X1 = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(X1, Y, rcond=None)
    resid = Y - X1 @ beta
    sse = (resid ** 2).sum()
    sst = ((Y - Y.mean()) ** 2).sum()
    r2 = 1 - sse / sst
    k = X.shape[1]
    dof = n - k - 1
    sigma2 = sse / dof
    XtX_inv = np.linalg.inv(X1.T @ X1)
    se = np.sqrt(np.diag(sigma2 * XtX_inv))
    tvals = beta / se
    pvals = 2 * stats.t.sf(np.abs(tvals), dof)
    return beta, se, tvals, pvals, r2, n


for on in ['rank', 'z']:
    beta, se, tvals, pvals, r2, n = std_regression(DF, preds, target, on=on)
    label = 'RANK-standardized (spearman-style)' if on == 'rank' else 'Z-standardized (pearson-style)'
    print(f"\n  [{label}]  n={n}  R^2={r2:.3f}")
    names = ['(intercept)'] + preds
    for nm, b, t, pv in zip(names, beta, tvals, pvals):
        star = '***' if pv < 0.001 else ('**' if pv < 0.01 else ('*' if pv < 0.05 else ''))
        print(f"    {nm:18s} beta={b:+.3f}  t={t:+.2f}  p={pv:.2e} {star}")

# Also do regression with the BEST continuous ambiguity proxy (dominance_mean, rank)
# substituted for frac_ambig, to confirm robustness of the ambiguity term.
print("\n  [robustness: swap frac_ambig -> dominance_mean (continuous, sign flips)]")
preds2 = ['persist_rmse', 'pos_lin_resid', 'dominance_mean', 'gr_match_oracle']
beta, se, tvals, pvals, r2, n = std_regression(DF, preds2, target, on='rank')
names = ['(intercept)'] + preds2
print(f"    RANK-standardized  n={n}  R^2={r2:.3f}")
for nm, b, t, pv in zip(names, beta, tvals, pvals):
    star = '***' if pv < 0.001 else ('**' if pv < 0.01 else ('*' if pv < 0.05 else ''))
    print(f"    {nm:18s} beta={b:+.3f}  t={t:+.2f}  p={pv:.2e} {star}")

# ---------------------------------------------------------------------------
# (iv) Effect-size comparison: ambiguity vs difficulty.
#      Partial spearman of each on frac_seed_div, controlling for the others.
# ---------------------------------------------------------------------------
print("\n" + "-" * 78)
print("(iv) EFFECT SIZE: partial spearman with frac_seed_div, each controlling the rest")
print("-" * 78)
core = ['persist_rmse', 'pos_lin_resid', 'frac_ambig', 'gr_match_oracle']
for v in core:
    others = [c for c in core if c != v]
    r, pv, n = partial_spearman(DF, v, 'frac_seed_div', others)
    print(f"  {v:18s} partial r={r:+.3f} (p={pv:.2e})  [controls: {', '.join(others)}]")

# ---------------------------------------------------------------------------
# (v) Sanity: zero-inflation — repeat key partial on the 112 divergent wells only
#     (continuous severity model: among wells that diverge, does ambiguity
#      predict HOW MUCH they diverge?)
# ---------------------------------------------------------------------------
print("\n" + "-" * 78)
print("(v) SEVERITY MODEL among divergent wells (frac_seed_div>0, n=112)")
print("-" * 78)
div = DF[DF.frac_seed_div > 0].copy()
for v in ['frac_ambig', 'dominance_mean', 'persist_rmse', 'pos_lin_resid', 'gr_match_oracle']:
    r, pv = stats.spearmanr(div[v], div.frac_seed_div)
    print(f"  raw     {v:18s} r={r:+.3f} (p={pv:.2e})")
for v in ['frac_ambig', 'dominance_mean', 'gr_match_oracle']:
    r, pv, n = partial_spearman(div, v, 'frac_seed_div', ['persist_rmse', 'pos_lin_resid'])
    print(f"  partial {v:18s} | persist+poslin  r={r:+.3f} (p={pv:.2e}) n={n}")

print("\n" + "=" * 78)
print("DONE")
print("=" * 78)
