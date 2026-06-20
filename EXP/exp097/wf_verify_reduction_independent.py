#!/usr/bin/env python3
"""
INDEPENDENT adversarial verification of exp097 reduction_and_completeness claims.
Rerun key numbers from scratch (do NOT import prior agent's helpers).
"""
import numpy as np
import pandas as pd
from scipy import stats

PY = "/Users/aokitenju/.pyenv/versions/3.13.0/bin/python"
m = pd.read_csv("merged.csv")
sweep = pd.read_csv("particle_seed_sweep.csv")
easy = pd.read_csv("easy_overmove.csv")

print("=" * 70)
print("DATA SHAPES")
print("=" * 70)
print("merged:", m.shape, "| sweep:", sweep.shape, "| easy:", easy.shape)
print("merged wells:", m.wid.nunique(), "| frac_seed_div present:", m.frac_seed_div.notna().sum())

def std(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)

# ----------------------------------------------------------------------
# (i) DECOMPOSITION: R2 of frac_seed_div on difficulty + GR-premise
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("(i) DECOMPOSITION  R2(frac_seed_div ~ difficulty + GR-premise)")
print("=" * 70)
diff_cols = ["persist_rmse", "pos_range_eval", "pos_lin_resid"]
gr_cols   = ["gr_match_oracle", "frac_ambig", "frac_argmax_far"]
allc = diff_cols + gr_cols
sub = m.dropna(subset=["frac_seed_div"] + allc).copy()
print("n used:", len(sub))
y = std(sub.frac_seed_div.values)

def ols_r2(X, y):
    X = np.column_stack([np.ones(len(y))] + [std(sub[c].values) for c in X]) if isinstance(X, list) else X
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot

def design(cols):
    return np.column_stack([np.ones(len(sub))] + [std(sub[c].values) for c in cols])

r2_full = ols_r2(design(allc), y)
r2_diff = ols_r2(design(diff_cols), y)
r2_gr   = ols_r2(design(gr_cols), y)
print(f"R2 full           = {r2_full:.4f}  (prior 0.224)")
print(f"R2 difficulty only= {r2_diff:.4f}")
print(f"R2 GR only        = {r2_gr:.4f}")

# Commonality: unique = full - other group
unique_diff = r2_full - r2_gr
unique_gr   = r2_full - r2_diff
shared      = r2_full - unique_diff - unique_gr
print(f"\nCommonality (as % of full R2={r2_full:.4f}):")
print(f"  unique difficulty = {100*unique_diff/r2_full:.1f}%  (prior 89.5)")
print(f"  unique GR-premise = {100*unique_gr/r2_full:.1f}%  (prior 5.3)")
print(f"  shared/common     = {100*shared/r2_full:.1f}%  (prior 5.1)")

# persist_rmse alone share
r2_persist = ols_r2(design(["persist_rmse"]), y)
print(f"\nR2 persist_rmse alone = {r2_persist:.4f} -> {100*r2_persist/r2_full:.1f}% of full (prior LMG 76.8)")

# ----------------------------------------------------------------------
# (ii) ENTANGLEMENT: frac_ambig saturation + the +0.412 artifact
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("(ii) ENTANGLEMENT / frac_ambig saturation")
print("=" * 70)
fa = m.frac_ambig.dropna()
print(f"frac_ambig median = {fa.median():.4f}  (prior 1.0)")
print(f"frac wells frac_ambig==1.0 : {(fa==1.0).mean():.4f}  (prior 0.792)")
print(f"frac wells frac_ambig>0.95 : {(fa>0.95).mean():.4f}")
print(f"dominance median = {m.dominance.median():.5f}  (prior 1.0001)")

# raw spearman frac_ambig vs div
sd = m.dropna(subset=["frac_ambig", "frac_seed_div", "persist_rmse"])
rho_raw, _ = stats.spearmanr(sd.frac_ambig, sd.frac_seed_div)
print(f"\nfrac_ambig raw spearman w/ div = {rho_raw:.4f}  (prior -0.138)")

# Reproduce the prelim's +0.412 artifact: linear polyfit residualization
def resid_linfit(y, x):
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)
ra = resid_linfit(sd.frac_ambig.values, sd.persist_rmse.values)
rd = resid_linfit(sd.frac_seed_div.values, sd.persist_rmse.values)
art_pearson = np.corrcoef(ra, rd)[0, 1]
print(f"PRELIM artifact (linfit-residual pearson) = {art_pearson:.4f}  (prior 0.412)")

# Rank-based partial (residualize ranks)
fr = stats.rankdata(sd.frac_ambig.values)
dr = stats.rankdata(sd.frac_seed_div.values)
pr = stats.rankdata(sd.persist_rmse.values)
rfr = resid_linfit(fr, pr)
rdr = resid_linfit(dr, pr)
rank_partial = np.corrcoef(rfr, rdr)[0, 1]
print(f"rank-based partial frac_ambig|persist = {rank_partial:.4f}  (prior -0.123)")

# div-rate among low-ambig tail vs saturated
sd2 = m.dropna(subset=["frac_ambig", "frac_seed_div"])
low = sd2[sd2.frac_ambig < 1.0]
sat = sd2[sd2.frac_ambig >= 1.0]
print(f"\ndiv-rate (div>0) among frac_ambig<1.0  : {(low.frac_seed_div>0).mean():.4f}  (prior 0.236)")
print(f"div-rate (div>0) among frac_ambig==1.0 : {(sat.frac_seed_div>0).mean():.4f}  (prior 0.121)")

# gr_match_oracle partial | difficulty (rank-based)
sg = m.dropna(subset=["gr_match_oracle", "frac_seed_div", "persist_rmse", "pos_range_eval", "pos_lin_resid"])
def rank_partial_multi(target, given, df):
    tr = stats.rankdata(df[target].values)
    Xg = np.column_stack([np.ones(len(df))] + [stats.rankdata(df[g].values) for g in given])
    yr = stats.rankdata(df["frac_seed_div"].values)
    bt, *_ = np.linalg.lstsq(Xg, tr, rcond=None)
    by, *_ = np.linalg.lstsq(Xg, yr, rcond=None)
    return np.corrcoef(tr - Xg @ bt, yr - Xg @ by)[0, 1]
gmo_partial = rank_partial_multi("gr_match_oracle", ["persist_rmse", "pos_range_eval", "pos_lin_resid"], sg)
print(f"\ngr_match_oracle partial|difficulty (rank) = {gmo_partial:.4f}  (prior +0.133)")

# ----------------------------------------------------------------------
# (a) DIVERGENCE FUNDAMENTAL: n_eval-weighted POOLED rmse
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("(a) DIVERGENCE FUNDAMENTAL  (n_eval-weighted POOLED)")
print("=" * 70)
# merge n_eval onto sweep
sw = sweep.merge(m[["wid", "n_eval"]], on="wid", how="left")
def pooled(df, col, mask=None):
    d = df if mask is None else df[mask]
    d = d.dropna(subset=[col, "n_eval"])
    return np.sqrt(np.sum(d.n_eval * d[col] ** 2) / np.sum(d.n_eval))

div_gt0 = sw.frac_seed_div > 0
print("div>0 pooled:")
print(f"  base = {pooled(sw,'base',div_gt0):.2f}  (prior 21.48)")
print(f"  hiN  = {pooled(sw,'hiN', div_gt0):.2f}  (prior 20.42)")
print(f"  hiS  = {pooled(sw,'hiS', div_gt0):.2f}  (prior 20.36)")
print(f"  hiN improvement % = {100*(pooled(sw,'base',div_gt0)-pooled(sw,'hiN',div_gt0))/pooled(sw,'base',div_gt0):.1f}% (prior 4.9)")

div_gt05 = sw.frac_seed_div > 0.5
bh = sw[sw.bothHi.notna()]
print(f"\ndiv>0.5 pooled (bothHi available n={len(bh)}):")
print(f"  base   = {pooled(sw,'base',div_gt05):.2f}  (prior 33.19)")
print(f"  bothHi = {pooled(bh,'bothHi'):.2f}  (prior 30.28)")

# control: div small (the control wells)
ctrl = sw[sw.frac_seed_div <= 0]
print(f"\ncontrol (div<=0) n={len(ctrl)}:")
print(f"  base = {pooled(ctrl,'base'):.2f}  hiN = {pooled(ctrl,'hiN'):.2f}  (prior 7.56->8.19)")

# ----------------------------------------------------------------------
# (iii) OVER-MOVE: easy wells, GR weakening, honest shrink
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("(iii) OVER-MOVE on easy wells (n_eval-weighted POOLED)")
print("=" * 70)
e = easy.merge(m[["wid", "n_eval"]], on="wid", how="left")
ez = e[e.grp == "easy"].copy()
hd = e[e.grp == "hard"].copy()
print(f"easy n={len(ez)}, hard n={len(hd)}")
for col, prior in [("rmse_base", 8.91), ("rmse_persist", 4.96), ("rmse_gs1", None),
                   ("rmse_gs2", 11.19), ("rmse_gs4", None), ("rmse_gs8", 31.67)]:
    p = pooled(ez, col)
    tag = f" (prior {prior})" if prior is not None else ""
    print(f"  easy {col:12s} pooled = {p:.2f}{tag}")

print(f"\novermove ratio median (easy) = {ez.overmove.median():.3f}  (prior 1.29)")
print(f"move_pred median (easy) = {ez.move_pred.median():.3f}  (prior 6.14)")
print(f"move_true median (easy) = {ez.move_true.median():.3f}  (prior 5.02)")

# HONEST global w*: minimize pooled rmse of pred(w) = persist + w*(pf-persist)
# We don't have per-point preds; reconstruct from per-well quadratic.
# err(w)^2 per well: we have rmse_base (w=1) and rmse_persist (w=0).
# For a per-well linear blend, err(w)^2 is quadratic in w. Need the cross term.
# The exact quadratic needs <e_p * e_pf>; with only endpoints we assume
# err(w)^2 = (1-w)^2*P^2 + w^2*B^2 + 2*w*(1-w)*C, C unknown.
# The prior agent claims they "reconstructed from aggregates". We can only
# bound it. Check what w_star column implies (per-well oracle).
print("\nHONEST shrink check:")
print(f"  per-well oracle w_star mean (easy) = {ez.w_star.mean():.3f}  (prior median ~0.40)")
print(f"  per-well oracle w_star median(easy) = {ez.w_star.median():.3f}")
print(f"  per-well oracle w_star median(hard) = {hd.w_star.median():.3f}  (prior 1.0)")

# per-well oracle pooled (using best of the available; we only have endpoints + w_star)
# If w_star is the per-well oracle, the achieved err at w_star isn't a column.
# Approximate oracle pooled = min over (persist, base) per well as a sanity LOWER bound:
ez["best_endpoint"] = ez[["rmse_base", "rmse_persist"]].min(axis=1)
print(f"  easy pooled min(base,persist) per-well = {pooled(ez,'best_endpoint'):.2f} (oracle endpoint floor)")

# w_star correlations
sw2 = e.dropna(subset=["w_star", "n_eval"])
ez2 = sw2[sw2.grp == "easy"]
for c, prior in [("pos_range_eval", -0.221), ("gr_match_oracle", -0.029)]:
    if c in m.columns:
        merged_ws = ez2.merge(m[["wid", c]], on="wid", how="left")
        rho, _ = stats.spearmanr(merged_ws.w_star, merged_ws[c])
        print(f"  spearman w_star vs {c} (easy) = {rho:.4f}  (prior {prior})")

# ----------------------------------------------------------------------
# (iv) COMPLETENESS: residual correlations
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("(iv) COMPLETENESS  residual of div after GR+difficulty")
print("=" * 70)
X = design(allc)
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta
sub2 = sub.copy()
sub2["resid"] = resid
print(f"unexplained variance share = {1-r2_full:.4f}  (prior 0.776)")
for c, prior in [("pos_extrap_rmse", -0.168), ("n_eval", -0.225),
                 ("eval_md_len", None), ("pos_lin_r2", 0.144)]:
    if c in sub2.columns:
        rho, _ = stats.spearmanr(sub2.resid, sub2[c])
        tag = f" (prior {prior})" if prior is not None else ""
        print(f"  resid spearman vs {c:16s} = {rho:.4f}{tag}")

# overmove vs frac_argmax_far
om = easy.merge(m[["wid", "frac_argmax_far"]], on="wid", how="left").dropna(subset=["overmove","frac_argmax_far"])
rho, _ = stats.spearmanr(om.overmove, om.frac_argmax_far)
print(f"\novermove vs frac_argmax_far spearman = {rho:.4f}  (prior 0.251)")

print("\nDONE")
