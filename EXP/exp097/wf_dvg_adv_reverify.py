#!/usr/bin/env python3
"""
exp097 ADVERSARIAL RE-VERIFICATION (independent reimplementation).

Goal: refute the verdict "dip-error MAGNITUDE is the primary cause of PF failure,
NOT GR's corrective incapacity" by recomputing every headline number from scratch
with an INDEPENDENT partial-correlation implementation and several extra attacks:

  R1. Reproduce raw spearman headline numbers.
  R2. Independent partial-Spearman (own residualization) + cross-check vs pingouin-style
      formula (correlation-matrix inversion) so a single coding bug cannot pass.
  R3. Try HARD to make a GR-capacity metric (med_gsens, gsens_gap) survive:
      - control for fewer things, different controls, only-diverge subset, etc.
  R4. Circularity attack on dip_mag: is mean_abs_diperr partly an OUTCOME (computed on
      the diverged single-worst-seed trajectory) rather than an ex-ante property?
      Compare single-seed dip_mag vs the seed-independent dip-error one would get on a
      NON-diverged trajectory. (We cannot rerun PF here cheaply, so we test the proxy
      pos_lin_resid / dip_known / dip_eval_true from exp096 which are TRUE-geometry,
      ex-ante quantities, and see if THEY still beat med_gsens.)
  R5. Seed-selection bias attack: diverge uses single WORST seed of 6; good/easy_over
      use seed0. Does this inflate dip_mag for diverge artificially? Check on the clean
      32-seed pf_rmse outcome whether ex-ante geometry metrics still dominate gsens.
"""
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
DVG = f"{ROOT}/EXP/exp097/dip_vs_gr_well.csv"
WM = f"{ROOT}/EXP/exp096/well_metrics.csv"


def rankit(x):
    return stats.rankdata(x)


def partial_spearman_resid(df, a, b, controls):
    """Method 1: residual-based (matches prior agent)."""
    if isinstance(controls, str):
        controls = [controls]
    cols = [a, b] + list(controls)
    sub = df[cols].dropna()
    n = len(sub)
    R = {c: rankit(sub[c].values) for c in cols}
    Z = np.column_stack([R[c] for c in controls] + [np.ones(n)])

    def resid(yv):
        beta, *_ = np.linalg.lstsq(Z, yv, rcond=None)
        return yv - Z @ beta

    ra, rb = resid(R[a]), resid(R[b])
    r, _ = stats.pearsonr(ra, rb)
    dof = n - 2 - len(controls)
    if dof > 0 and abs(r) < 1:
        t = r * np.sqrt(dof / (1 - r * r))
        p = 2 * stats.t.sf(abs(t), dof)
    else:
        p = np.nan
    return r, p, n


def partial_spearman_precision(df, a, b, controls):
    """Method 2: INDEPENDENT cross-check via inverse of the rank-correlation matrix
    (pingouin's algorithm). For a single control this equals the textbook formula.
    For multiple controls it inverts the full Spearman correlation matrix."""
    if isinstance(controls, str):
        controls = [controls]
    cols = [a, b] + list(controls)
    sub = df[cols].dropna()
    R = np.column_stack([rankit(sub[c].values) for c in cols])
    C = np.corrcoef(R, rowvar=False)
    P = np.linalg.pinv(C)
    # partial corr between idx 0 (a) and 1 (b) controlling the rest
    pij = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])
    return pij


def sp(df, a, b):
    sub = df[[a, b]].dropna()
    r, p = stats.spearmanr(sub[a], sub[b])
    return r, p, len(sub)


dvg = pd.read_csv(DVG)
wm = pd.read_csv(WM)
df = dvg.merge(wm, on="wid", how="left")

df["corr_eff"] = df["sum_restoring"] / df["sum_abs_motion"]
df["dip_mag"] = df["mean_abs_diperr"]
df["dip_drift"] = df["sum_abs_motion"]
df["gsens_gap"] = df["gsens_corr_hi"] - df["gsens_unc_hi"]
df["abs_sum_pull"] = df["sum_pull"].abs()

print("N wells =", len(df), " modes:", dict(df["mode"].value_counts()))
print("decomp resid median |.| =", df["decomp_resid"].abs().median().round(4),
      " max =", df["decomp_resid"].abs().max().round(4))

print("\n" + "=" * 70)
print("R1. RAW spearman(rmse, X)  (reproduce headline)")
for m in ["dip_mag", "dip_drift", "med_gsens", "corr_eff", "sum_restoring",
          "sum_pull", "abs_sum_pull", "gsens_gap"]:
    r, p, n = sp(df, "rmse", m)
    print(f"  {m:<16} rho={r:+.3f}  p={p:.2e}  n={n}")

print("\n" + "=" * 70)
print("R2. PARTIAL: two independent methods (resid vs precision-matrix)")
checks = [
    ("rmse", "dip_drift", ["corr_eff"]),
    ("rmse", "dip_mag", ["med_gsens", "corr_eff", "sum_restoring", "sum_pull",
                         "abs_sum_pull", "gsens_gap"]),
    ("rmse", "med_gsens", ["sum_abs_motion"]),
    ("rmse", "gsens_gap", ["sum_abs_motion"]),
    ("rmse", "corr_eff", ["sum_abs_motion"]),
    ("rmse", "corr_eff", ["final_absE"]),
    ("rmse", "sum_restoring", ["sum_abs_motion"]),
]
for a, b, ctrl in checks:
    r1, p1, n = partial_spearman_resid(df, a, b, ctrl)
    r2 = partial_spearman_precision(df, a, b, ctrl)
    flag = "  <-- METHODS DISAGREE" if abs(r1 - r2) > 0.03 else ""
    print(f"  partial({a},{b} | {','.join(ctrl)[:30]:<30}) "
          f"resid={r1:+.3f}  prec={r2:+.3f}  p={p1:.1e}{flag}")

print("\n" + "=" * 70)
print("R3. ATTACK: try to rescue GR-capacity (med_gsens / gsens_gap)")
print("    Spearman pf_rmse(32-seed ensemble) vs capacity:")
for m in ["med_gsens", "gsens_gap", "corr_eff", "dip_mag", "dip_drift"]:
    r, p, n = sp(df, "pf_rmse", m)
    print(f"    pf_rmse vs {m:<14} rho={r:+.3f} p={p:.2e} n={n}")
print("    -- within DIVERGE only (where capacity should matter most) --")
dv = df[df["mode"] == "diverge"]
for m in ["med_gsens", "gsens_gap", "corr_eff", "dip_mag"]:
    r, p, n = sp(dv, "rmse", m)
    print(f"    diverge rmse vs {m:<14} rho={r:+.3f} p={p:.2e} n={n}")
print("    Kruskal-Wallis across modes:")
for m in ["med_gsens", "gsens_gap", "dip_mag", "dip_drift"]:
    sub = [df[df["mode"] == g][m].dropna() for g in ["good", "easy_over", "diverge"]]
    H = stats.kruskal(*sub)
    print(f"    {m:<14} H={H.statistic:.2f} p={H.pvalue:.2e}")

print("\n" + "=" * 70)
print("R4. CIRCULARITY: replace single-seed dip_mag with EX-ANTE TRUE-geometry")
print("    metrics from exp096 (computed from true positions, no PF outcome):")
# pos_lin_resid = how non-linear the true eval trajectory is (geometry difficulty)
# dip_eval_true = true dip in eval zone; dip_mismatch = |known dip - eval dip|
geo = ["pos_lin_resid", "pos_lin_r2", "dip_mismatch", "dip_eval_true", "pos_range_eval"]
for m in geo:
    if m in df.columns:
        r, p, n = sp(df, "pf_rmse", m)
        rr, _, _ = sp(df, "rmse", m)
        print(f"    {m:<16} rho(pf_rmse)={r:+.3f}  rho(rmse)={rr:+.3f}  p={p:.2e}")
print("    Do these EX-ANTE geometry metrics beat med_gsens on pf_rmse?")
r_gsens, _, _ = sp(df, "pf_rmse", "med_gsens")
for m in geo:
    if m in df.columns:
        r, _, _ = sp(df, "pf_rmse", m)
        verdict = "BEATS gsens" if abs(r) > abs(r_gsens) + 0.05 else "~tie/worse"
        print(f"    |rho| {m:<16}={abs(r):.3f} vs gsens {abs(r_gsens):.3f}  {verdict}")

print("\n" + "=" * 70)
print("R5. SEED-SELECTION BIAS: diverge uses WORST-of-6 seed, others seed0.")
print("    Does dip_mag still dominate gsens on the SEED-CLEAN pf_rmse outcome?")
print("    (pf_rmse is 32-seed ensemble; dip_mag here is single-worst-seed -> if")
print("     anything this should HURT dip_mag's correlation, an adversarial test.)")
r_dip, _, _ = sp(df, "pf_rmse", "dip_mag")
r_drift, _, _ = sp(df, "pf_rmse", "dip_drift")
r_g, _, _ = sp(df, "pf_rmse", "med_gsens")
print(f"    pf_rmse vs dip_mag   = {r_dip:+.3f}")
print(f"    pf_rmse vs dip_drift = {r_drift:+.3f}")
print(f"    pf_rmse vs med_gsens = {r_g:+.3f}")
# partial pf_rmse vs dip controlling ALL gr metrics, both methods
gr_all = ["med_gsens", "corr_eff", "sum_restoring", "sum_pull", "abs_sum_pull", "gsens_gap"]
r1, p1, n = partial_spearman_resid(df, "pf_rmse", "dip_mag", gr_all)
r2 = partial_spearman_precision(df, "pf_rmse", "dip_mag", gr_all)
print(f"    partial(pf_rmse, dip_mag | ALL GR) resid={r1:+.3f} prec={r2:+.3f} p={p1:.2e} n={n}")
r1, p1, n = partial_spearman_resid(df, "pf_rmse", "dip_drift", gr_all)
print(f"    partial(pf_rmse, dip_drift| ALL GR) resid={r1:+.3f} p={p1:.2e} n={n}")

print("\n" + "=" * 70)
print("R6. GROUP MEDIANS (reproduce)")
g = df.groupby("mode")[["rmse", "dip_mag", "dip_drift", "med_gsens", "corr_eff"]].median()
g = g.reindex(["good", "easy_over", "diverge"])
print(g.round(4).to_string())
