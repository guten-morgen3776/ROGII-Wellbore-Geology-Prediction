#!/usr/bin/env python
"""
exp097 — wf_overmove_not_grchasing.py

Tests claim (c): easy-well PF over-move is NOT GR-chasing.

(i)  Confirm rmse_gs1 < rmse_gs2 < rmse_gs4 < rmse_gs8 on EASY wells
     (weakening GR likelihood worsens RMSE) => GR RESTRAINS movement, not chases it.
(ii) over-move ratio = move_pred / move_true; confirm easy median ~1.29 > hard ~0.93.
(iii) HONEST shrink gain. w_star in the data is a PER-WELL ORACLE (grid argmin of the
     shrink that mixes pred = w*PF + (1-w)*persist). We instead compute:
       - SINGLE GLOBAL w fit on the easy set (one scalar), pooled (n_eval-weighted) RMSE
       - persist-gated rule (shrink only wells flagged easy by an honest proxy)
     and report how much of the oracle gain survives honestly.
(iv) Residual over-move structural? (PF has no stay-flat prior).

KEY METHOD NOTE on pooling:
  The sweep / per-well RMSEs are recomputed into n_eval-WEIGHTED POOLED RMSE
  (= sqrt(sum n_i*rmse_i^2 / sum n_i)), which equals the true pooled-RMSE the
  competition uses, NOT the simplified RMS-of-per-well-RMSE.

KEY METHOD NOTE on honest global w without re-running PF:
  Per well, MSE(w) for pred=w*PF+(1-w)*persist is a quadratic:
      MSE(w) = w^2*A + 2*w*(1-w)*B + (1-w)^2*C
  with A = rmse_base^2 (w=1, pure PF), C = rmse_persist^2 (w=0, pure persist),
  B = mean(pf_err * persist_err) (cross term, unknown directly).
  We recover B per well from the oracle grid argmin w_star (step 0.05):
    - interior w*: invert vertex eqn  B = (C - w*(A+C)) / (1 - 2w*)
    - w*=1 (PF best): boundary => dMSE/dw|_1<=0 => B>=A; set B=A (best case for PF)
    - w*=0 (persist best): dMSE/dw|_0>=0 => B>=C; set B=C
  Then the pooled MSE at any global w is  sum_i n_i*MSE_i(w) / sum_i n_i.
  We also bound the honest gain with B_hi = sqrt(A*C) (perfect-corr, MOST favorable
  to shrink) to show the honest gain is robust to B mis-recovery.
"""
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097"

eo = pd.read_csv(f"{ROOT}/easy_overmove.csv")
mg = pd.read_csv(f"{ROOT}/merged.csv")
eo = eo.merge(mg[["wid", "n_eval", "persist_rmse"]].rename(columns={"persist_rmse": "persist_rmse_mg"}),
              on="wid", how="left")
assert eo["n_eval"].isna().sum() == 0


def pooled_rmse(rmse_arr, n_arr):
    rmse_arr = np.asarray(rmse_arr, float)
    n_arr = np.asarray(n_arr, float)
    return np.sqrt(np.sum(n_arr * rmse_arr ** 2) / np.sum(n_arr))


easy = eo[eo["grp"] == "easy"].copy()
hard = eo[eo["grp"] == "hard"].copy()

out = []
def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)

p("=" * 78)
p("(i) GR STRENGTH SWEEP on EASY wells  (gs_mult>1 = WEAKEN GR likelihood)")
p("=" * 78)
p("    n_eval-WEIGHTED POOLED RMSE (true pooled metric), easy set (n=%d wells):" % len(easy))
gs_cols = ["rmse_gs1", "rmse_gs2", "rmse_gs4", "rmse_gs8"]
gs_mult = [1, 2, 4, 8]
pooled_easy = {}
for c, m in zip(gs_cols, gs_mult):
    pr = pooled_rmse(easy[c], easy["n_eval"])
    pooled_easy[m] = pr
    p(f"      gs_mult={m:>2}  pooled RMSE = {pr:8.4f}")
mono = pooled_easy[1] < pooled_easy[2] < pooled_easy[4] < pooled_easy[8]
p(f"    monotone increasing (gs1<gs2<gs4<gs8)? {mono}  => weakening GR WORSENS easy wells")
p(f"    persist pooled (easy) = {pooled_rmse(easy['rmse_persist'], easy['n_eval']):.4f}")
p("")
p("    [simplified RMS-of-per-well-RMSE for comparison to preliminary]:")
for c, m in zip(gs_cols, gs_mult):
    p(f"      gs_mult={m:>2}  RMS-of-RMSE = {np.sqrt(np.mean(easy[c]**2)):8.4f}   median = {easy[c].median():8.4f}")

p("")
p("    Same sweep on HARD wells (for contrast):")
for c, m in zip(gs_cols, gs_mult):
    p(f"      gs_mult={m:>2}  pooled RMSE = {pooled_rmse(hard[c], hard['n_eval']):8.4f}")

p("")
p("=" * 78)
p("(ii) OVER-MOVE RATIO  (move_pred / move_true)")
p("=" * 78)
for name, df in [("easy", easy), ("hard", hard)]:
    o = df["overmove"]
    p(f"    {name}: median={o.median():.4f}  mean={o.mean():.4f}  "
      f"frac>1 (over-move)={ (o>1).mean():.3f}  frac<1={ (o<1).mean():.3f}")
p(f"    Confirms easy median (~1.29) > hard median (~0.93)? "
  f"{easy['overmove'].median() > 1.0 and hard['overmove'].median() < 1.0}")

p("")
p("=" * 78)
p("(iii) HONEST SHRINK GAIN vs ORACLE  (easy set)")
p("=" * 78)

# ---- recover per-well cross term B from oracle grid w_star ----
A = easy["rmse_base"].values ** 2     # MSE at w=1 (pure PF)
C = easy["rmse_persist"].values ** 2  # MSE at w=0 (pure persist)
wst = easy["w_star"].values
n = easy["n_eval"].values

B = np.empty_like(A)
interior = (wst > 0) & (wst < 1)
denom = 1 - 2 * wst
mhalf = interior & (np.abs(denom) <= 1e-9)
mint = interior & (np.abs(denom) > 1e-9)
B[mint] = (C[mint] - wst[mint] * (A[mint] + C[mint])) / denom[mint]
B[mhalf] = 0.5 * (A[mhalf] + C[mhalf]) - 1e-6
B[wst >= 1] = A[wst >= 1]   # PF best => B>=A (best case for PF)
B[wst <= 0] = C[wst <= 0]   # persist best => B>=C
# clip to Cauchy-Schwarz (corr in [-1,1]); grid rounding can push slightly past
B = np.clip(B, -np.sqrt(A * C), np.sqrt(A * C))


def mse_w(w, A, B, C):
    return w * w * A + 2 * w * (1 - w) * B + (1 - w) * (1 - w) * C


def pooled_mse_global(w, A, B, C, n):
    return np.sum(n * mse_w(w, A, B, C)) / np.sum(n)


ws = np.linspace(0, 1, 1001)
# B_hi = perfect positive correlation (most favorable to shrink) as upper-bound on honest gain
B_hi = np.sqrt(A * C)

# baselines
rmse_base_pooled = np.sqrt(pooled_mse_global(1.0, A, B, C, n))
rmse_pers_pooled = np.sqrt(pooled_mse_global(0.0, A, B, C, n))
# oracle per-well (uses w_star per well) — reconstructed pooled
rmse_oracle = np.sqrt(np.sum(n * mse_w(wst, A, B, C)) / np.sum(n))
# also directly from the data: oracle pooled = pooled of min over grid; approximate via mse_w at w_star
p(f"    pooled RMSE  pure PF (w=1)       = {rmse_base_pooled:.4f}")
p(f"    pooled RMSE  pure persist (w=0)  = {rmse_pers_pooled:.4f}")
p(f"    pooled RMSE  PER-WELL ORACLE w*  = {rmse_oracle:.4f}   "
  f"(oracle gain vs PF = {rmse_base_pooled - rmse_oracle:.4f} ft, "
  f"vs persist = {rmse_pers_pooled - rmse_oracle:.4f} ft)")

# single global w (recovered B)
curve = np.array([np.sqrt(pooled_mse_global(w, A, B, C, n)) for w in ws])
i_best = curve.argmin()
w_glob, rmse_glob = ws[i_best], curve[i_best]
# single global w (B_hi best-case)
curve_hi = np.array([np.sqrt(pooled_mse_global(w, A, B_hi, C, n)) for w in ws])
i_hi = curve_hi.argmin()
w_glob_hi, rmse_glob_hi = ws[i_hi], curve_hi[i_hi]

p(f"    pooled RMSE  SINGLE GLOBAL w     = {rmse_glob:.4f}  at w*={w_glob:.3f}  "
  f"(honest gain vs PF = {rmse_base_pooled - rmse_glob:.4f} ft)")
p(f"      [best-case B=sqrt(AC)]  global = {rmse_glob_hi:.4f}  at w*={w_glob_hi:.3f}  "
  f"(gain vs PF = {rmse_base_pooled - rmse_glob_hi:.4f} ft)")

oracle_gain = rmse_base_pooled - rmse_oracle
honest_gain = rmse_base_pooled - rmse_glob
honest_gain_hi = rmse_base_pooled - rmse_glob_hi
p(f"    => fraction of ORACLE gain that survives a single global w: "
  f"{100*honest_gain/max(oracle_gain,1e-9):.1f}% (recovered B), "
  f"{100*honest_gain_hi/max(oracle_gain,1e-9):.1f}% (best-case B)")

# ---- persist-gated rule: shrink toward persist only when an HONEST gate fires ----
# Honest gate must use info available WITHOUT the label. Proxy candidates:
#   gate A: frac_seed_div (ensemble disagreement) high  -> PF unreliable, lean persist
#   gate B: dominance/frac_ambig high -> GR non-unique -> lean persist
#   gate C: move_pred large (PF wants to move a lot) -> suspicious on flat zones
# We test the gate that flags wells to apply the global w; non-flagged keep PF.
gate_src = easy.merge(mg[["wid", "frac_seed_div", "frac_ambig", "dominance_mean"]], on="wid", how="left")
for gname, gcol, thr_list in [
    ("frac_seed_div", "frac_seed_div", [0.2, 0.3, 0.5]),
    ("frac_ambig",    "frac_ambig",    [0.5, 0.7, 0.9]),
    ("move_pred",     None,            [3.0, 5.0, 8.0]),
]:
    if gname == "move_pred":
        gv = easy["move_pred"].values
    else:
        gv = gate_src[gcol].values
    p(f"    persist-gated (gate={gname}): apply global w={w_glob:.2f} only to gated wells")
    for thr in thr_list:
        flag = gv >= thr
        # gated: pred = w_glob*PF+(1-w_glob)*persist for flagged; PF for rest
        w_arr = np.where(flag, w_glob, 1.0)
        rmse_gated = np.sqrt(np.sum(n * mse_w(w_arr, A, B, C)) / np.sum(n))
        p(f"        thr>={thr:<5}: n_flag={flag.sum():3d}  pooled RMSE={rmse_gated:.4f}  "
          f"gain vs PF={rmse_base_pooled-rmse_gated:.4f} ft "
          f"({100*(rmse_base_pooled-rmse_gated)/max(oracle_gain,1e-9):.1f}% of oracle)")

p("")
p("=" * 78)
p("(iv) IS RESIDUAL OVER-MOVE STRUCTURAL (PF lacks a stay-flat prior)?")
p("=" * 78)
# On easy wells PF moves move_pred while truth barely moves (move_true small).
# If over-move were GR-CHASING, weakening GR (gs up) would REDUCE movement/RMSE.
# We already showed gs up WORSENS. Quantify: how much does PF move vs truth on easy,
# and is the global-w shrink (a crude stay-flat prior) the right fix direction.
p(f"    easy: median move_pred={easy['move_pred'].median():.3f} ft, "
  f"median move_true={easy['move_true'].median():.3f} ft  "
  f"(PF moves {easy['move_pred'].median()/easy['move_true'].median():.2f}x the truth)")
p(f"    hard: median move_pred={hard['move_pred'].median():.3f} ft, "
  f"median move_true={hard['move_true'].median():.3f} ft")
# global w<1 means optimum is to PULL PF toward flat persistence => a stay-flat prior helps
p(f"    optimal global w on easy = {w_glob:.3f} (<1 => optimum is to damp PF toward FLAT "
  f"persistence; i.e. a stay-flat prior is the fix, not weaker GR)")
# correlation: does over-move predict how much shrink (1-w*) the oracle wants?
import scipy.stats as ss
sp_om = ss.spearmanr(easy["overmove"], 1 - easy["w_star"]).statistic
sp_mp = ss.spearmanr(easy["move_pred"], 1 - easy["w_star"]).statistic
p(f"    Spearman(overmove, oracle shrink 1-w*) on easy = {sp_om:.3f}")
p(f"    Spearman(move_pred, oracle shrink 1-w*) on easy = {sp_mp:.3f}")

# Save a small summary table
summ = pd.DataFrame({
    "metric": ["pooled_PF", "pooled_persist", "pooled_oracle_w", "pooled_global_w",
               "oracle_gain_ft", "honest_global_gain_ft", "global_w", "easy_overmove_med",
               "hard_overmove_med", "gs1", "gs2", "gs4", "gs8"],
    "value": [rmse_base_pooled, rmse_pers_pooled, rmse_oracle, rmse_glob,
              oracle_gain, honest_gain, w_glob, easy["overmove"].median(),
              hard["overmove"].median(), pooled_easy[1], pooled_easy[2],
              pooled_easy[4], pooled_easy[8]],
})
summ.to_csv(f"{ROOT}/overmove_honest_summary.csv", index=False)
p("")
p("saved: " + f"{ROOT}/overmove_honest_summary.csv")
with open(f"{ROOT}/wf_overmove_not_grchasing.out.txt", "w") as f:
    f.write("\n".join(out))
