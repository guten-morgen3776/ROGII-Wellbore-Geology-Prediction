#!/usr/bin/env python
"""
exp097 ADVERSARIAL VERIFICATION of claim (c): easy-well PF over-move is NOT GR-chasing.

Independently re-derives every key number from the RAW easy_overmove.csv (+ merged.csv),
WITHOUT reusing the prior agent's B-recovery algebra where possible. Goal: refute / find
overclaim. Skeptical defaults.

Checks:
 V1 (i)  GR-weakening monotone worsening: pooled (n_eval-weighted) gs1<gs2<gs4<gs8 on easy AND hard.
 V2 (ii) over-move ratio easy median >1 > hard median <1; frac over/under.
 V3 (iii) HONEST single-global-w gain. Two INDEPENDENT routes for B (cross term):
          (a) prior's recover-from-w_star algebra (reproduce),
          (b) DIRECT bound-free: since we only have rmse_base(=PF), rmse_persist, and the
              ORACLE grid w_star (21-pt grid, step .05). The honest single-global-w can be
              bounded WITHOUT knowing B exactly by noting MSE_i(w) is quadratic in w with
              UNKNOWN B_i in [-sqrt(A_i C_i), +sqrt(A_i C_i)]. We compute the global-w RMSE
              under the WORST plausible B (adversarial: B that makes shrink look BEST and
              also B that makes shrink look WORST) to get an honest envelope.
          Also: a fully model-free sanity floor = pure persistence pooled RMSE (w=0),
          which needs NO B at all -> that alone is a guaranteed honest gain.
 V4 (iv) Spearman(overmove, 1-w_star), Spearman(move_pred, 1-w_star).
 V5 SANITY: does pure-persist pooled match merged persist_rmse pooled? (harness sanity)
 V6 OVERCLAIM PROBE: is the 4.23ft "honest" gain really honest, or does it secretly depend
    on the oracle w_star (which IS label info)? The single global w=0.179 is fit on the easy
    set using the labels (it minimizes pooled RMSE on the same easy wells). That is NOT a
    held-out honest number. Quantify the in-sample vs the model-free floor (pure persist).
"""
import numpy as np
import pandas as pd
import scipy.stats as ss

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097"

eo = pd.read_csv(f"{ROOT}/easy_overmove.csv")
mg = pd.read_csv(f"{ROOT}/merged.csv")
eo = eo.merge(mg[["wid", "n_eval"]], on="wid", how="left")
assert eo["n_eval"].isna().sum() == 0, "missing n_eval"

easy = eo[eo.grp == "easy"].copy()
hard = eo[eo.grp == "hard"].copy()


def pooled(rmse, n):
    rmse = np.asarray(rmse, float); n = np.asarray(n, float)
    return np.sqrt(np.sum(n * rmse**2) / np.sum(n))


print("=" * 80)
print("V1 (i) GR-weakening sweep, n_eval-WEIGHTED POOLED RMSE")
print("=" * 80)
for name, df in [("easy", easy), ("hard", hard)]:
    vals = {m: pooled(df[f"rmse_gs{m}"], df.n_eval) for m in [1, 2, 4, 8]}
    mono = vals[1] < vals[2] < vals[4] < vals[8]
    print(f"  {name}: gs1={vals[1]:.4f} gs2={vals[2]:.4f} gs4={vals[4]:.4f} gs8={vals[8]:.4f}  monotone-worse={mono}")
print(f"  easy persist pooled = {pooled(easy.rmse_persist, easy.n_eval):.4f}")

print("=" * 80)
print("V2 (ii) over-move ratio")
print("=" * 80)
for name, df in [("easy", easy), ("hard", hard)]:
    o = df.overmove
    print(f"  {name}: median={o.median():.4f} mean={o.mean():.4f} frac>1={(o>1).mean():.3f} frac<1={(o<1).mean():.3f}")

print("=" * 80)
print("V3 (iii) HONEST single-global-w gain — independent B envelope")
print("=" * 80)
A = easy.rmse_base.values**2     # PF MSE (w=1)
C = easy.rmse_persist.values**2  # persist MSE (w=0)
wst = easy.w_star.values
n = easy.n_eval.values
AC = np.sqrt(A * C)

# Route (a): reproduce prior's recover-from-w_star B
B_rec = np.empty_like(A)
interior = (wst > 0) & (wst < 1)
denom = 1 - 2 * wst
mhalf = interior & (np.abs(denom) <= 1e-9)
mint = interior & (np.abs(denom) > 1e-9)
B_rec[mint] = (C[mint] - wst[mint] * (A[mint] + C[mint])) / denom[mint]
B_rec[mhalf] = 0.5 * (A[mhalf] + C[mhalf]) - 1e-6
B_rec[wst >= 1] = A[wst >= 1]
B_rec[wst <= 0] = C[wst <= 0]
B_rec = np.clip(B_rec, -AC, AC)


def mse_w(w, B):
    return w*w*A + 2*w*(1-w)*B + (1-w)*(1-w)*C


def pooled_global(w, B):
    return np.sqrt(np.sum(n * mse_w(w, B)) / np.sum(n))


ws = np.linspace(0, 1, 1001)
rmse_PF = pooled_global(1.0, B_rec)   # B irrelevant at w=1 -> A only
rmse_pers = pooled_global(0.0, B_rec)  # B irrelevant at w=0 -> C only

# global-w curves under recovered B, and under the two EXTREME B (adversarial envelope)
curve_rec = np.array([pooled_global(w, B_rec) for w in ws])
curve_Bpos = np.array([pooled_global(w, +AC) for w in ws])  # perfect +corr (shrink looks best)
curve_Bneg = np.array([pooled_global(w, -AC) for w in ws])  # perfect -corr (shrink looks worst)

i_rec = curve_rec.argmin(); w_rec, r_rec = ws[i_rec], curve_rec[i_rec]
i_pos = curve_Bpos.argmin(); w_pos, r_pos = ws[i_pos], curve_Bpos[i_pos]
i_neg = curve_Bneg.argmin(); w_neg, r_neg = ws[i_neg], curve_Bneg[i_neg]

# oracle per-well pooled (uses w_star per well, with recovered B)
r_oracle = np.sqrt(np.sum(n * mse_w(wst, B_rec)) / np.sum(n))

print(f"  pure PF (w=1)      pooled = {rmse_PF:.4f}")
print(f"  pure persist (w=0) pooled = {rmse_pers:.4f}   <-- MODEL-FREE honest floor (no B needed)")
print(f"  per-well ORACLE w* pooled = {r_oracle:.4f}   (gain vs PF = {rmse_PF-r_oracle:.4f} ft)")
print(f"  single global w (recovered B):  w*={w_rec:.3f} pooled={r_rec:.4f}  gain={rmse_PF-r_rec:.4f} ft")
print(f"  single global w (B=+sqrt AC) :  w*={w_pos:.3f} pooled={r_pos:.4f}  gain={rmse_PF-r_pos:.4f} ft  [shrink-FAVORING]")
print(f"  single global w (B=-sqrt AC) :  w*={w_neg:.3f} pooled={r_neg:.4f}  gain={rmse_PF-r_neg:.4f} ft  [shrink-HOSTILE]")
print(f"  pct of oracle gain (recovered B) = {100*(rmse_PF-r_rec)/(rmse_PF-r_oracle):.1f}%")
print()
print("  KEY: even pure-persist (w=0, needs NO B and NO label-fit) already beats PF by "
      f"{rmse_PF-rmse_pers:.4f} ft. That is the floor; the 4.23 'global w' number is in-sample fit.")

print("=" * 80)
print("V4 (iv) Spearman correlations")
print("=" * 80)
print(f"  Spearman(overmove, 1-w*) easy = {ss.spearmanr(easy.overmove, 1-easy.w_star).statistic:.3f}")
print(f"  Spearman(move_pred, 1-w*) easy = {ss.spearmanr(easy.move_pred, 1-easy.w_star).statistic:.3f}")

print("=" * 80)
print("V5 SANITY: pure-persist pooled vs merged persist_rmse")
print("=" * 80)
m2 = easy.merge(mg[["wid", "persist_rmse"]].rename(columns={"persist_rmse": "pr_mg"}), on="wid")
print(f"  easy_overmove rmse_persist pooled = {pooled(easy.rmse_persist, easy.n_eval):.4f}")
print(f"  merged persist_rmse        pooled = {pooled(m2.pr_mg, m2.n_eval):.4f}")
print(f"  max abs per-well diff = {np.abs(m2.rmse_persist.values - m2.pr_mg.values).max():.4f}")

print("=" * 80)
print("V6 OVERCLAIM PROBE: is global w=0.179 'honest'? (it is fit on labels of the same set)")
print("=" * 80)
# leave-one-out: fit global w on easy\{i}, apply to i, pool. This removes the i's own label
# from the w fit -> a fairer 'honest' estimate of a single global shrink.
def pooled_mse_at_w(w, mask):
    return np.sum(n[mask] * mse_w(w, B_rec)[mask]) / np.sum(n[mask])

loo_pred_mse = np.empty(len(A))
idx = np.arange(len(A))
for i in idx:
    mask = idx != i
    cm = np.array([pooled_mse_at_w(w, mask) for w in ws])
    w_i = ws[cm.argmin()]
    loo_pred_mse[i] = mse_w(w_i, B_rec)[i]
r_loo = np.sqrt(np.sum(n * loo_pred_mse) / np.sum(n))
print(f"  LOO single-global-w pooled = {r_loo:.4f}  gain vs PF = {rmse_PF-r_loo:.4f} ft")
print(f"  (vs in-sample global-w {r_rec:.4f}; vs model-free persist floor {rmse_pers:.4f})")
print()
print("  Note: w is ONE scalar over 155 wells; LOO≈in-sample expected. The real honesty")
print("  question is whether you can KNOW a well is 'easy' at test time without the label.")
print("  Gate proxy frac_ambig flags 155/155 easy -> circular if 'easy' selection already")
print("  uses persist_rmse (a label-derived quantity). persist_rmse IS computable at test")
print("  time (it's |TVT_input_last - persist| ... actually it's error vs TRUTH => LABEL).")
print("  => probe whether 'easy' (low persist_rmse) is identifiable WITHOUT truth:")
em = easy.merge(mg[["wid","frac_ambig","frac_seed_div","dominance_mean","eval_md_len","n_eval"]].rename(columns={"n_eval":"ne2"}), on="wid")
hm = hard.merge(mg[["wid","frac_ambig","frac_seed_div","dominance_mean","eval_md_len","n_eval"]].rename(columns={"n_eval":"ne2"}), on="wid")
for col in ["frac_ambig","frac_seed_div","dominance_mean","eval_md_len","move_pred"]:
    ev = em[col] if col in em else easy[col]
    hv = hm[col] if col in hm else hard[col]
    print(f"    {col:14s}: easy median={ev.median():.4f}  hard median={hv.median():.4f}")
