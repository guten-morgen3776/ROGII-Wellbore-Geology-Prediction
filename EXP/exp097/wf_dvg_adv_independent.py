"""
Independent adversarial re-verification of exp097 'dip-error primary, not GR incapacity'
and the difficulty_circularity follow-up. Compute everything from scratch.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

WELL = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp097/dip_vs_gr_well.csv"
MET  = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp096/well_metrics.csv"

w = pd.read_csv(WELL)
m = pd.read_csv(MET)

print("=== merge ===")
df = w.merge(m, on="wid", how="left", suffixes=("", "_m"))
print("well rows", len(w), "merged rows", len(df), "missing pf_rmse", df["pf_rmse"].isna().sum())

# Spearman partial correlation via rank-residuals (matches prior agent convention)
def spearman_partial(a, b, c):
    """partial spearman(a,b | c): rank, regress out c (rank) linearly, corr residuals (Pearson on resids)."""
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    def resid(y, x):
        X = np.c_[np.ones_like(x), x]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ beta
    return np.corrcoef(resid(ra, rc), resid(rb, rc))[0, 1]

def sp(a, b):
    return spearmanr(a, b).statistic

# ---- core stated facts (single-seed worst for diverge) ----
print("\n=== PRELIMINARY VERDICT facts (single-seed table) ===")
print("spearman(rmse, mean_abs_diperr) =", round(sp(df.rmse, df.mean_abs_diperr), 3), "[claim +0.74]")
print("spearman(rmse, sum_abs_motion)  =", round(sp(df.rmse, df.sum_abs_motion), 3), "[claim +0.71]")
print("spearman(rmse, med_gsens)       =", round(sp(df.rmse, df.med_gsens), 3), "[claim +0.016]")

print("\n=== group medians ===")
g = df.groupby("mode")
order = ["good", "easy_over", "diverge"]
print("mean_abs_diperr:", {k: round(g.get_group(k).mean_abs_diperr.median(), 4) for k in order}, "[claim 0.012->0.016->0.023]")
print("med_gsens      :", {k: round(g.get_group(k).med_gsens.median(), 4) for k in order}, "[claim 0.128/0.106/0.141]")

# corr_eff defined in prompt = sum_restoring/sum_abs_motion
df["corr_eff"] = df.sum_restoring / df.sum_abs_motion
# absolute restoring (drift GR actually removed)
df["abs_restoring"] = df.sum_restoring.abs()

print("\n=== corr_eff decomposition (numerator flat, denominator doubles) ===")
print("motion (sum_abs_motion) median good/diverge:",
      round(g.get_group("good").sum_abs_motion.median(),1), "/",
      round(g.get_group("diverge").sum_abs_motion.median(),1), "[claim 55.9 / 114.8]")
print("|restoring| median good/diverge:",
      round(df[df["mode"]=="good"].abs_restoring.median(),1), "/",
      round(df[df["mode"]=="diverge"].abs_restoring.median(),1), "[claim 23.3 / 20.4]")
print("corr_eff median good/diverge:",
      round(df[df["mode"]=="good"].corr_eff.median(),3), "/",
      round(df[df["mode"]=="diverge"].corr_eff.median(),3), "[claim 0.435 / 0.082]")

# ---- circularity facts ----
print("\n=== circularity probe ===")
print("spearman(mean_abs_diperr, persist_rmse) =", round(sp(df.mean_abs_diperr, df.persist_rmse), 3), "[claim +0.333]")
print("spearman(sum_abs_motion, pos_range_eval)=", round(sp(df.sum_abs_motion, df.pos_range_eval), 3), "[claim +0.608]")
print("spearman(sum_abs_motion, persist_rmse)  =", round(sp(df.sum_abs_motion, df.persist_rmse), 3), "[claim +0.441]")
print("spearman(mean_abs_diperr, dip_eval_true abs) =", round(sp(df.mean_abs_diperr, df.dip_eval_true.abs()), 3), "[claim +0.436 vs abs_true_dip]")
print("spearman(mean_abs_diperr, dip_mismatch) =", round(sp(df.mean_abs_diperr, df.dip_mismatch), 3), "[claim +0.087]")

print("\n=== partials on single-seed rmse ===")
print("partial(mean_abs_diperr, rmse | persist_rmse) =", round(spearman_partial(df.mean_abs_diperr, df.rmse, df.persist_rmse), 3), "[claim +0.70]")
print("partial(sum_abs_motion,  rmse | persist_rmse) =", round(spearman_partial(df.sum_abs_motion,  df.rmse, df.persist_rmse), 3), "[claim +0.639]")
print("partial(persist_rmse,    rmse | sum_abs_motion)=", round(spearman_partial(df.persist_rmse, df.rmse, df.sum_abs_motion), 3), "[claim +0.233]")
print("partial(med_gsens,       rmse | sum_abs_motion)=", round(spearman_partial(df.med_gsens, df.rmse, df.sum_abs_motion), 3), "[claim +0.02]")

print("\n=== partials on cleaner 32-seed ENSEMBLE pf_rmse ===")
print("partial(mean_abs_diperr, pf_rmse | persist_rmse) =", round(spearman_partial(df.mean_abs_diperr, df.pf_rmse, df.persist_rmse), 3), "[claim +0.643]")
print("partial(sum_abs_motion,  pf_rmse | persist_rmse) =", round(spearman_partial(df.sum_abs_motion,  df.pf_rmse, df.persist_rmse), 3), "[claim +0.563]")
print("partial(persist_rmse,    pf_rmse | sum_abs_motion)=", round(spearman_partial(df.persist_rmse, df.pf_rmse, df.sum_abs_motion), 3), "[claim -0.012]")

print("\n=== corr_eff vs motion as competing drivers ===")
print("spearman(corr_eff, rmse) =", round(sp(df.corr_eff, df.rmse), 3), "[claim -0.479]")
print("partial(sum_abs_motion, rmse | corr_eff) =", round(spearman_partial(df.sum_abs_motion, df.rmse, df.corr_eff), 3), "[claim +0.716]")
print("partial(corr_eff, rmse | sum_abs_motion) =", round(spearman_partial(df.corr_eff, df.rmse, df.sum_abs_motion), 3), "[claim -0.488]")

print("\n=== gsens diverge/good ratio & motion ratio ===")
print("gsens diverge/good =", round(g.get_group("diverge").med_gsens.median()/g.get_group("good").med_gsens.median(),2), "[claim 1.1]")
print("motion diverge/good =", round(g.get_group("diverge").sum_abs_motion.median()/g.get_group("good").sum_abs_motion.median(),2), "[claim 2.05]")

print("\n=== high-motion corrected vs uncorrected gsens (claim 0.133 vs 0.122, no diff) ===")
print("gsens_corr_hi median:", round(df.gsens_corr_hi.median(),3))
print("gsens_unc_hi  median:", round(df.gsens_unc_hi.median(),3))
print("diff median (corr-unc):", round((df.gsens_corr_hi - df.gsens_unc_hi).median(),4))

print("\n=== decomp residual sanity (claim ~0.09 median) ===")
print("|decomp_resid| median:", round(df.decomp_resid.abs().median(),3), " max:", round(df.decomp_resid.abs().max(),3))
