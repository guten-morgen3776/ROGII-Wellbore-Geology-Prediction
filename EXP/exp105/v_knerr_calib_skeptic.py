"""
SKEPTIC re-verification of CLAIM:
  "knerr is directionally calibrated but loose, not a tight confidence — it
   explains little eval-error variance and is orthogonal to intrinsic difficulty."

Analyst used: scipy spearmanr full 773; deciles via pd.qcut(knerr_min,10),
per-bin std of rmse_fin averaged.

DIFFERENT METHODS HERE:
 (A) Multiple rank corr estimators: Spearman (recompute), Kendall tau, Pearson
     on rank, Pearson on log10. Bootstrap CI for Spearman (1000 resamples).
 (B) Orthogonality to difficulty: Spearman(knerr,rmse_flat), Kendall,
     AND partial Spearman of knerr~rmse_fin controlling rmse_flat (and vice
     versa) via rank-residual regression -> is the directional signal independent
     of difficulty?
 (C) Variance explained, THREE ways instead of decile-std-averaging:
     (C1) terciles + quintiles within-bin std (different slicing than deciles)
     (C2) global R^2 of an in-sample OLS rmse_fin ~ knerr_min (and log-log)
     (C3) HONEST OOS R^2: GroupKFold (tw_group) regression rmse_fin ~ knerr feats,
          with TWO different fold seeds (shuffle) to test split-stability.
          baseline = predict global mean. Flag in-sample vs OOS.
 Report only printed numbers.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr, kendalltau, rankdata, pearsonr
from sklearn.model_selection import GroupKFold, KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

W = pd.read_pickle("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp105/exp105_well.pkl")
N = len(W)
kn = W["knerr_min"].values
fin = W["rmse_fin"].values
flat = W["rmse_flat"].values
grp = W["tw_group"].values
print("N", N, "groups", W["tw_group"].nunique())

# ---------- (A) directional calibration, multiple estimators ----------
print("\n=== (A) knerr_min vs rmse_fin : multiple estimators ===")
sp = spearmanr(kn, fin).correlation
kt = kendalltau(kn, fin).correlation
pr_rank = pearsonr(rankdata(kn), rankdata(fin))[0]
pr_log = pearsonr(np.log10(kn), np.log10(fin))[0]
print(f"Spearman           = {sp:.4f}")
print(f"Kendall tau        = {kt:.4f}")
print(f"Pearson(rank,rank) = {pr_rank:.4f}  (== Spearman, check)")
print(f"Pearson(log10,log10)= {pr_log:.4f}")
# bootstrap CI for spearman
rng = np.random.default_rng(12345)
boot = []
for _ in range(2000):
    idx = rng.integers(0, N, N)
    boot.append(spearmanr(kn[idx], fin[idx]).correlation)
boot = np.array(boot)
print(f"Spearman bootstrap 95% CI = [{np.percentile(boot,2.5):.3f}, {np.percentile(boot,97.5):.3f}]")

# ---------- (B) orthogonality to intrinsic difficulty ----------
print("\n=== (B) orthogonality to difficulty (rmse_flat=ORACLE difficulty) ===")
sp_kf = spearmanr(kn, flat).correlation
kt_kf = kendalltau(kn, flat).correlation
print(f"Spearman(knerr_min, rmse_flat) = {sp_kf:.4f}")
print(f"Kendall (knerr_min, rmse_flat) = {kt_kf:.4f}")
# partial spearman: rank-residualize
def partial_spear(a, b, c):
    # corr(a,b | c) on ranks via linear residuals of ranks
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    rc1 = np.c_[np.ones(len(rc)), rc]
    res_a = ra - rc1 @ np.linalg.lstsq(rc1, ra, rcond=None)[0]
    res_b = rb - rc1 @ np.linalg.lstsq(rc1, rb, rcond=None)[0]
    return pearsonr(res_a, res_b)[0]
ps = partial_spear(kn, fin, flat)
print(f"partial Spearman(knerr, rmse_fin | rmse_flat) = {ps:.4f}  "
      "(directional signal NOT via difficulty if ~= raw Spearman)")

# ---------- (C1) within-bin std: terciles & quintiles (NOT deciles) ----------
print("\n=== (C1) within-bin rmse_fin std: terciles / quintiles (diff slicing) ===")
g_std = fin.std(ddof=1)
print(f"global rmse_fin std = {g_std:.3f}ft")
for nb in [3, 5, 10]:
    b = pd.qcut(kn, nb, labels=False)
    df = pd.DataFrame({"b": b, "fin": fin})
    # pooled within-bin variance (weighted by n) -> honest residual variance after binning
    parts = df.groupby("b")["fin"]
    within_mean_std = parts.std(ddof=1).mean()
    # variance-decomposition: between-bin / total
    grand = fin.mean()
    ss_tot = ((fin - grand) ** 2).sum()
    ss_between = df.groupby("b")["fin"].apply(lambda s: len(s) * (s.mean() - grand) ** 2).sum()
    eta2 = ss_between / ss_tot
    print(f"  {nb:2d} bins: mean within-bin std = {within_mean_std:.3f}ft | "
          f"eta^2 (var explained by binning) = {eta2:.4f} "
          f"({100*eta2:.1f}% of variance)")

# ---------- (C2) in-sample OLS R^2 ----------
print("\n=== (C2) in-sample OLS R^2 (rmse_fin ~ knerr_min) ===")
X1 = kn.reshape(-1, 1)
r2_lin = LinearRegression().fit(X1, fin).score(X1, fin)
r2_loglog = LinearRegression().fit(np.log10(X1), np.log10(fin)).score(np.log10(X1), np.log10(fin))
print(f"  linear  in-sample R^2 = {r2_lin:.4f}")
print(f"  log-log in-sample R^2 = {r2_loglog:.4f}  (Spearman^2={sp**2:.4f})")

# ---------- (C3) HONEST OOS R^2, GroupKFold, TWO fold seeds ----------
print("\n=== (C3) OOS R^2 rmse_fin ~ knerr feats, GroupKFold(tw_group), baseline=mean ===")
knfeats = ["knerr_min", "knerr_wmean", "knerr_spread", "knerr_nforms"]
Xk = W[knfeats].values
y = fin

def oos_r2(X, seeds):
    out = {}
    for sd in seeds:
        # shuffle group order to get a different fold assignment
        uniq = np.array(sorted(set(grp)))
        rs = np.random.default_rng(sd)
        perm = rs.permutation(len(uniq))
        gmap = {g: i % 5 for g, i in zip(uniq[perm], range(len(uniq)))}
        fold = np.array([gmap[g] for g in grp])
        oof = np.zeros(N)
        for f in range(5):
            tr, te = fold != f, fold == f
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              max_depth=3, random_state=0)
            m.fit(X[tr], y[tr]); oof[te] = m.predict(X[te])
        out[sd] = r2_score(y, oof)
    return out

# baseline predict-the-mean has R^2=0 by construction (r2_score vs mean)
r2_oos = oos_r2(Xk, [1, 7, 42, 100])
print("  HGB knerr-feats OOS R^2 by fold-seed:",
      {k: round(v, 4) for k, v in r2_oos.items()})
print(f"  -> mean OOS R^2 = {np.mean(list(r2_oos.values())):.4f}  "
      f"(stable? spread={max(r2_oos.values())-min(r2_oos.values()):.4f})")

# single-feature OOS linear (knerr_min only) to isolate the loose-but-calibrated signal
def oos_r2_linear(seeds):
    out = {}
    for sd in seeds:
        uniq = np.array(sorted(set(grp)))
        rs = np.random.default_rng(sd)
        perm = rs.permutation(len(uniq))
        gmap = {g: i % 5 for g, i in zip(uniq[perm], range(len(uniq)))}
        fold = np.array([gmap[g] for g in grp])
        oof = np.zeros(N)
        for f in range(5):
            tr, te = fold != f, fold == f
            m = LinearRegression().fit(np.log10(kn[tr]).reshape(-1, 1), np.log10(fin[tr]))
            oof[te] = 10 ** m.predict(np.log10(kn[te]).reshape(-1, 1))
        out[sd] = r2_score(fin, oof)
    return out
r2_lin_oos = oos_r2_linear([1, 7, 42, 100])
print("  log-log knerr_min-only OOS R^2 by seed:",
      {k: round(v, 4) for k, v in r2_lin_oos.items()})

# ---------- compare to analyst's headline numbers ----------
print("\n=== ANALYST CLAIM CHECK ===")
print(f"  analyst Spearman(knerr,rmse_fin)=0.280 ; mine={sp:.3f}")
print(f"  analyst Spearman(knerr,rmse_flat)=0.004 ; mine={sp_kf:.3f}")
print(f"  analyst within-bin std(10)=5.51 vs global 6.20 (~11% removed)")
d10 = pd.qcut(kn, 10, labels=False)
ws10 = pd.DataFrame({"b": d10, "fin": fin}).groupby("b")["fin"].std(ddof=1).mean()
print(f"  mine within-bin std(10 deciles)={ws10:.3f} vs global {g_std:.3f} "
      f"(~{100*(1-(ws10/g_std)**2):.0f}% variance removed if std-ratio squared, "
      f"or {100*(1-ws10/g_std):.0f}% std removed)")

# ---------- FIGURE ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
# binned calibration with quintiles
b5 = pd.qcut(kn, 5, labels=False)
df5 = pd.DataFrame({"b": b5, "kn": kn, "fin": fin, "flat": flat})
agg = df5.groupby("b").agg(km=("kn", "median"), fm=("fin", "mean"),
                           fs=("fin", "std"), flm=("flat", "mean"))
ax[0].errorbar(agg.km, agg.fm, yerr=agg.fs, fmt="o-", capsize=4, label="rmse_fin mean±σ")
ax[0].plot(agg.km, agg.flm, "^--", color="C3", label="rmse_flat (oracle difficulty)")
ax[0].set_xlabel("knerr_min (quintile median)"); ax[0].set_ylabel("eval RMSE ft")
ax[0].set_title(f"Calibration (quintiles)\nSpearman={sp:.2f}, flat-Spearman={sp_kf:.2f}")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

ax[1].scatter(np.log10(kn), np.log10(fin), s=10, alpha=.4)
ax[1].set_xlabel("log10 knerr_min"); ax[1].set_ylabel("log10 rmse_fin")
ax[1].set_title(f"log-log: Pearson={pr_log:.2f}, R²={r2_loglog:.2f}\n"
                f"(loose: huge vertical scatter)")
ax[1].grid(alpha=.3)

ax[2].hist(boot, bins=40, color="C0", alpha=.7)
ax[2].axvline(0.280, color="r", ls="--", label="analyst 0.280")
ax[2].axvline(sp, color="k", label=f"mine {sp:.2f}")
ax[2].set_xlabel("Spearman (bootstrap)"); ax[2].set_title("Spearman bootstrap dist")
ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
plt.tight_layout()
plt.savefig("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp105/v_knerr_calib_skeptic.png", dpi=110)
print("\nsaved v_knerr_calib_skeptic.png")
