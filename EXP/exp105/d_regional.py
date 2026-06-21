"""
exp105 d_regional: Is good-vs-bad a REGIONAL / typewell-group property?

Strictly OUT-OF-SAMPLE evidence (GroupKFold on tw_group) for any
"X predicts good/bad" claim. ORACLE columns (rmse_fin, rmse_flat, gain,
err_*, *_frac) are TARGETS only, never predictors.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats
from sklearn.model_selection import GroupKFold

RNG = np.random.RandomState(0)

w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
w["gain"] = w["rmse_fin"] - w["rmse_flat"]  # ORACLE
# merge centroids from exp026 table.csv (case == wid)
t = pd.read_csv("EXP/exp026/table.csv").set_index("case")
w["cx"] = t["cx"].reindex(w.index).values
w["cy"] = t["cy"].reindex(w.index).values

N = len(w)
print("=" * 70)
print(f"N wells = {N}, groups = {w.tw_group.nunique()}")
print("centroid NaN:", w[["cx", "cy"]].isna().sum().to_dict())

# ----------------------------------------------------------------------
# Q1. Variance decomposition (ICC / one-way ANOVA eta^2) BETWEEN vs WITHIN groups
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q1. VARIANCE DECOMPOSITION (between-group vs within-group)")


def anova_eta2(values, groups):
    """one-way ANOVA eta^2 = SS_between / SS_total ; plus ICC(1)."""
    df = pd.DataFrame({"v": values, "g": groups})
    grand = df["v"].mean()
    ss_total = ((df["v"] - grand) ** 2).sum()
    gm = df.groupby("g")["v"]
    ss_between = (gm.count() * (gm.mean() - grand) ** 2).sum()
    eta2 = ss_between / ss_total
    # ICC(1) one-way random effects
    k = len(df)
    K = df["g"].nunique()
    ms_between = ss_between / (K - 1)
    ms_within = (ss_total - ss_between) / (k - K)
    # average group size (harmonic-ish); use n0
    ni = gm.count().values
    n0 = (k - (ni ** 2).sum() / k) / (K - 1)
    icc = (ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)
    return eta2, icc, ss_between, ss_total


for col in ["rmse_fin", "gain"]:
    eta2, icc, ssb, sst = anova_eta2(w[col].values, w["tw_group"].values)
    F, p = stats.f_oneway(*[g[col].values for _, g in w.groupby("tw_group")])
    print(f"  {col:9s}: eta^2(between)={eta2:.3f}  ICC(1)={icc:.3f}  "
          f"ANOVA F={F:.2f} p={p:.2e}")

# Are bad wells clustered? per-group mean rmse_fin spread
gstat = w.groupby("tw_group").agg(
    n=("rmse_fin", "size"),
    mean_fin=("rmse_fin", "mean"),
    med_fin=("rmse_fin", "median"),
    frac_bad=("rmse_fin", lambda s: (s > w["rmse_fin"].quantile(0.90)).mean()),
)
glob_q90 = w["rmse_fin"].quantile(0.90)
print(f"  global rmse_fin q90 = {glob_q90:.2f}")
print(f"  per-group mean rmse_fin: min={gstat.mean_fin.min():.2f} "
      f"max={gstat.mean_fin.max():.2f} std={gstat.mean_fin.std():.2f}")
# top/bottom 5 groups by mean
gs = gstat.sort_values("mean_fin")
print("  BEST 5 groups (mean rmse_fin):",
      [(int(i), round(r.mean_fin, 2), int(r.n)) for i, r in gs.head(5).iterrows()])
print("  WORST 5 groups (mean rmse_fin):",
      [(int(i), round(r.mean_fin, 2), int(r.n)) for i, r in gs.tail(5).iterrows()])
# concentration: what frac of tail wells (top 10% rmse) live in worst groups
tail = w["rmse_fin"] > glob_q90
worst_groups = gs.tail(10).index
frac_tail_in_worst10grp = tail[w["tw_group"].isin(worst_groups)].sum() / tail.sum()
print(f"  fraction of tail (top-10% rmse) wells in the 10 worst-mean groups = "
      f"{frac_tail_in_worst10grp:.3f}  (if even ~ {len(worst_groups)/54:.3f} groups share)")

# ----------------------------------------------------------------------
# Q2. group_size effect + singletons
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q2. group_size & singletons (sparse reference = worse?)")
rho_gs, p_gs = stats.spearmanr(w["group_size"], w["rmse_fin"])
print(f"  Spearman(group_size, rmse_fin) = {rho_gs:.3f} (p={p_gs:.2e})")
sing = w["group_size"] == 1
print(f"  singletons (n={sing.sum()}): rmse_fin mean={w.loc[sing,'rmse_fin'].mean():.2f} "
      f"median={w.loc[sing,'rmse_fin'].median():.2f}")
print(f"  rest      (n={(~sing).sum()}): rmse_fin mean={w.loc[~sing,'rmse_fin'].mean():.2f} "
      f"median={w.loc[~sing,'rmse_fin'].median():.2f}")
U, pmw = stats.mannwhitneyu(w.loc[sing, "rmse_fin"], w.loc[~sing, "rmse_fin"],
                            alternative="two-sided")
print(f"  Mann-Whitney singleton vs rest p={pmw:.3f}")
# confound check: do singletons also have higher knerr / frac_extrap?
for c in ["knerr_wmean", "knerr_min", "frac_extrap", "nbdist_mean", "nb_area_log"]:
    print(f"    {c:12s}: singleton={w.loc[sing,c].median():.3f}  "
          f"rest={w.loc[~sing,c].median():.3f}")
# partial: regress out knerr & frac_extrap, does group_size survive on residual rmse?
from numpy.linalg import lstsq
Xc = np.column_stack([np.ones(N), w["knerr_wmean"], w["frac_extrap"]])
beta, *_ = lstsq(Xc, w["rmse_fin"].values, rcond=None)
resid = w["rmse_fin"].values - Xc @ beta
rho_part, p_part = stats.spearmanr(w["group_size"], resid)
print(f"  Spearman(group_size, rmse_resid|knerr,frac_extrap) = {rho_part:.3f} "
      f"(p={p_part:.2e})  -> if ~0, group_size effect is CONFOUNDED")

# ----------------------------------------------------------------------
# Q3. Leave-one-group-out: GROUP-MEAN PRIOR as a leak-free predictor of rmse_fin
#     For each well, group prior = mean rmse_fin of OTHER wells in same group
#     (leave-one-out within group). Singletons -> global mean fallback.
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q3. GROUP-MEAN PRIOR (leave-one-out within group) -> OOS predictor")
y = w["rmse_fin"].values
grp = w["tw_group"].values
glob_mean = y.mean()
prior = np.empty(N)
for i in range(N):
    g = grp[i]
    same = (grp == g)
    same[i] = False
    if same.sum() == 0:
        prior[i] = glob_mean  # singleton: no group info -> global mean
    else:
        prior[i] = y[same].mean()


def oos_r2(yt, yp):
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot


r2_prior = oos_r2(y, prior)
rho_prior, _ = stats.spearmanr(prior, y)
print(f"  group-mean prior (LOO):  OOS R^2 = {r2_prior:.3f}  "
      f"Spearman = {rho_prior:.3f}")
# excluding singletons (where prior == global mean by construction)
nonsing = ~sing.values
r2_ns = oos_r2(y[nonsing], prior[nonsing])
rho_ns, _ = stats.spearmanr(prior[nonsing], y[nonsing])
print(f"  ... non-singletons only:  OOS R^2 = {r2_ns:.3f}  Spearman = {rho_ns:.3f}")
print(f"  (baseline predict-global-mean OOS R^2 = 0 by definition)")

# Also rank-classification: does group prior identify tail (top-10%) wells?
from sklearn.metrics import roc_auc_score
auc_prior = roc_auc_score(tail.values, prior)
print(f"  group-prior AUC for predicting tail(top-10% rmse) = {auc_prior:.3f}")

# ----------------------------------------------------------------------
# Q4. Group prior vs / + knerr OUT-OF-SAMPLE (GroupKFold), and spatial sparsity
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("Q4. OOS comparison: knerr vs group-prior vs combined (GroupKFold tw_group)")
from sklearn.ensemble import HistGradientBoostingRegressor

LEAK = ["knerr_min", "knerr_wmean", "knerr_spread", "knerr_nforms",
        "frac_extrap", "mean_h", "max_h", "p90_h", "h_start", "h_end",
        "md_cross0", "dip_pred", "max_absdrift_pred", "mean_drift_pred",
        "nbR", "align", "nbdist_mean", "nb_maxgap_deg", "nb_area_log",
        "nb_spread", "reach_ratio", "n_eval", "md_len", "well_len",
        "n_known", "md_known_len", "anchor_tvt", "z_range_eval",
        "gr_tw_rmse_known", "gr_tw_corr_known", "gr_tw_cov", "group_size"]

gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(w, groups=grp))


def cv_predict(feat_cols, use_group_prior=False):
    pred = np.empty(N)
    for tr, te in folds:
        Xtr = w.iloc[tr][feat_cols].values if feat_cols else None
        Xte = w.iloc[te][feat_cols].values if feat_cols else None
        ytr = y[tr]
        # group prior computed ONLY from train wells (test groups absent -> global)
        if use_group_prior:
            gm = pd.Series(ytr, index=grp[tr]).groupby(level=0).mean()
            gp_tr = pd.Series(grp[tr]).map(gm).fillna(ytr.mean()).values.reshape(-1, 1)
            gp_te = pd.Series(grp[te]).map(gm).fillna(ytr.mean()).values.reshape(-1, 1)
            Xtr = gp_tr if Xtr is None else np.hstack([Xtr, gp_tr])
            Xte = gp_te if Xte is None else np.hstack([Xte, gp_te])
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          max_depth=3, min_samples_leaf=20,
                                          random_state=0)
        m.fit(Xtr, ytr)
        pred[te] = m.predict(Xte)
    return pred


# NOTE: with GroupKFold the group prior for a TEST group is unknown (group held out)
#  -> by construction group-prior collapses to global mean in pure GroupKFold.
#  This is the HONEST test of "is region transferable to UNSEEN groups": it cannot be.
#  The Q3 LOO prior is the realistic deployment (groups ARE known at predict time).
knerr_only = ["knerr_min", "knerr_wmean", "knerr_spread", "knerr_nforms"]
res = {}
res["knerr_only"] = cv_predict(knerr_only)
res["all_leakfree"] = cv_predict(LEAK)
res["all+groupprior(GKF)"] = cv_predict(LEAK, use_group_prior=True)
for k, p in res.items():
    print(f"  {k:24s}: OOS R^2 = {oos_r2(y, p):.3f}  "
          f"Spearman = {stats.spearmanr(p, y)[0]:.3f}")

print("\n  --- Realistic deployment (groups KNOWN at predict time) ---")
print(f"  group-LOO-prior alone        : OOS R^2 = {r2_prior:.3f} "
      f"Spearman = {rho_prior:.3f}  AUC_tail={auc_prior:.3f}")
# combine LOO prior + knerr-only via simple stacked HGB but with prior as feature
# (honest: prior is LOO so no self-leak)
pred_combo = np.empty(N)
for tr, te in folds:
    Xtr = np.column_stack([w.iloc[tr][knerr_only].values, prior[tr]])
    Xte = np.column_stack([w.iloc[te][knerr_only].values, prior[te]])
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                      max_depth=3, min_samples_leaf=20,
                                      random_state=0)
    m.fit(Xtr, y[tr])
    pred_combo[te] = m.predict(Xte)
print(f"  knerr + LOO-group-prior      : OOS R^2 = {oos_r2(y, pred_combo):.3f} "
      f"Spearman = {stats.spearmanr(pred_combo, y)[0]:.3f}")

# ----------------------------------------------------------------------
# Spatial: are bad wells in sparse / edge regions?
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("SPATIAL: bad wells vs sparse/edge location")
# distance of well centroid from field center (edge proxy)
mx, my = w["cx"].mean(), w["cy"].mean()
w["dist_center"] = np.sqrt((w["cx"] - mx) ** 2 + (w["cy"] - my) ** 2)
for c in ["dist_center", "nbdist_mean", "nb_area_log", "reach_ratio"]:
    rho, p = stats.spearmanr(w[c], w["rmse_fin"])
    print(f"  Spearman({c:12s}, rmse_fin) = {rho:.3f} (p={p:.2e})")

# ----------------------------------------------------------------------
# FIGURE
# ----------------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(16, 9))

# (a) per-group mean rmse_fin (sorted) with within-group spread
gsorted = gstat.sort_values("mean_fin")
ax[0, 0].errorbar(range(len(gsorted)), gsorted["mean_fin"],
                  fmt="o", ms=4, color="C0")
ax[0, 0].axhline(glob_mean, color="k", ls="--", lw=1, label=f"global {glob_mean:.1f}")
ax[0, 0].set_title(f"(a) per-group mean rmse_fin (54 groups)\n"
                   f"between-group eta^2={anova_eta2(y, grp)[0]:.2f} "
                   f"ICC={anova_eta2(y, grp)[1]:.2f}")
ax[0, 0].set_xlabel("group rank"); ax[0, 0].set_ylabel("mean rmse_fin")
ax[0, 0].legend()

# (b) violin-ish: rmse_fin distribution within best vs worst groups
best5 = gs.head(5).index; worst5 = gs.tail(5).index
data_b = [w.loc[w.tw_group == g, "rmse_fin"].values for g in list(best5) + list(worst5)]
parts = ax[0, 1].boxplot(data_b, showfliers=True)
ax[0, 1].axvline(5.5, color="r", ls=":")
ax[0, 1].set_title("(b) within-group spread: 5 best | 5 worst groups\n"
                   "(bad wells are clustered AND there is within spread)")
ax[0, 1].set_xlabel("group (best<-- | -->worst)")
ax[0, 1].set_ylabel("rmse_fin")

# (c) group_size vs rmse_fin
ax[0, 2].scatter(w["group_size"], w["rmse_fin"], s=8, alpha=0.4)
ax[0, 2].scatter(w.loc[sing, "group_size"], w.loc[sing, "rmse_fin"],
                 s=30, color="red", label=f"singletons n={sing.sum()}")
ax[0, 2].set_title(f"(c) group_size vs rmse_fin\n"
                   f"Spearman={rho_gs:.2f}; partial|knerr,extrap={rho_part:.2f}")
ax[0, 2].set_xlabel("group_size"); ax[0, 2].set_ylabel("rmse_fin")
ax[0, 2].legend()

# (d) group-LOO-prior vs actual rmse_fin
ax[1, 0].scatter(prior, y, s=8, alpha=0.4)
ax[1, 0].plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=1)
ax[1, 0].set_title(f"(d) group LOO-prior vs actual rmse_fin\n"
                   f"OOS R^2={r2_prior:.2f} Spearman={rho_prior:.2f} "
                   f"(groups KNOWN at predict)")
ax[1, 0].set_xlabel("group LOO-mean prior"); ax[1, 0].set_ylabel("actual rmse_fin")

# (e) OOS R^2 bar comparison
labels = ["knerr\nonly", "all\nleak-free", "all+grp\nprior(GKF)",
          "group LOO\nprior", "knerr+LOO\nprior"]
vals = [oos_r2(y, res["knerr_only"]), oos_r2(y, res["all_leakfree"]),
        oos_r2(y, res["all+groupprior(GKF)"]), r2_prior, oos_r2(y, pred_combo)]
colors = ["C0", "C0", "C1", "C2", "C3"]
ax[1, 1].bar(labels, vals, color=colors)
for i, v in enumerate(vals):
    ax[1, 1].text(i, v + 0.005, f"{v:.2f}", ha="center", fontsize=9)
ax[1, 1].axhline(0, color="k", lw=0.8)
ax[1, 1].set_title("(e) OOS R^2 predicting rmse_fin\n"
                   "GroupKFold (blue/orange) vs groups-known (green/red)")
ax[1, 1].set_ylabel("OOS R^2")

# (f) spatial map: centroids colored by rmse_fin
sc = ax[1, 2].scatter(w["cx"], w["cy"], c=np.clip(w["rmse_fin"], 0, 25),
                      s=14, cmap="viridis")
plt.colorbar(sc, ax=ax[1, 2], label="rmse_fin (clip25)")
ax[1, 2].set_title(f"(f) spatial: well centroids by rmse_fin\n"
                   f"Spearman(dist_center,rmse)="
                   f"{stats.spearmanr(w['dist_center'], y)[0]:.2f}")
ax[1, 2].set_xlabel("cx"); ax[1, 2].set_ylabel("cy")

plt.tight_layout()
plt.savefig("EXP/exp105/d_regional.png", dpi=110)
print("\nsaved EXP/exp105/d_regional.png")
print("=" * 70)
print("DONE")
