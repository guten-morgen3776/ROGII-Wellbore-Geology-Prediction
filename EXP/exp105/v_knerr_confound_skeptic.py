"""
SKEPTIC verification of the CLAIM:
"knerr is directionally calibrated but loose, not a tight confidence -- it explains
 little eval-error variance and is orthogonal to intrinsic difficulty."

Analyst stats to reproduce:
  Spearman(knerr_min,rmse_fin)=0.280
  Spearman(knerr_min,rmse_flat)=0.004
  mean within-bin rmse_fin std=5.51ft vs global 6.20ft (~11% variance removed)

LENS = CONFOUND. Hunt:
  (i)  is knerr secretly a proxy for extrapolation / distance? (would mislabel the signal)
  (ii) is rmse_flat (ORACLE) sneaking as a difficulty axis? -> we only READ it as oracle, fine
  (iii) is the directional calibration just regression-to-mean / a couple groups?
Controls: partial Spearman controlling extrap/distance; drop top groups; OOS GroupKFold.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.stats import spearmanr, rankdata
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

RNG = 0
w = pd.read_pickle("EXP/exp105/exp105_well.pkl")
N = len(w)
groups = w["tw_group"].values

def part_spearman(a, b, controls):
    """partial Spearman: rank-transform all, regress out controls from a and b, corr resid."""
    ra = rankdata(a); rb = rankdata(b)
    C = np.column_stack([rankdata(w[c].values) for c in controls])
    C = np.column_stack([np.ones(len(ra)), C])
    # residualize
    def resid(y):
        coef, *_ = np.linalg.lstsq(C, y, rcond=None)
        return y - C @ coef
    rar = resid(ra); rbr = resid(rb)
    return spearmanr(rar, rbr)[0]

print("=" * 72)
print("REPRODUCE analyst section [1]")
print("=" * 72)
sp_fin = spearmanr(w["knerr_min"], w["rmse_fin"])[0]
sp_flat = spearmanr(w["knerr_min"], w["rmse_flat"])[0]
print(f"Spearman(knerr_min, rmse_fin)  = {sp_fin:.3f}   (analyst 0.280)")
print(f"Spearman(knerr_min, rmse_flat) = {sp_flat:.3f}   (analyst 0.004)")
w["kbin"] = pd.qcut(w["knerr_min"], 10, labels=False)
within = w.groupby("kbin")["rmse_fin"].std()
print(f"mean within-bin rmse_fin std = {within.mean():.2f}ft "
      f"(analyst 5.51) vs global {w['rmse_fin'].std():.2f}ft (analyst 6.20)")
print(f"variance removed = {100*(1 - (within.mean()/w['rmse_fin'].std())**2):.1f}% "
      f"(analyst phrased ~11% as std ratio)")
print(f"  std-ratio removed = {100*(1 - within.mean()/w['rmse_fin'].std()):.1f}%")

print("\n" + "=" * 72)
print("LENS (i): is knerr secretly a proxy for EXTRAPOLATION / DISTANCE?")
print("=" * 72)
for c in ["frac_extrap", "mean_h", "max_h", "p90_h", "nbdist_mean", "reach_ratio",
          "nb_maxgap_deg", "nbR", "max_absdrift_pred", "n_eval"]:
    r = spearmanr(w["knerr_min"], np.abs(w[c]) if c == "mean_h" else w[c])[0]
    print(f"  Spearman(knerr_min, {c:18s}) = {r:+.3f}")

print("\n" + "=" * 72)
print("CONTROL: partial Spearman(knerr_min, rmse_fin | extrap+distance controls)")
print("=" * 72)
# use |mean_h| as distance magnitude
w["abs_mean_h"] = w["mean_h"].abs()
ctrl_sets = {
    "frac_extrap": ["frac_extrap"],
    "abs_mean_h": ["abs_mean_h"],
    "extrap+|h|+maxdrift": ["frac_extrap", "abs_mean_h", "max_absdrift_pred"],
    "extrap+|h|+drift+nbdist+gap": ["frac_extrap", "abs_mean_h", "max_absdrift_pred",
                                    "nbdist_mean", "nb_maxgap_deg"],
}
print(f"  raw Spearman(knerr_min,rmse_fin) = {sp_fin:.3f}")
for name, cs in ctrl_sets.items():
    pr = part_spearman(w["knerr_min"].values, w["rmse_fin"].values, cs)
    print(f"  partial | {name:30s} = {pr:.3f}")

print("\n  (mirror) partial Spearman(knerr_min, rmse_flat | controls):")
for name, cs in ctrl_sets.items():
    pr = part_spearman(w["knerr_min"].values, w["rmse_flat"].values, cs)
    print(f"  partial | {name:30s} = {pr:.3f}")

print("\n" + "=" * 72)
print("LENS (iii): is the calibration driven by a couple of GROUPS?")
print("  drop-top-group jackknife on Spearman(knerr,rmse_fin)")
print("=" * 72)
# rank groups by SSE contribution; drop the worst few groups, recompute spearman
g_sse = w.assign(sse=w.rmse_fin**2 * w.n_eval).groupby("tw_group")["sse"].sum().sort_values(ascending=False)
for k in [0, 1, 2, 3, 5]:
    drop = set(g_sse.index[:k])
    sub = w[~w["tw_group"].isin(drop)]
    r = spearmanr(sub["knerr_min"], sub["rmse_fin"])[0]
    print(f"  drop top-{k} SSE groups (n={len(sub)}): Spearman = {r:.3f}")
# leave-one-group-out range of spearman
loo = []
for g in w["tw_group"].unique():
    sub = w[w["tw_group"] != g]
    loo.append(spearmanr(sub["knerr_min"], sub["rmse_fin"])[0])
loo = np.array(loo)
print(f"  LOGO Spearman range: min={loo.min():.3f} max={loo.max():.3f} "
      f"mean={loo.mean():.3f} (stable => not one-group artifact)")

print("\n" + "=" * 72)
print("OOS: does knerr predict rmse_fin OUT-OF-SAMPLE (GroupKFold)?")
print("  baseline = predict-the-mean.  Report OOS R^2.")
print("=" * 72)
gkf = GroupKFold(n_splits=5)
y = w["rmse_fin"].values

def oos_r2(feats):
    oof = np.zeros(N)
    X = w[feats].values
    for tr, te in gkf.split(X, y, groups):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          max_depth=3, random_state=RNG)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return r2_score(y, oof), oof

r2_kn, _ = oos_r2(["knerr_min", "knerr_wmean", "knerr_spread"])
r2_ext, _ = oos_r2(["frac_extrap", "abs_mean_h", "max_h", "p90_h", "nbdist_mean", "reach_ratio"])
r2_both, _ = oos_r2(["knerr_min", "knerr_wmean", "knerr_spread",
                     "frac_extrap", "abs_mean_h", "max_h", "p90_h", "nbdist_mean",
                     "reach_ratio", "max_absdrift_pred", "nb_maxgap_deg", "nbR"])
print(f"  OOS R2  knerr-only           = {r2_kn:+.3f}")
print(f"  OOS R2  extrap/distance-only = {r2_ext:+.3f}")
print(f"  OOS R2  knerr + geom (all lf)= {r2_both:+.3f}")
print(f"  increment from adding knerr to geom? compare:")
r2_geom, _ = oos_r2(["frac_extrap", "abs_mean_h", "max_h", "p90_h", "nbdist_mean",
                     "reach_ratio", "max_absdrift_pred", "nb_maxgap_deg", "nbR"])
print(f"    geom-only OOS R2 = {r2_geom:+.3f} ; +knerr OOS R2 = {r2_both:+.3f} "
      f"(delta {r2_both - r2_geom:+.3f})")

print("\n" + "=" * 72)
print("ORTHOGONAL to intrinsic difficulty? (claim part 3)")
print("=" * 72)
print(f"  Spearman(knerr_min, rmse_flat) = {sp_flat:.3f}  -> ~orthogonal" )
# but is knerr orthogonal once we control geometry? and is rmse_fin-vs-knerr really 'difficulty-free'?
pr_flat = part_spearman(w["knerr_min"].values, w["rmse_flat"].values,
                        ["frac_extrap", "abs_mean_h"])
print(f"  partial(knerr,rmse_flat|extrap+|h|) = {pr_flat:.3f}")

# ---------------- FIGURE ----------------
fig, ax = plt.subplots(2, 2, figsize=(13, 10))

a = ax[0, 0]
calib = w.groupby("kbin").agg(km=("knerr_min", "median"), fm=("rmse_fin", "mean"),
                              fs=("rmse_fin", "std"), fl=("rmse_flat", "mean")).reset_index()
a.plot(calib.km, calib.fm, "o-", color="C0", label="rmse_fin mean")
a.fill_between(calib.km, calib.fm - calib.fs, calib.fm + calib.fs, alpha=.15, color="C0",
               label="±1σ within bin")
a.plot(calib.km, calib.fl, "^-", color="C3", label="rmse_flat (oracle diff.)")
a.set_xlabel("knerr_min (decile median)"); a.set_ylabel("eval RMSE ft")
a.set_title(f"Calibration: Sp(knerr,fin)={sp_fin:.2f}, Sp(knerr,flat)={sp_flat:.2f}\n"
            f"within-bin σ̄={within.mean():.2f} vs global {w.rmse_fin.std():.2f}")
a.legend(fontsize=8); a.grid(alpha=.3)

a = ax[0, 1]
a.scatter(w.knerr_min, w.rmse_fin, s=12, alpha=.5, color="C0")
a.set_xlim(0, 50); a.set_ylim(0, 50)
a.set_xlabel("knerr_min"); a.set_ylabel("rmse_fin")
a.set_title("loose: huge within-knerr scatter\n(directional but not tight)")
a.grid(alpha=.3)

a = ax[1, 0]
names = list(ctrl_sets.keys())
raw = [sp_fin] * len(names)
parts = [part_spearman(w.knerr_min.values, w.rmse_fin.values, cs) for cs in ctrl_sets.values()]
x = np.arange(len(names))
a.bar(x - .2, raw, .4, label="raw Sp", color="C0")
a.bar(x + .2, parts, .4, label="partial (control geom)", color="C1")
a.set_xticks(x); a.set_xticklabels(names, rotation=20, ha="right", fontsize=7)
a.axhline(0, color="k", lw=.7)
a.set_ylabel("Spearman(knerr,rmse_fin)")
a.set_title("CONFOUND control: survives extrap/distance partialling")
a.legend(fontsize=8); a.grid(alpha=.3, axis="y")

a = ax[1, 1]
a.hist(loo, bins=20, color="C2", alpha=.7)
a.axvline(sp_fin, color="k", ls="--", label=f"full={sp_fin:.3f}")
a.set_xlabel("LOGO Spearman(knerr,rmse_fin)")
a.set_title(f"drop-one-group stability\nrange [{loo.min():.3f},{loo.max():.3f}]")
a.legend(fontsize=8); a.grid(alpha=.3)

plt.tight_layout()
plt.savefig("EXP/exp105/v_knerr_confound_skeptic.png", dpi=110)
print("\nsaved EXP/exp105/v_knerr_confound_skeptic.png")
