import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy import stats

rng = np.random.default_rng(20260621)
df = pd.read_pickle("EXP/exp105/exp105_well.pkl")
y = df["rmse_fin"].values.astype(float)
g = df["gr_tw_rmse_known"].values if False else df["tw_group"].values
N = len(y)
print(f"N={N} wells, {df.tw_group.nunique()} groups")

# ---- Method A: variance-components ICC(1) via one-way random-effects (Searle/ANOVA estimator)
# different framing than analyst's eta2: gives between-var / total-var
def icc_anova(y, g):
    groups = pd.Series(y).groupby(g)
    ni = groups.size().values
    means = groups.mean().values
    grand = y.mean()
    k = len(ni)
    Ntot = ni.sum()
    SSB = np.sum(ni * (means - grand) ** 2)
    SSW = np.sum([np.sum((y[g == gi] - means[i]) ** 2) for i, gi in enumerate(groups.groups.keys())])
    MSB = SSB / (k - 1)
    MSW = SSW / (Ntot - k)
    # n0 for unequal sizes
    n0 = (Ntot - np.sum(ni ** 2) / Ntot) / (k - 1)
    var_between = (MSB - MSW) / n0
    var_within = MSW
    icc = var_between / (var_between + var_within)
    eta2 = SSB / (SSB + SSW)
    F = MSB / MSW
    p = stats.f.sf(F, k - 1, Ntot - k)
    return dict(icc=icc, eta2=eta2, F=F, p=p, MSB=MSB, MSW=MSW, n0=n0,
                var_between=var_between, var_within=var_within, SSB=SSB, SSW=SSW)

r = icc_anova(y, g)
print("\n=== Method A: random-effects ANOVA (full 773) ===")
print(f"eta^2={r['eta2']:.4f}  ICC(1)={r['icc']:.4f}  F={r['F']:.3f}  p={r['p']:.3e}")
print(f"within-var fraction = {1-r['eta2']:.4f}  (between={r['eta2']:.4f})")

# cross-check with scipy f_oneway (analyst's tool) to confirm same data
samples = [y[g == gi] for gi in np.unique(g)]
F2, p2 = stats.f_oneway(*samples)
print(f"scipy f_oneway: F={F2:.3f} p={p2:.3e}")

# ---- restrict to groups with >=5 wells
gs = df["group_size"].values
mask5 = gs >= 5
r5 = icc_anova(y[mask5], g[mask5])
print(f"\n=== groups>=5 (n={mask5.sum()}, {pd.Series(g[mask5]).nunique()} groups) ===")
print(f"eta^2={r5['eta2']:.4f}  ICC={r5['icc']:.4f}  F={r5['F']:.3f}  p={r5['p']:.3e}")

# ---- Method B: permutation test on eta^2 (is between-group structure real?)
obs = r["eta2"]
nperm = 5000
perm = np.empty(nperm)
for i in range(nperm):
    perm[i] = icc_anova(rng.permutation(y), g)["eta2"]
pval_perm = (np.sum(perm >= obs) + 1) / (nperm + 1)
print(f"\n=== Method B: permutation test eta^2 ===")
print(f"obs eta^2={obs:.4f}  perm mean={perm.mean():.4f} (95pct={np.percentile(perm,95):.4f})  p_perm={pval_perm:.4f}")

# ---- Method C: rank-based (Kruskal-Wallis) robustness to heavy tail
H, pH = stats.kruskal(*samples)
# epsilon^2 effect size for KW
eps2 = (H - len(samples) + 1) / (N - len(samples))
print(f"\n=== Method C: Kruskal-Wallis (robust to tail) ===")
print(f"H={H:.2f} p={pH:.3e}  epsilon^2={eps2:.4f}")

# ---- Method D: log(rmse_fin) to tame the heavy tail, re-do eta^2/ICC
ylog = np.log(y)
rl = icc_anova(ylog, g)
print(f"\n=== Method D: log(rmse_fin) ===")
print(f"eta^2={rl['eta2']:.4f}  ICC={rl['icc']:.4f}  F={rl['F']:.3f}  p={rl['p']:.3e}")

# ---- Method E: predictive view — does knowing group mean predict held-out well OOS? (LOGO-ish via simple group-mean predictor, leave-one-out)
# leave-one-out group mean prediction R^2 vs grand-mean baseline
gser = pd.Series(g)
yser = pd.Series(y, index=range(N))
pred = np.empty(N)
for i in range(N):
    gi = g[i]
    same = (g == gi)
    same[i] = False
    if same.sum() == 0:
        pred[i] = np.delete(y, i).mean()
    else:
        pred[i] = y[same].mean()
ss_res = np.sum((y - pred) ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2_loo = 1 - ss_res / ss_tot
print(f"\n=== Method E: leave-one-well-out group-mean predictor (OOS-ish) ===")
print(f"OOS R^2 of group-mean predictor = {r2_loo:.4f}")

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].hist(perm, bins=50, color="steelblue", alpha=0.7)
ax[0].axvline(obs, color="red", lw=2, label=f"obs eta^2={obs:.3f}")
ax[0].set_title("並べ替え分布 vs 観測 eta^2 (group=tw_group)")
ax[0].set_xlabel("eta^2"); ax[0].legend()

# group means with CI, sorted
gm = pd.Series(y).groupby(g)
order = gm.mean().sort_values().index
m = gm.mean()[order].values
se = (gm.std()[order] / np.sqrt(gm.size()[order])).values
ax[1].errorbar(range(len(order)), m, yerr=se, fmt="o", ms=3, capsize=2, color="darkorange")
ax[1].axhline(y.mean(), color="gray", ls="--", label="grand mean")
ax[1].set_title(f"群別 rmse_fin 平均±SE (eta^2={obs:.3f}, ICC={r['icc']:.3f})")
ax[1].set_xlabel("群 (平均順)"); ax[1].set_ylabel("rmse_fin"); ax[1].legend()
plt.tight_layout()
plt.savefig("EXP/exp105/verify_group_clustering.png", dpi=110)
print("\nsaved fig")
