import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

df = pd.read_pickle("EXP/exp105/exp105_well.pkl")

LEAKFREE = [
    "knerr_min","knerr_wmean","knerr_spread","knerr_nforms",
    "frac_extrap","mean_h","max_h","p90_h","h_start","h_end","md_cross0",
    "dip_pred","max_absdrift_pred","mean_drift_pred",
    "nbR","align","nbdist_mean","nb_maxgap_deg","nb_area_log","nb_spread","reach_ratio",
    "n_eval","md_len","well_len","n_known","md_known_len","anchor_tvt","z_range_eval",
    "gr_tw_rmse_known","gr_tw_corr_known","gr_tw_cov","group_size",
]
TARGET = "rmse_fin"
groups = df["tw_group"].values
y = df[TARGET].values
n = len(df)


def oos_run(use_group_prior, seed, splitter="gkf"):
    """Return (oof_pred). Group prior computed only from train fold."""
    oof = np.full(n, np.nan)
    # shuffle group->fold assignment by seed for stability check
    if splitter == "gkf":
        # GroupKFold is deterministic; emulate seed by permuting group ids
        rng = np.random.RandomState(seed)
        uniq = np.unique(groups)
        perm = rng.permutation(uniq)
        remap = {g: i for i, g in enumerate(perm)}
        g_shuf = np.array([remap[g] for g in groups])
        gkf = GroupKFold(n_splits=5)
        splits = gkf.split(df, y, g_shuf)
    else:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        ybin = pd.qcut(y, 5, labels=False, duplicates="drop")
        splits = sgkf.split(df, ybin, groups)

    for tr, te in splits:
        Xtr = df.iloc[tr][LEAKFREE].copy()
        Xte = df.iloc[te][LEAKFREE].copy()
        if use_group_prior:
            # group prior = mean target per group, ONLY from train wells
            gp = pd.Series(y[tr], index=groups[tr]).groupby(level=0).mean()
            gmean = y[tr].mean()
            Xtr["group_prior"] = [gp.get(g, gmean) for g in groups[tr]]
            Xte["group_prior"] = [gp.get(g, gmean) for g in groups[te]]
        m = HistGradientBoostingRegressor(random_state=0)
        m.fit(Xtr, y[tr])
        oof[te] = m.predict(Xte)
    return oof


def metrics(oof):
    ss_res = np.sum((y - oof) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    sp = spearmanr(oof, y).correlation
    return r2, sp


print("=== GroupKFold(5), HistGBR, multiple group->fold seeds ===")
print(f"{'seed':>5} | {'base R2':>8} {'base Sp':>8} | {'+gp R2':>8} {'+gp Sp':>8} | {'dR2':>7} {'dSp':>7}")
res = []
for seed in [0, 1, 7, 42, 123]:
    ob = oos_run(False, seed)
    og = oos_run(True, seed)
    rb, sb = metrics(ob)
    rg, sg = metrics(og)
    res.append((seed, rb, sb, rg, sg))
    print(f"{seed:>5} | {rb:8.4f} {sb:8.4f} | {rg:8.4f} {sg:8.4f} | {rg-rb:+7.4f} {sg-sb:+7.4f}")

res = np.array(res)
print("\n=== StratifiedGroupKFold (different splitter, shuffle) ===")
for seed in [0, 1, 42]:
    ob = oos_run(False, seed, "sgkf")
    og = oos_run(True, seed, "sgkf")
    rb, sb = metrics(ob)
    rg, sg = metrics(og)
    print(f"seed {seed} | base R2={rb:.4f} Sp={sb:.4f} | +gp R2={rg:.4f} Sp={sg:.4f} | dR2={rg-rb:+.4f}")

print("\n=== Summary across GKF seeds ===")
print(f"base   R2 mean={res[:,1].mean():.4f} std={res[:,1].std():.4f} | Sp mean={res[:,2].mean():.4f}")
print(f"+gp    R2 mean={res[:,3].mean():.4f} std={res[:,3].std():.4f} | Sp mean={res[:,4].mean():.4f}")
print(f"delta  R2 mean={(res[:,3]-res[:,1]).mean():+.4f} | Sp mean={(res[:,4]-res[:,2]).mean():+.4f}")

# Baseline: predict-the-mean R2 = 0 by construction. Also group-prior ALONE (no leak-free).
def oos_group_only(seed):
    oof = np.full(n, np.nan)
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups); perm = rng.permutation(uniq)
    remap = {g:i for i,g in enumerate(perm)}; g_shuf=np.array([remap[g] for g in groups])
    for tr,te in GroupKFold(5).split(df,y,g_shuf):
        # held-out groups not in train -> fall back to global mean
        gp = pd.Series(y[tr], index=groups[tr]).groupby(level=0).mean()
        gmean = y[tr].mean()
        oof[te] = [gp.get(g, gmean) for g in groups[te]]
    return oof

go = oos_group_only(0)
rgo, sgo = metrics(go)
print(f"\nGroup-prior ALONE under GKF (held-out groups->global mean): R2={rgo:.4f} Sp={sgo:.4f}")
print("(If ~0, the group prior carries no transferable info to unseen groups, by construction)")

# figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
x = res[:, 0]
ax[0].plot(x, res[:,1], "o-", label="leak-free のみ")
ax[0].plot(x, res[:,3], "s-", label="+ group prior")
ax[0].set_xlabel("fold seed"); ax[0].set_ylabel("OOS R2"); ax[0].set_title("OOS R2 (GroupKFold)")
ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(x, res[:,2], "o-", label="leak-free のみ")
ax[1].plot(x, res[:,4], "s-", label="+ group prior")
ax[1].set_xlabel("fold seed"); ax[1].set_ylabel("OOS Spearman"); ax[1].set_title("OOS Spearman (GroupKFold)")
ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig("EXP/exp105/verify_group_prior.png", dpi=110)
print("\nsaved EXP/exp105/verify_group_prior.png")
