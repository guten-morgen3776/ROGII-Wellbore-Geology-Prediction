import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
print("total wells:", len(W))

# ---- reproduce analyst: interior wells = frac_extrap < 0.05 ----
WI = W[W.frac_extrap < 0.05].copy()
print("interior wells (frac_extrap<0.05):", len(WI))

# quartiles of knerr_min
WI["q"] = pd.qcut(WI.knerr_min, 4, labels=[1,2,3,4])
print("\n== rmse_fin by knerr_min quartile (analyst's recipe) ==")
g = WI.groupby("q", observed=True).rmse_fin.mean()
print(g.round(3).to_dict())

# spearman corr knerr_min vs rmse_fin
sp_kn = spearmanr(WI.knerr_min, WI.rmse_fin).correlation
sp_nbR = spearmanr(WI.nbR, WI.rmse_fin).correlation
sp_nbd = spearmanr(WI.nbdist_mean, WI.rmse_fin).correlation
print(f"\nSpearman knerr_min vs rmse_fin: {sp_kn:.3f}")
print(f"Spearman nbR vs rmse_fin: {sp_nbR:.3f}")
print(f"Spearman nbdist_mean vs rmse_fin: {sp_nbd:.3f}")

# ---- CONFOUND HUNT ----
# Candidate confounds: frac_extrap (even within <0.05), mean_h/max_h (interpolation depth),
# dip_true (true structural change magnitude), md_len, n
print("\n== confound: does knerr_min correlate with extrapolation/geometry? ==")
for c in ["frac_extrap","mean_h","max_h","p90_h","md_len","n","nbdist_mean","nbR",
          "dip_true","dip_pred"]:
    if c in WI.columns:
        r = spearmanr(WI.knerr_min, WI[c]).correlation
        print(f"  knerr_min vs {c}: {r:+.3f}")

# How does rmse_fin relate to those (the true drivers?)
print("\n== Spearman of rmse_fin vs candidate drivers (interior subset) ==")
drivers = ["knerr_min","frac_extrap","mean_h","max_h","p90_h","md_len","n",
           "nbdist_mean","nbR","abs_dip_true"]
WI["abs_dip_true"] = WI.dip_true.abs()
for c in drivers:
    if c in WI.columns:
        r = spearmanr(WI[c], WI.rmse_fin).correlation
        print(f"  rmse_fin vs {c}: {r:+.3f}")

# ---- Partial correlation: control knerr_min for the strongest geometric/extrap confounder ----
# Use rank-based partial correlation (spearman on residuals after rank-regressing out confounder)
def partial_spearman(x, y, z):
    # rank transform
    rx = pd.Series(x).rank()
    ry = pd.Series(y).rank()
    rz = pd.Series(z).rank()
    # residualize x and y on z (and intercept)
    Z = np.column_stack([np.ones(len(rz)), rz.values])
    def resid(v):
        b, *_ = np.linalg.lstsq(Z, v.values, rcond=None)
        return v.values - Z @ b
    ex = resid(rx); ey = resid(ry)
    return np.corrcoef(ex, ey)[0,1]

print("\n== partial Spearman: knerr_min vs rmse_fin, controlling for confounder ==")
for conf in ["frac_extrap","mean_h","max_h","p90_h","md_len","abs_dip_true","nbdist_mean"]:
    pc = partial_spearman(WI.knerr_min, WI.rmse_fin, WI[conf])
    print(f"  control {conf}: partial r = {pc:+.3f}  (raw {sp_kn:+.3f})")

# ---- Stratify: within mean_h tertiles, does knerr_min quartile gradient survive? ----
print("\n== stratify by mean_h tertile, rmse_fin across knerr_min quartile ==")
WI["mh_t"] = pd.qcut(WI.mean_h, 3, labels=["shallow","mid","deep"])
tab = WI.groupby(["mh_t","q"], observed=True).rmse_fin.mean().unstack()
print(tab.round(2))

# Also: is the top knerr quartile just the high-extrap-within-interior wells?
print("\n== mean confounders by knerr_min quartile ==")
print(WI.groupby("q", observed=True)[["frac_extrap","mean_h","max_h","abs_dip_true","md_len"]].mean().round(3))

# ---- compare: rmse_fin by mean_h quartile (alternative driver) ----
WI["qh"] = pd.qcut(WI.mean_h, 4, labels=[1,2,3,4])
print("\n== rmse_fin by mean_h quartile ==")
print(WI.groupby("qh", observed=True).rmse_fin.mean().round(3).to_dict())

# ---- FIGURE ----
fig, axes = plt.subplots(1,3, figsize=(15,4.5))
axes[0].bar([1,2,3,4], g.values, color="steelblue")
axes[0].set_title(f"rmse_fin by knerr_min quartile\nSpearman={sp_kn:+.3f}")
axes[0].set_xlabel("knerr_min quartile"); axes[0].set_ylabel("mean rmse_fin")

confs = ["frac_extrap","mean_h","max_h","p90_h","md_len","abs_dip_true","nbdist_mean"]
pcs = [partial_spearman(WI.knerr_min, WI.rmse_fin, WI[c]) for c in confs]
axes[1].barh(confs, pcs, color="darkorange")
axes[1].axvline(sp_kn, color="k", ls="--", label=f"raw {sp_kn:+.3f}")
axes[1].set_title("partial Spearman (knerr_min vs rmse_fin)\ncontrolling each confounder")
axes[1].set_xlabel("partial r"); axes[1].legend()

for t in ["shallow","mid","deep"]:
    sub = tab.loc[t]
    axes[2].plot([1,2,3,4], sub.values, marker="o", label=f"mean_h {t}")
axes[2].set_title("knerr quartile gradient\nwithin mean_h tertiles")
axes[2].set_xlabel("knerr_min quartile"); axes[2].set_ylabel("rmse_fin"); axes[2].legend()
plt.tight_layout()
plt.savefig("EXP/exp104/verify_knerr_claim.png", dpi=110)
print("\nsaved fig")
