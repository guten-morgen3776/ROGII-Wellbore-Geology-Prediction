import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
print("n wells:", len(W))
print("cols:", list(W.columns))

# --- helper: pooled (point-weighted) rmse over a subset of wells ---
def pooled_rmse(df):
    if len(df) == 0:
        return np.nan, 0
    num = np.sum(df["rmse_fin"].values**2 * df["n"].values)
    den = np.sum(df["n"].values)
    return np.sqrt(num/den), int(den)

med_kn = W["knerr_min"].median()
print("\nmedian(knerr_min) =", round(med_kn,4))

extrap = W["frac_extrap"] > 0.10
distrust = W["knerr_min"] > med_kn

print("\n=== CLAIM REPRODUCTION (2x2 pooled rmse_fin) ===")
cells = {
    "interior+trust":   (~extrap) & (~distrust),
    "interior+distrust":(~extrap) & ( distrust),
    "extrap+trust":     ( extrap) & (~distrust),
    "extrap+distrust":  ( extrap) & ( distrust),
}
res = {}
for k, m in cells.items():
    r, npts = pooled_rmse(W[m])
    res[k] = r
    print(f"  {k:18s}: rmse_fin={r:7.3f}  wells={int(m.sum()):4d}  pts={npts}")

# axis main effects (pooled)
print("\n=== Axis main effects ===")
for name, m in [("interior", ~extrap),("extrap", extrap),("trust", ~distrust),("distrust", distrust)]:
    r, npts = pooled_rmse(W[m]); print(f"  {name:10s}: {r:7.3f}  wells={int(m.sum())}")

# Effect sizes: does trust axis dominate extrap axis?
# Within interior: distrust - trust ; within extrap: distrust - trust  (trust axis effect)
# Within trust: extrap - interior ; within distrust: extrap - interior (extrap axis effect)
trust_axis_eff = np.mean([res["interior+distrust"]-res["interior+trust"],
                          res["extrap+distrust"]-res["extrap+trust"]])
extrap_axis_eff = np.mean([res["extrap+trust"]-res["interior+trust"],
                           res["extrap+distrust"]-res["interior+distrust"]])
print(f"\n  avg TRUST-axis effect (distrust-trust): {trust_axis_eff:.3f}")
print(f"  avg EXTRAP-axis effect (extrap-interior): {extrap_axis_eff:.3f}")
print(f"  => trust axis {'DOMINATES' if trust_axis_eff>extrap_axis_eff else 'does NOT dominate'} extrap axis")

# =========================================================
# CONFOUND HUNT: is knerr_min (distrust) just a proxy for extrapolation?
# =========================================================
print("\n=== CONFOUND: correlation between the two axes ===")
print("  corr(frac_extrap, knerr_min) Pearson:",
      round(np.corrcoef(W["frac_extrap"], W["knerr_min"])[0,1],4))
print("  Spearman:",
      round(pd.Series(W["frac_extrap"]).corr(pd.Series(W["knerr_min"]), method="spearman"),4))
# cross-tab of the binary axes
ct = pd.crosstab(extrap, distrust)
print("\n  crosstab rows=extrap cols=distrust (well counts):")
print(ct)
# Are distrust wells disproportionately extrapolation wells?
print("\n  P(distrust | interior) =", round((distrust & ~extrap).sum()/max((~extrap).sum(),1),3))
print("  P(distrust | extrap)   =", round((distrust &  extrap).sum()/max(( extrap).sum(),1),3))

# =========================================================
# CONTROL: stratify by extrapolation severity, test trust effect WITHIN strata
# Use frac_extrap continuous bins, then within each bin compare trust vs distrust
# =========================================================
print("\n=== CONTROL: trust effect WITHIN frac_extrap strata ===")
# bin frac_extrap into quartiles by wells
W["_fe_bin"] = pd.qcut(W["frac_extrap"], 4, labels=False, duplicates="drop")
for b in sorted(W["_fe_bin"].dropna().unique()):
    sub = W[W["_fe_bin"]==b]
    fe_lo, fe_hi = sub["frac_extrap"].min(), sub["frac_extrap"].max()
    d = sub["knerr_min"] > med_kn
    r_t,_ = pooled_rmse(sub[~d]); r_d,_ = pooled_rmse(sub[d])
    print(f"  fe_bin {int(b)} [{fe_lo:.3f},{fe_hi:.3f}] n={len(sub):3d}: trust={r_t:6.3f} distrust={r_d:6.3f} delta={r_d-r_t:+.3f}")

print("\n=== CONTROL: extrap effect WITHIN knerr_min strata ===")
W["_kn_bin"] = pd.qcut(W["knerr_min"], 4, labels=False, duplicates="drop")
for b in sorted(W["_kn_bin"].dropna().unique()):
    sub = W[W["_kn_bin"]==b]
    kn_lo, kn_hi = sub["knerr_min"].min(), sub["knerr_min"].max()
    e = sub["frac_extrap"] > 0.10
    r_i,_ = pooled_rmse(sub[~e]); r_x,_ = pooled_rmse(sub[e])
    print(f"  kn_bin {int(b)} [{kn_lo:.3f},{kn_hi:.3f}] n={len(sub):3d}: interior={r_i:6.3f} extrap={r_x:6.3f} delta={r_x-r_i:+.3f}")

# =========================================================
# Robust partial-effect via log(rmse_fin) weighted OLS with both axes (continuous)
# =========================================================
print("\n=== Weighted regression: log(rmse_fin) ~ frac_extrap + knerr_min ===")
import numpy.linalg as la
y = np.log(np.clip(W["rmse_fin"].values, 1e-6, None))
X = np.column_stack([np.ones(len(W)),
                     (W["frac_extrap"].values - W["frac_extrap"].mean())/W["frac_extrap"].std(),
                     (W["knerr_min"].values - W["knerr_min"].mean())/W["knerr_min"].std()])
wts = W["n"].values.astype(float)
Xw = X * np.sqrt(wts)[:,None]; yw = y*np.sqrt(wts)
beta, *_ = la.lstsq(Xw, yw, rcond=None)
print("  (standardized) intercept=%.4f  b_frac_extrap=%.4f  b_knerr_min=%.4f" % tuple(beta))
print("  => per-1SD effect on log-rmse: extrap=%.4f, distrust(knerr)=%.4f" % (beta[1], beta[2]))

# --- figure ---
fig, ax = plt.subplots(1,2, figsize=(13,5))
M = np.array([[res["interior+trust"], res["interior+distrust"]],
              [res["extrap+trust"],   res["extrap+distrust"]]])
im = ax[0].imshow(M, cmap="OrRd", aspect="auto")
ax[0].set_xticks([0,1]); ax[0].set_xticklabels(["trust","distrust"])
ax[0].set_yticks([0,1]); ax[0].set_yticklabels(["interior","extrap"])
for i in range(2):
    for j in range(2):
        ax[0].text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=14)
ax[0].set_title("2x2 pooled rmse_fin")
fig.colorbar(im, ax=ax[0])

# stratified trust effect within extrap bins
bins=[]; tr=[]; di=[]
for b in sorted(W["_fe_bin"].dropna().unique()):
    sub=W[W["_fe_bin"]==b]; d=sub["knerr_min"]>med_kn
    bins.append(f"fe q{int(b)}\n[{sub['frac_extrap'].min():.2f},{sub['frac_extrap'].max():.2f}]")
    tr.append(pooled_rmse(sub[~d])[0]); di.append(pooled_rmse(sub[d])[0])
x=np.arange(len(bins))
ax[1].bar(x-0.18, tr, 0.36, label="trust")
ax[1].bar(x+0.18, di, 0.36, label="distrust")
ax[1].set_xticks(x); ax[1].set_xticklabels(bins, fontsize=8)
ax[1].set_ylabel("pooled rmse_fin"); ax[1].legend()
ax[1].set_title("Trust effect WITHIN extrapolation strata\n(control for confound)")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_2x2_confound.png", dpi=110)
print("\nsaved fig EXP/exp104/verify_2x2_confound.png")
