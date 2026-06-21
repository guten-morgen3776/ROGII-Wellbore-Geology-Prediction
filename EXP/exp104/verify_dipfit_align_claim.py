import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)

print("=== n wells total ===", len(W))

# ---- Step 1: replicate analyst exactly (precomputed cols, Pearson, frac_extrap>0.3) ----
EW = W[W.frac_extrap > 0.3].copy()
print("n (frac_extrap>0.3) =", len(EW))
for col in ["dip_pred", "knerr_min", "align"]:
    if col == "dip_pred":
        x = EW["dip_pred"].abs().values
        lab = "|dip_pred|"
    else:
        x = EW[col].values
        lab = col
    r = np.corrcoef(x, EW["rmse_fin"].values)[0, 1]
    print(f"[replicate Pearson] corr(rmse_fin, {lab}) = {r:+.3f}")

# ---- Step 2: DIFFERENT METHOD A: Spearman (rank, robust to outliers/heavy tails) ----
print("\n--- Spearman (robust) same slice ---")
for col, lab in [("dip_pred", "|dip_pred|"), ("knerr_min", "knerr_min"), ("align", "align")]:
    x = EW["dip_pred"].abs().values if col == "dip_pred" else EW[col].values
    rho, p = spearmanr(x, EW["rmse_fin"].values)
    print(f"corr_s(rmse_fin, {lab}) = {rho:+.3f}  (p={p:.2e})")

# ---- Step 3: DIFFERENT METHOD B: recompute rmse_fin & dip_pred from RAW POINTS (don't trust cols) ----
wid = P["wid"]
err_fin = P["err_fin"]
drift_raw = P["drift_raw"]
md = P["md_from_ps"]
df = pd.DataFrame({"wid": wid, "err_fin": err_fin, "drift_raw": drift_raw, "md": md})

def per_well(g):
    rmse = np.sqrt(np.mean(g["err_fin"].values ** 2))
    # dip_pred = slope of drift_raw vs md (least squares)
    x = g["md"].values
    y = g["drift_raw"].values
    if len(x) > 1 and np.ptp(x) > 0:
        slope = np.polyfit(x, y, 1)[0]
    else:
        slope = 0.0
    return pd.Series({"rmse_fin_re": rmse, "dip_pred_re": slope})

agg = df.groupby("wid").apply(per_well)
M = EW.join(agg, how="left")
print("\n--- recomputed-from-points sanity (corr of recomputed vs stored col) ---")
print("rmse_fin stored vs recomputed corr =", np.corrcoef(M["rmse_fin"], M["rmse_fin_re"])[0, 1])
print("dip_pred stored vs recomputed corr =", np.corrcoef(M["dip_pred"], M["dip_pred_re"])[0, 1])

r_re = np.corrcoef(M["dip_pred_re"].abs().values, M["rmse_fin_re"].values)[0, 1]
print(f"[from-points Pearson] corr(rmse_fin_re, |dip_pred_re|) = {r_re:+.3f}")

# ---- Step 4: DIFFERENT SLICE: drop the frac_extrap>0.3 gate, use ALL 773 + use median split ----
print("\n--- robustness to slice choice (Pearson, |dip_pred|, knerr_min, align) ---")
for thr in [0.0, 0.1, 0.3, 0.5]:
    S = W[W.frac_extrap > thr]
    rd = np.corrcoef(S["dip_pred"].abs(), S["rmse_fin"])[0, 1]
    rk = np.corrcoef(S["knerr_min"], S["rmse_fin"])[0, 1]
    ra = np.corrcoef(S["align"], S["rmse_fin"])[0, 1]
    print(f"frac_extrap>{thr}: n={len(S):3d}  |dip|={rd:+.3f}  knerr={rk:+.3f}  align={ra:+.3f}")

# ---- Step 5: confound check: partial-ish via multiple regression standardized betas ----
print("\n--- standardized multiple regression on EW (frac_extrap>0.3) ---")
Xcols = {"|dip_pred|": EW["dip_pred"].abs().values, "knerr_min": EW["knerr_min"].values,
         "align": EW["align"].values, "frac_extrap": EW["frac_extrap"].values,
         "mean_h": EW["mean_h"].values}
Xmat = np.column_stack([(v - v.mean()) / v.std() for v in Xcols.values()])
yv = EW["rmse_fin"].values
yz = (yv - yv.mean()) / yv.std()
Xd = np.column_stack([np.ones(len(yz)), Xmat])
beta, *_ = np.linalg.lstsq(Xd, yz, rcond=None)
for name, b in zip(Xcols.keys(), beta[1:]):
    print(f"std beta {name:12s} = {b:+.3f}")

# ---- figure ----
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (col, lab) in zip(axes, [("dip_pred", "|dip_pred|"), ("knerr_min", "knerr_min"), ("align", "align")]):
    x = EW["dip_pred"].abs().values if col == "dip_pred" else EW[col].values
    ax.scatter(x, EW["rmse_fin"].values, s=12, alpha=0.5)
    r = np.corrcoef(x, EW["rmse_fin"].values)[0, 1]
    rho, _ = spearmanr(x, EW["rmse_fin"].values)
    ax.set_xlabel(lab); ax.set_ylabel("rmse_fin")
    ax.set_title(f"r={r:+.3f} ρ={rho:+.3f}  (n={len(EW)})")
plt.suptitle("井単位 rmse_fin の要因 検証 (frac_extrap>0.3)")
plt.tight_layout()
plt.savefig("EXP/exp104/verify_dipfit_align_claim.png", dpi=110)
print("\nsaved fig")
