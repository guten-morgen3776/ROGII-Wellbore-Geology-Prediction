"""
exp104 Q4: per-well failure taxonomy for offset-UK (K=4).
Ties together: which wells fail, and is failure interior / extrapolation / onset?
Full 773 train wells, leak-free features. Pooled RMSE: flat=15.910, rawuk=10.511, final=10.641.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)

n = W["n"].values.astype(float)
N = n.sum()
print(f"=== exp104 Q4 taxonomy === wells={len(W)} eval_pts={int(N)}")

# sanity: pooled RMSE reconstruct from per-well rmse & n
def pooled(rmse_col):
    sse = (W[rmse_col].values**2 * n).sum()
    return np.sqrt(sse / N)
print(f"[sanity] pooled flat={pooled('rmse_flat'):.4f} rawuk={pooled('rmse_raw'):.4f} final={pooled('rmse_fin'):.4f}")

# ============================================================
# 1. TAIL CONCENTRATION
# ============================================================
print("\n--- 1. TAIL CONCENTRATION (worst wells by rmse_fin) ---")
sse_well = W["rmse_fin"].values**2 * n          # total squared error per well
total_sse = sse_well.sum()
order = np.argsort(-W["rmse_fin"].values)        # worst (highest rmse) first
sse_sorted = sse_well[order]
n_sorted = n[order]
cum_sse = np.cumsum(sse_sorted) / total_sse
cum_n = np.cumsum(n_sorted) / N
nw = len(W)
for frac in [0.05, 0.10, 0.25]:
    k = int(np.ceil(frac * nw))
    share_sse = cum_sse[k-1]
    share_pts = cum_n[k-1]
    print(f"  worst {frac*100:4.0f}% wells (n={k:3d}): {share_sse*100:5.1f}% of pooled SQUARED error, {share_pts*100:5.1f}% of points")
# point-weighted: worst wells holding X% of points
for ptfrac in [0.05, 0.10, 0.25]:
    k = np.searchsorted(cum_n, ptfrac) + 1
    print(f"  worst wells holding {ptfrac*100:4.0f}% of POINTS (n={k:3d} wells): {cum_sse[k-1]*100:5.1f}% of squared error")

# ============================================================
# 2. DECOMPOSE FAILURE: regress rmse_fin & gain on leak-free features
# ============================================================
print("\n--- 2. FAILURE DECOMPOSITION (regress on leak-free features) ---")
W["abs_dip_pred"] = W["dip_pred"].abs()
feats = ["frac_extrap", "max_h", "abs_dip_pred", "nbR", "align", "knerr_min", "nbdist_mean", "md_len"]
X = W[feats].values
W["gain"] = W["rmse_fin"] - W["rmse_flat"]   # negative = UK beats persistence
targets = {"rmse_fin": W["rmse_fin"].values, "gain": W["gain"].values}

# univariate spearman vs rmse_fin
from scipy.stats import spearmanr
print("  Univariate Spearman corr vs rmse_fin:")
uni = {}
for f in feats:
    rho, _ = spearmanr(W[f].values, W["rmse_fin"].values)
    uni[f] = rho
    print(f"    {f:14s} rho={rho:+.3f}")
best_uni = max(uni, key=lambda k: abs(uni[k]))
print(f"  -> single best univariate predictor of bad UK well: {best_uni} (|rho|={abs(uni[best_uni]):.3f})")

rf_imps = {}
for tname, y in targets.items():
    # standardized linear coeffs
    Xs = StandardScaler().fit_transform(X)
    lin = LinearRegression().fit(Xs, y)
    r2_lin = lin.score(Xs, y)
    # RF importance + R2 (in-sample, descriptive)
    rf = RandomForestRegressor(n_estimators=400, max_depth=6, min_samples_leaf=5,
                               random_state=0, n_jobs=-1).fit(X, y)
    r2_rf = rf.score(X, y)
    imps = rf.feature_importances_
    print(f"\n  Target={tname}:  linear R2={r2_lin:.3f}  RF R2(in-sample)={r2_rf:.3f}")
    print(f"    {'feature':14s} {'lin_coef(std)':>13s} {'RF_imp':>8s}")
    od = np.argsort(-imps)
    for i in od:
        print(f"    {feats[i]:14s} {lin.coef_[i]:+13.3f} {imps[i]:8.3f}")
    if tname == "rmse_fin":
        rf_imps = dict(zip(feats, imps))
        rf_imps_fin = imps[od], [feats[i] for i in od]

# ============================================================
# 3. WHEN UK HURTS vs persistence
# ============================================================
print("\n--- 3. UK HURTS vs persistence (rmse_fin > rmse_flat) ---")
hurt = W["rmse_fin"].values > W["rmse_flat"].values
print(f"  wells where UK HURTS: {hurt.sum()}/{nw} ({hurt.mean()*100:.1f}%), holding {n[hurt].sum()/N*100:.1f}% of points")
print(f"  wells where UK WINS:  {(~hurt).sum()}/{nw} ({(~hurt).mean()*100:.1f}%), holding {n[~hurt].sum()/N*100:.1f}% of points")
print("  Feature medians: HURT vs WIN")
for f in feats + ["rmse_fin","rmse_flat","gain"]:
    print(f"    {f:14s} hurt={np.median(W[f].values[hurt]):+9.3f}  win={np.median(W[f].values[~hurt]):+9.3f}")
# biggest win
W["gain_pct"] = W["gain"] / W["rmse_flat"]
win_order = np.argsort(W["gain"].values)   # most negative = biggest absolute win
print("  Biggest absolute WINS (gain=rmse_fin-rmse_flat, most negative):")
print(W.iloc[win_order[:5]][["rmse_fin","rmse_flat","gain","frac_extrap","knerr_min"]].round(3).to_string())
print("  Worst HURTS (gain most positive):")
print(W.iloc[win_order[-5:]][["rmse_fin","rmse_flat","gain","frac_extrap","knerr_min"]].round(3).to_string())

# ============================================================
# 4. 2x2 CROSS-TAB: interior/extrap x low/high knerr_min
# ============================================================
print("\n--- 4. 2x2 CROSS-TAB (interior vs extrap) x (low vs high knerr_min) ---")
# mostly-interior vs mostly-extrap by frac_extrap median split
fe_thr = 0.10   # mostly-extrap if frac_extrap > 0.10 (median ~0.013, but use interpretable thr)
kn_thr = W["knerr_min"].median()
print(f"  thresholds: frac_extrap>{fe_thr} = 'mostly-extrap';  knerr_min>{kn_thr:.2f} (median) = 'high knerr (low trust)'")
W["is_extrap"] = W["frac_extrap"].values > fe_thr
W["is_hiknerr"] = W["knerr_min"].values > kn_thr
grid_rmse = np.zeros((2,2)); grid_win = np.zeros((2,2)); grid_cnt = np.zeros((2,2)); grid_pts = np.zeros((2,2))
labels_r = ["interior(fe<=0.10)","extrap(fe>0.10)"]
labels_c = ["lo_knerr(trust)","hi_knerr(distrust)"]
for i,ex in enumerate([False,True]):
    for j,hk in enumerate([False,True]):
        m = (W["is_extrap"].values==ex) & (W["is_hiknerr"].values==hk)
        cnt = m.sum()
        grid_cnt[i,j] = cnt
        grid_pts[i,j] = n[m].sum()/N*100
        if cnt>0:
            grid_rmse[i,j] = np.sqrt((W["rmse_fin"].values[m]**2 * n[m]).sum()/n[m].sum())  # pooled rmse in cell
            grid_win[i,j] = ((W["rmse_fin"].values[m] < W["rmse_flat"].values[m]).mean())*100
        print(f"  [{labels_r[i]:18s} x {labels_c[j]:18s}] n={cnt:3d} pts={grid_pts[i,j]:4.1f}% pooled_rmse_fin={grid_rmse[i,j]:6.2f} win_rate={grid_win[i,j]:5.1f}%")

# ============================================================
# FIGURE
# ============================================================
fig, axs = plt.subplots(1, 3, figsize=(16.5, 5.2))

# (a) tail concentration: cum squared error vs cum wells
ax = axs[0]
xw = np.arange(1, nw+1)/nw*100
ax.plot(xw, cum_sse*100, lw=2, color="crimson", label="cum 二乗誤差 share")
ax.plot(xw, cum_n*100, lw=1.5, color="gray", ls="--", label="cum 点数 share")
for frac,c in zip([0.05,0.10,0.25],["#1b9e77","#d95f02","#7570b3"]):
    k=int(np.ceil(frac*nw)); ax.axvline(frac*100, color=c, ls=":", lw=1)
    ax.annotate(f"{frac*100:.0f}%井→{cum_sse[k-1]*100:.0f}%誤差", (frac*100, cum_sse[k-1]*100),
                fontsize=8, color=c)
ax.plot([0,100],[0,100], color="k", lw=0.6, alpha=0.4)
ax.set_xlabel("最悪井から累積した井の割合 (%)"); ax.set_ylabel("累積 share (%)")
ax.set_title("1. テール集中度 (rmse_fin降順)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (b) RF feature importance for rmse_fin
ax = axs[1]
imps_v, names_v = rf_imps_fin
ax.barh(range(len(names_v))[::-1], imps_v, color="steelblue")
ax.set_yticks(range(len(names_v))[::-1]); ax.set_yticklabels(names_v, fontsize=9)
ax.set_xlabel("RF importance"); ax.set_title("2. rmse_fin の特徴重要度")
for y,v in zip(range(len(names_v))[::-1], imps_v):
    ax.text(v+0.005, y, f"{v:.2f}", va="center", fontsize=8)
ax.grid(alpha=0.3, axis="x")

# (c) 2x2 heatmap pooled rmse_fin (annot win-rate)
ax = axs[2]
im = ax.imshow(grid_rmse, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks([0,1]); ax.set_xticklabels(labels_c, fontsize=8)
ax.set_yticks([0,1]); ax.set_yticklabels(labels_r, fontsize=8)
for i in range(2):
    for j in range(2):
        ax.text(j,i, f"rmse={grid_rmse[i,j]:.2f}\nwin={grid_win[i,j]:.0f}%\nn={int(grid_cnt[i,j])} ({grid_pts[i,j]:.0f}%pt)",
                ha="center", va="center", fontsize=9,
                color="white" if grid_rmse[i,j]>grid_rmse.mean() else "black")
ax.set_title("4. 2x2 内挿/外挿 × 信頼(knerr)")
fig.colorbar(im, ax=ax, fraction=0.046, label="pooled rmse_fin")

plt.tight_layout()
plt.savefig("EXP/exp104/q4_taxonomy.png", dpi=110)
print("\n[saved] EXP/exp104/q4_taxonomy.png")
