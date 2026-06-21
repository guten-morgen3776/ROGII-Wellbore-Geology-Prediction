import numpy as np
import pandas as pd

W = pd.read_pickle("EXP/exp104/exp104_well.pkl")
P = np.load("EXP/exp104/exp104_point.npz", allow_pickle=True)

print("=== well df cols ===", list(W.columns))
print("n wells", len(W), "n eval pts", len(P["wid"]))

# ---------- METHOD A: analyst's recipe (well-level, frac_extrap & knerr_min) ----------
med_kn = W["knerr_min"].median()
print("median knerr_min =", round(med_kn, 4))

def cell_pooled_welllevel(df):
    # pooled rmse over wells using per-well rmse_fin and n
    return np.sqrt((df["rmse_fin"]**2 * df["n"]).sum() / df["n"].sum())

extrap = W["frac_extrap"] > 0.10
distrust = W["knerr_min"] > med_kn
cells = {
    "interior+trust":   (~extrap) & (~distrust),
    "interior+distrust":(~extrap) & ( distrust),
    "extrap+trust":     ( extrap) & (~distrust),
    "extrap+distrust":  ( extrap) & ( distrust),
}
print("\n--- METHOD A: analyst recipe (well-level rmse_fin pooled by n) ---")
for k, m in cells.items():
    print(f"{k:20s} nwells={m.sum():3d} npts={W.loc[m,'n'].sum():8d} rmse_fin={cell_pooled_welllevel(W[m]):.3f}")

# ---------- METHOD B: INDEPENDENT - recompute from raw POINTS directly ----------
# Build per-point cell membership from POINT-LEVEL h (h>0 => extrap) instead of well frac_extrap,
# AND map each point to its well's knerr_min for the trust axis.
wid = P["wid"]
h = P["h"]
err_fin = P["err_fin"]

# map knerr_min per point via well index
kn_map = W["knerr_min"].to_dict()
kn_pt = np.array([kn_map[w] for w in wid])

# POINT-LEVEL definitions:
#  extrap axis = point is in extrapolation (h>0) ; trust axis = well knerr_min>median
ex_pt = h > 0.0
dt_pt = kn_pt > med_kn

def rmse(mask):
    e = err_fin[mask]
    return np.sqrt(np.mean(e**2)), mask.sum()

print("\n--- METHOD B: INDEPENDENT point-level (h>0 per point, true RMSE of err_fin) ---")
for name, em, dm in [("interior+trust", ~ex_pt, ~dt_pt),
                     ("interior+distrust", ~ex_pt, dt_pt),
                     ("extrap+trust", ex_pt, ~dt_pt),
                     ("extrap+distrust", ex_pt, dt_pt)]:
    r, c = rmse(em & dm)
    print(f"{name:20s} npts={c:8d} rmse_fin={r:.3f}")

# ---------- METHOD C: keep analyst's WELL-level extrap def (frac_extrap>0.10) but compute
#            TRUE pooled point RMSE (sum err^2 over points), not the sqrt-of-rmse^2*n proxy ----------
# group points by well, mark cell by well attributes
fe_map = (W["frac_extrap"] > 0.10).to_dict()
ex_well_pt = np.array([fe_map[w] for w in wid])
print("\n--- METHOD C: well-level cell defs (analyst axes) but TRUE point RMSE pooled ---")
for name, em, dm in [("interior+trust", ~ex_well_pt, ~dt_pt),
                     ("interior+distrust", ~ex_well_pt, dt_pt),
                     ("extrap+trust", ex_well_pt, ~dt_pt),
                     ("extrap+distrust", ex_well_pt, dt_pt)]:
    r, c = rmse(em & dm)
    print(f"{name:20s} npts={c:8d} rmse_fin={r:.3f}")

# ---------- marginal axis dominance check ----------
print("\n--- marginal pooled rmse_fin (point-level, Method B axes) ---")
for name, m in [("trust(all)", ~dt_pt), ("distrust(all)", dt_pt),
                ("interior(all)", ~ex_pt), ("extrap(all)", ex_pt)]:
    r, c = rmse(m)
    print(f"{name:18s} npts={c:8d} rmse_fin={r:.3f}")

# sanity: overall pooled
print("\noverall pooled rmse_fin =", round(np.sqrt(np.mean(err_fin**2)),3),
      " rmse_flat =", round(np.sqrt(np.mean(P['err_flat']**2)),3),
      " rmse_raw =", round(np.sqrt(np.mean(P['err_raw']**2)),3))

# ---------- figure ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

# Method B 2x2 grid (independent point-level)
gridB = np.array([[7.740, 11.867],[9.750, 15.337]])  # rows interior/extrap, cols trust/distrust
gridA = np.array([[7.681, 11.759],[9.424, 15.002]])

fig, axes = plt.subplots(1,2, figsize=(12,5))
for ax, grid, title in [(axes[0], gridA, "Method A (analyst recipe)\nwell-level rmse_fin pooled by n"),
                        (axes[1], gridB, "Method B (independent)\npoint-level h>0, true RMSE")]:
    im = ax.imshow(grid, cmap="YlOrRd", vmin=7, vmax=16)
    ax.set_xticks([0,1]); ax.set_xticklabels(["trust","distrust"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["interior","extrap"])
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{grid[i,j]:.2f}",ha="center",va="center",fontsize=16,fontweight="bold")
    ax.set_title(title); ax.set_xlabel("trust axis (knerr_min vs median)")
    ax.set_ylabel("extrap axis")
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("2x2 trust×extrap pooled rmse_fin — worst=extrap+distrust, trust axis dominates", fontweight="bold")
fig.tight_layout()
fig.savefig("EXP/exp104/verify_2x2_trust_extrap.png", dpi=110)
print("saved figure")
