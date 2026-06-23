#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "well_features.csv"))
a = pd.read_csv(os.path.join(HERE, "cluster_assignments.csv"))
m = pd.read_csv(os.path.join(HERE, "cluster_metrics.csv"))

x = df["x_mid"].to_numpy(); y = df["y_mid"].to_numpy(); b = df["b_full"].to_numpy()
grp = df["grp"].to_numpy()

fig, ax = plt.subplots(2, 3, figsize=(19, 11))

# 1. true grp in space
sc = ax[0, 0].scatter(x, y, c=grp, cmap="tab20", s=14)
ax[0, 0].set_title("真の typewell group (grp, 54個) の空間分布")
ax[0, 0].set_xlabel("x_mid"); ax[0, 0].set_ylabel("y_mid")

# 2. b_full in space
sc2 = ax[0, 1].scatter(x, y, c=b, cmap="coolwarm", s=14, vmin=-0.05, vmax=0.05)
ax[0, 1].set_title("b_full (updip/downdip) の空間分布")
ax[0, 1].set_xlabel("x_mid"); ax[0, 1].set_ylabel("y_mid")
plt.colorbar(sc2, ax=ax[0, 1], label="b_full")

# 3. b histogram (bimodal)
ax[0, 2].hist(b, bins=60, color="steelblue")
ax[0, 2].axvline(0, color="k", lw=0.8, ls="--")
ax[0, 2].set_title("b_full 分布 (二峰: 谷≈0)")
ax[0, 2].set_xlabel("b_full")

# 4. KMeans xyz best (recover grp well)
km_xyz_col = [c for c in a.columns if c.startswith("km_xyz_kBEST")][0]
ax[1, 0].scatter(x, y, c=a[km_xyz_col], cmap="tab20", s=14)
ax[1, 0].set_title(f"KMeans xyz ({km_xyz_col})")
ax[1, 0].set_xlabel("x_mid"); ax[1, 0].set_ylabel("y_mid")

# 5. KMeans xyzb best (b distorts)
km_xyzb_col = [c for c in a.columns if c.startswith("km_xyzb_kBEST")][0]
ax[1, 1].scatter(x, y, c=a[km_xyzb_col], cmap="tab20", s=14)
ax[1, 1].set_title(f"KMeans xyzb ({km_xyzb_col}) — bで歪む")
ax[1, 1].set_xlabel("x_mid"); ax[1, 1].set_ylabel("y_mid")

# 6. ARI vs grp by method/k and feature set
ax[1, 2].set_title("ARI vs grp: xyz は b追加で悪化")
for fs, mk in [("xyz", "o-"), ("xyzb_w0.5", "s--"),
               ("xyzb_w1", "^--"), ("xyzb_w2", "d:")]:
    sub = m[(m.feature_set == fs) & (m.method == "kmeans")].sort_values("k")
    ax[1, 2].plot(sub.k, sub.ari_vs_grp, mk, label=fs)
ax[1, 2].set_xlabel("k (KMeans)"); ax[1, 2].set_ylabel("ARI vs grp")
ax[1, 2].legend()

plt.tight_layout()
out = os.path.join(HERE, "cluster_overview.png")
plt.savefig(out, dpi=130)
print("saved", out)
