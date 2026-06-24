"""exp116: a,b の train 推定精度 図(fig13)。"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from scipy.spatial import cKDTree

OUT = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(OUT, "estimation_accuracy.csv"))
pos = D[["psx", "psy"]].values
a_free = D["a_free"].values; b_am1 = D["b_am1"].values; b_free = D["b_free"].values
b_pred = D["b_pred80"].values
tree = cKDTree(pos); N = len(D)

def loo_idw(vals, K=80):
    vp = np.empty(N)
    for i in range(N):
        _, idx = tree.query(pos[i], k=K + 1); idx = np.array([j for j in idx if j != i][:K])
        dd = np.hypot(*(pos[idx] - pos[i]).T); w = 1 / np.maximum(dd, 1.0) ** 2; w /= w.sum()
        vp[i] = np.sum(w * vals[idx])
    return vp

a_pred = loo_idw(a_free)
def r2(t, p): return 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
# (a) b
ax[0].scatter(b_am1, b_pred, s=10, alpha=.4, color="#2ca02c")
lim = [b_am1.min(), b_am1.max()]; ax[0].plot(lim, lim, "r--", label="1:1")
ax[0].set_xlabel("真の b (b_am1 = a=-1の最適b = 地層ディップ率)")
ax[0].set_ylabel("推定 b (近傍K=80 掘削方位 D·u, LOO)")
ax[0].set_title(f"(a) b は当たる: R²={r2(b_am1,b_pred):.3f} corr={np.corrcoef(b_am1,b_pred)[0,1]:.3f}\n"
                f"RMSE(b)={np.sqrt(np.mean((b_pred-b_am1)**2)):.4f} bias≈0")
ax[0].legend()
# (b) a
ax[1].scatter(a_free, a_pred, s=10, alpha=.4, color="#d62728")
lim = [a_free.min(), a_free.max()]; ax[1].plot(lim, lim, "r--", label="1:1")
ax[1].set_xlabel("真の a (a_free = 自由joint fit, 各井で精密に確定 SE 0.008)")
ax[1].set_ylabel("推定 a (近傍K=80 IDW, LOO)")
ax[1].set_title(f"(b) a は当たらない: R²={r2(a_free,a_pred):+.3f} corr={np.corrcoef(a_free,a_pred)[0,1]:.3f}\n"
                "井間変動は本物だが空間的にランダム=近傍で予測不能")
ax[1].legend()
# (c) 何が空間予測可能か(OOS R²バー)
names = ["a_free\n(井固有wander)", "b_free\n(joint fit)", "b_am1 plain IDW\n(方位なし)", "b_am1 D·u\n(掘削方位)"]
vals = [r2(a_free, a_pred), r2(b_free, loo_idw(b_free)), r2(b_am1, loo_idw(b_am1)), r2(b_am1, b_pred)]
cols = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
ax[2].bar(names, vals, color=cols)
for i, v in enumerate(vals):
    ax[2].text(i, v + (0.02 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", fontsize=11, weight="bold")
ax[2].axhline(0, color="k", lw=1)
ax[2].set_ylabel("近傍からの OOS R² (LOO, train)")
ax[2].set_ylim(-0.2, 1.05)
ax[2].set_title("(c) 空間予測可能性: ディップbのみ当たる\n掘削方位が plain IDW 0.75 → 0.98 へ押上げ(=bがやりやすい所以)")
fig.suptitle("exp116  a,b の train 推定精度: b は近傍+掘削方位で当たる(R²0.98) / a は当たらない(R²≈0)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig13_estimation_accuracy.png"), dpi=110)
plt.close(fig)
print(f"saved fig13  b R²={r2(b_am1,b_pred):.3f}  a R²={r2(a_free,a_pred):+.3f}")
