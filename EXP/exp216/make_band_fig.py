"""exp216: MSE化がなぜ NO-GO か = 難易度帯別の再重み付けの図。"""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
res = json.load(open(HERE / "res_mse_lr3e-04.json"))
bands = res["bands"]
labels = [f"{b['band']}\n(n={b['n_wells']})" for b in bands]
base = [b["rmse_base"] for b in bands]
arm = [b["rmse_arm"] for b in bands]
delta = [b["delta"] for b in bands]
x = np.arange(len(bands))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
w = 0.38
ax[0].bar(x - w/2, base, w, label="RMSE損失 (exp207 baseline)", color="#455a64")
ax[0].bar(x + w/2, arm, w, label="MSE損失 (exp216)", color="#e64a19")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=9)
ax[0].set_ylabel("pooled RMSE (ft)")
ax[0].set_xlabel("難易度帯(baseline well RMSE で層別)")
ax[0].set_title("帯別 standalone RMSE: MSE は中難度で改善・易/最難で悪化")
ax[0].legend(fontsize=9); ax[0].grid(axis="y", alpha=.3)

colors = ["#c62828" if d > 0 else "#2e7d32" for d in delta]
ax[1].bar(x, delta, color=colors)
ax[1].axhline(0, c="k", lw=.8)
for xi, d, b in zip(x, delta, bands):
    ax[1].text(xi, d + (0.06 if d > 0 else -0.06), f"{d:+.2f}", ha="center",
               va="bottom" if d > 0 else "top", fontsize=9.5, weight="bold")
ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylabel("Δ RMSE (MSE − RMSE, ft)  ↓良/↑悪")
ax[1].set_xlabel("難易度帯")
ax[1].set_title(f"Δ帯別: 易[0,8) +1.55(407井)が中難度の利得を相殺\n"
                f"→ pooled standalone +0.23 悪化・blend −1.38<RMSE −1.60")
ax[1].grid(axis="y", alpha=.3)
fig.tight_layout()
fig.savefig(HERE / "fig_exp216_bands.png", dpi=130)
print("saved", HERE / "fig_exp216_bands.png")
