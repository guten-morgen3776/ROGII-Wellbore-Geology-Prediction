"""
exp103 — レプリカ交換MCMC-PF 適用可否の机上評価図。
新規runは行わず、既存実験(exp097/exp098/exp073/exp074)の実測値で
「mode探索(=MCMC-PFの価値)が本コンペで効くか」を可視化する。
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass

HERE = Path(__file__).resolve().parent

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ---- Panel A: exp098 — 良い事前にGR(=mode引込み)を強めるほど単調悪化 ----
ax = axes[0]
labels = ["flat\npersistence", "現行dip-PF\n(exp096)", "HGB単体\n=PF GRオフ",
          "PF GRオン\ntight", "PF GRオン\nmed", "PF GRオン\nloose"]
vals = [15.9099, 11.169, 10.420, 12.564, 14.850, 21.085]
colors = ["#999999", "#6699cc", "#2ca02c", "#ffb74d", "#ff7043", "#d32f2f"]
bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("honest pooled RMSE (ft, 773井)")
ax.set_title("A. exp098: 良い事前(HGB)にGR尤度=峰引込みを\n強めるほど単調悪化(mode探索は逆効果)", fontsize=11)
ax.axhline(10.420, color="#2ca02c", ls="--", lw=1, alpha=0.7)
ax.annotate("", xy=(5, 19.5), xytext=(3, 13.2),
            arrowprops=dict(arrowstyle="->", color="#d32f2f", lw=2))
ax.text(3.55, 16.8, "GR(=mode)へ\n引く自由度↑", color="#d32f2f", fontsize=10, fontweight="bold")
ax.set_ylim(0, 23)
ax.grid(axis="y", alpha=0.3)

# ---- Panel B: 峰そのものが真値から乖離(MCMC-PF論文Fig.6 = 本コンペの常態) ----
ax = axes[1]
x = np.linspace(-25, 25, 600)
# 事前(persistence中心の広い雲) と GR尤度(非一意・峰がズレている)を模式化
prior = np.exp(-0.5 * (x / 9.0) ** 2)
prior /= prior.max()
# GR尤度: dominance≈1.10 のほぼ等高な2峰(真値0からズレた位置に最良峰)
gr = (1.10 * np.exp(-0.5 * ((x - 7.5) / 3.0) ** 2)
      + 1.00 * np.exp(-0.5 * ((x + 6.0) / 3.0) ** 2)
      + 0.9 * np.exp(-0.5 * ((x - 0.5) / 4.0) ** 2))
gr /= gr.max()
ax.plot(x, prior, color="#6699cc", lw=2, label="事前(persistence, 真値≈0付近)")
ax.plot(x, gr, color="#d32f2f", lw=2, label="GR尤度(非一意 dominance≈1.10)")
ax.axvline(0, color="green", ls="--", lw=1.5, label="真のTVT")
# mode(GR最良峰) と mean(事前×尤度の重み付き平均)
mode_x = x[np.argmax(gr)]
post = prior * gr
mean_x = float((x * post).sum() / post.sum())
ax.scatter([mode_x], [1.02], color="#d32f2f", s=120, marker="v", zorder=5)
ax.text(mode_x, 1.06, "MCMC-PFが行くmode\n(GR最良峰=真値から乖離)",
        color="#d32f2f", ha="center", fontsize=9)
ax.scatter([mean_x], [0.5], color="#1a237e", s=120, marker="o", zorder=5)
ax.text(mean_x - 1, 0.42, "現行PFのmean\n(真値に近い)", color="#1a237e",
        ha="right", fontsize=9)
ax.set_xlabel("TVT 残差 (ft)")
ax.set_ylabel("(規格化)")
ax.set_title("B. 論文Fig.6の課題=本コンペの常態:\n峰が真値から乖離→mean>mode(exp073/074)", fontsize=11)
ax.legend(loc="upper left", fontsize=8)
ax.set_ylim(0, 1.18)

fig.suptitle("exp103: レプリカ交換MCMC-PF は本コンペの失敗機序(単峰ドリフト)に非対応 → 採用不可",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = HERE / "fig1_mcmc_pf_assessment.png"
fig.savefig(out, dpi=130)
print("saved", out)
