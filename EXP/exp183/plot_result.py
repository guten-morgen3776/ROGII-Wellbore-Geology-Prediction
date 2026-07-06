"""exp183 Kaggle T4x2 実測(粒子数 sweep, 773井)の結果図。
  ../exp008/.venv/bin/python plot_result.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

P = np.array([256, 512, 1024])
CV = np.array([10.9277, 10.8123, 11.0335])
T = np.array([118.1, 234.5, 500.6])

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("exp183 — 粒子数(=TPB)sweep(773井, seed=128 固定, Kaggle T4x2)",
             fontsize=13, fontweight="bold")

# (1) CV vs particles
ax[0].plot(P, CV, "o-", color="#F58518", lw=2, ms=10, zorder=3)
for p, v in zip(P, CV):
    ax[0].annotate(f"{v:.4f}", (p, v), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=11)
c0 = float(np.median(CV))
ax[0].axhspan(c0 - 0.35, c0 + 0.35, color="#4C78A8", alpha=0.10, label="seed 実現帯 ±0.35ft")
ax[0].axhspan(c0 - 0.20, c0 + 0.20, color="#4C78A8", alpha=0.10, label="±0.20ft")
ax[0].set_xscale("log", base=2); ax[0].set_xticks(P); ax[0].set_xticklabels(P)
ax[0].set_xlabel("粒子数 = TPB(seed=128 固定)")
ax[0].set_ylabel("773井 honest CV [ft]")
ax[0].set_title("CV vs 粒子数: 非単調(512最良/1024最悪)=改善なし")
ax[0].legend(fontsize=9, loc="upper center"); ax[0].grid(alpha=0.3)
ax[0].text(0.03, 0.05, "512最良・両隣悪い=draw ノイズ支配\n1024(最多)が最悪=系統効果でない\nΔCV(256+0.12/1024+0.22)≒実現帯\n→ 粒子増で改善せず(512 で分解能十分)",
           transform=ax[0].transAxes, fontsize=9, color="#333", va="bottom",
           bbox=dict(boxstyle="round", fc="#fff4e6", ec="#F58518"))

# (2) time vs particles (linear)
ax[1].plot(P, T, "s-", color="#54A24B", lw=2, ms=10)
for p, v in zip(P, T):
    ax[1].annotate(f"{v:.0f}s\n({v/60:.1f}min)", (p, v), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=10)
ax[1].plot(P, T[1] * P / P[1], "k--", alpha=0.4, label="線形(∝ 粒子数)")
ax[1].set_xscale("log", base=2); ax[1].set_xticks(P); ax[1].set_xticklabels(P)
ax[1].set_xlabel("粒子数 = TPB"); ax[1].set_ylabel("773井 総推論時間 [s]")
ax[1].set_title("時間 ∝ 粒子数(1024 は 512 の 2倍で悪化)")
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("exp183_particle_sweep_result.png", dpi=115)
print("saved exp183_particle_sweep_result.png")
