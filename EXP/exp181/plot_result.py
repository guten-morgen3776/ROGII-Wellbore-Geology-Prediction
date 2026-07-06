"""exp181 Kaggle T4x2 実測(seed sweep, 773井)の結果図。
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

K = np.array([128, 256, 512])
CV = np.array([10.8123, 11.0505, 10.8388])
T = np.array([233.5, 465.7, 931.2])

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("exp181 — cuda_f32 batched seed sweep(773井, 粒子=512 固定, Kaggle T4x2)",
             fontsize=13, fontweight="bold")

# (1) CV vs seeds
ax[0].plot(K, CV, "o-", color="#F58518", lw=2, ms=10, zorder=3)
for k, v in zip(K, CV):
    ax[0].annotate(f"{v:.4f}", (k, v), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=11)
c0 = float(np.median(CV))
ax[0].axhspan(c0 - 0.35, c0 + 0.35, color="#4C78A8", alpha=0.10, label="seed 実現帯 ±0.35ft(exp160実測)")
ax[0].axhspan(c0 - 0.20, c0 + 0.20, color="#4C78A8", alpha=0.10, label="±0.20ft")
ax[0].set_xscale("log", base=2); ax[0].set_xticks(K); ax[0].set_xticklabels(K)
ax[0].set_xlabel("N_SEEDS(粒子=512 固定)")
ax[0].set_ylabel("773井 honest CV [ft]")
ax[0].set_title("CV vs seed 数: 非単調=draw ノイズ支配(改善なし)")
ax[0].legend(fontsize=9, loc="upper right"); ax[0].grid(alpha=0.3)
ax[0].text(0.03, 0.05, "ΔCV(512-128)=+0.027ft ≪ 実現帯\n256 が最悪=独立 draw ノイズ\n→ seed 増で改善せず(128 で収束)",
           transform=ax[0].transAxes, fontsize=9.5, color="#333", va="bottom",
           bbox=dict(boxstyle="round", fc="#fff4e6", ec="#F58518"))

# (2) time vs seeds (linear scaling, 4x cost for no gain)
ax[1].plot(K, T, "s-", color="#54A24B", lw=2, ms=10)
for k, v in zip(K, T):
    ax[1].annotate(f"{v:.0f}s\n({v/60:.1f}min)", (k, v), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=10)
ax[1].plot(K, T[0] * K / K[0], "k--", alpha=0.4, label="線形(∝ seed 数)")
ax[1].set_xscale("log", base=2); ax[1].set_xticks(K); ax[1].set_xticklabels(K)
ax[1].set_xlabel("N_SEEDS"); ax[1].set_ylabel("773井 総推論時間 [s]")
ax[1].set_title("時間 ∝ seed 数(512 は 128 の 4倍=4分→16分)")
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("exp181_seed_sweep_result.png", dpi=115)
print("saved exp181_seed_sweep_result.png")
