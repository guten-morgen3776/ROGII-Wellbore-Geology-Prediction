"""exp109 図: 面推定法 比較(クリギング vs スプライン/最小曲率)。
  左 : 各手法の honest CV pooled final RMSE(棒)
  中 : 純面 rawuk RMSE(log)— 外挿の暴走を可視化
  右 : TPS 平滑化スイープ(最良スプラインでも UK に届かない)
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

HERE = Path(__file__).resolve().parent
FLAT = 15.9099
summ = pd.read_csv(HERE / "exp109_summary.csv")
swp = pd.read_csv(HERE / "exp109_tps_sweep.csv")
uk_final = float(summ.loc[summ.method == "uk", "pooled_final"].iloc[0])

LABEL = {"uk": "UK\n(クリギング)", "tps_nug": "TPS平滑\n(スプライン)", "tps": "TPS厳密\n(スプライン)",
         "multiquadric": "Multiquadric\nRBF", "cubic": "Cubic RBF",
         "biharmonic": "biharmonic\n(最小曲率)", "bih_nug": "最小曲率\n(平滑)"}
summ = summ.sort_values("pooled_final").reset_index(drop=True)

fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))

# --- 左: pooled final RMSE 棒 ---
labels = [LABEL.get(m, m) for m in summ.method]
colors = ["#2c7fb8" if m == "uk" else ("#41ab5d" if m == "tps_nug" else "#d95f0e")
          for m in summ.method]
b = ax[0].bar(range(len(summ)), summ.pooled_final, color=colors)
ax[0].axhline(FLAT, ls="--", c="gray", lw=1.3, label=f"flat persistence = {FLAT:.2f}")
ax[0].axhline(uk_final, ls=":", c="#2c7fb8", lw=1.3, label=f"UK = {uk_final:.2f}")
for i, v in enumerate(summ.pooled_final):
    ax[0].text(i, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
ax[0].set_xticks(range(len(summ))); ax[0].set_xticklabels(labels, fontsize=8.5)
ax[0].set_ylabel("honest CV  pooled final RMSE (ft)")
ax[0].set_title("① 面推定法 別 予測精度(全773井, K=4)\nクリギングが最良・スプライン/最小曲率は劣化")
ax[0].set_ylim(0, max(summ.pooled_final) * 1.12)
ax[0].legend(fontsize=8.5, loc="upper left")

# --- 中: 純面 rawuk RMSE(log)= 外挿の暴走 ---
b2 = ax[1].bar(range(len(summ)), summ.pooled_rawuk, color=colors)
ax[1].set_yscale("log")
ax[1].axhline(summ.loc[summ.method == "uk", "pooled_rawuk"].iloc[0], ls=":", c="#2c7fb8",
              lw=1.3, label=f"UK rawuk = {summ.loc[summ.method=='uk','pooled_rawuk'].iloc[0]:.1f}")
for i, v in enumerate(summ.pooled_rawuk):
    ax[1].text(i, v * 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
ax[1].set_xticks(range(len(summ))); ax[1].set_xticklabels(labels, fontsize=8.5)
ax[1].set_ylabel("純面 rawuk RMSE (ft, log)")
ax[1].set_title("② 後処理前の『純粋な面』の誤差(log軸)\nスプライン/最小曲率は外挿で発散\n(drift cap±100+dampが①へ救済)")
ax[1].legend(fontsize=8.5, loc="center left")

# --- 右: TPS 平滑化スイープ ---
ax[2].plot(swp["mult"].clip(lower=0.12), swp["pooled_final"], "o-", c="#41ab5d", label="TPS (スプライン)")
bi = swp["pooled_final"].idxmin()
ax[2].scatter([max(swp.loc[bi, "mult"], 0.12)], [swp.loc[bi, "pooled_final"]], s=120,
              facecolors="none", edgecolors="red", linewidths=2, zorder=5,
              label=f"最良TPS = {swp.loc[bi,'pooled_final']:.2f}")
ax[2].axhline(uk_final, ls=":", c="#2c7fb8", lw=1.4, label=f"UK = {uk_final:.2f}")
ax[2].axhline(FLAT, ls="--", c="gray", lw=1.2, label=f"flat = {FLAT:.2f}")
ax[2].set_xscale("log")
ax[2].set_xlabel("TPS 平滑化量  (× ナゲット c0)")
ax[2].set_ylabel("pooled final RMSE (ft)")
ax[2].set_title("③ スプラインを最適チューニングしても\nUK に届かない(最良でも +0.57ft)")
ax[2].legend(fontsize=8.5)
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = HERE / "fig1_interp_method_compare.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"[plot] wrote {out}")
