"""exp182 — full-prefix vs horizontal-only Gold の honest CV Δ を可視化。"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "exp182_results.csv"))
base = float(df.loc[df.method == "baseline", "pooled"].iloc[0])

profiles = ["conservative", "balanced", "aggressive"]
full = [float(df[(df.method == "gold_full") & (df.params == p)]["pooled"].iloc[0]) for p in profiles]
hor = [float(df[(df.method == "gold_hor") & (df.params == p)]["pooled"].iloc[0]) for p in profiles]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

# --- (1) pooled RMSE 棒 ---
ax = axes[0]
x = np.arange(len(profiles)); w = 0.36
b1 = ax.bar(x - w/2, full, w, label="full-prefix (exp094)", color="#d1495b")
b2 = ax.bar(x + w/2, hor, w, label="horizontal-only (incl>=85°)", color="#2e86ab")
ax.axhline(base, color="k", ls="--", lw=1.4, label=f"exp075 blend baseline = {base:.3f}")
for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{r.get_height():.3f}", (r.get_x()+r.get_width()/2, r.get_height()),
                    ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(profiles)
ax.set_ylabel("honest 773井 pooled RMSE (ft)")
ax.set_title("Gold prefix-cal: full-prefix vs 水平ラテラルのみ")
ax.legend(fontsize=8, loc="upper left")
ax.set_ylim(8.0, max(full) * 1.05)

# --- (2) Δ vs blend(悪化幅、小さいほど良い / 0=中立)---
ax = axes[1]
dfull = [f - base for f in full]
dhor = [h - base for h in hor]
b1 = ax.bar(x - w/2, dfull, w, label="full-prefix", color="#d1495b")
b2 = ax.bar(x + w/2, dhor, w, label="horizontal-only", color="#2e86ab")
ax.axhline(0, color="k", lw=1.2)
for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{r.get_height():+.3f}", (r.get_x()+r.get_width()/2, r.get_height()),
                    ha="center", va="bottom", fontsize=8)
for xi, (df_, dh_) in enumerate(zip(dfull, dhor)):
    red = 100 * (df_ - dh_) / df_ if df_ != 0 else 0
    ax.annotate(f"−{red:.0f}%", (xi, max(df_, dh_) * 0.5), ha="center",
                fontsize=9, color="#1b6d1b", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(profiles)
ax.set_ylabel("Δ pooled vs blend (ft, 正=悪化)")
ax.set_title("水平限定でダメージ半減・但し依然 net 負(全て +Δ / P(gain)=0)")
ax.legend(fontsize=8, loc="upper left")

plt.suptitle("exp182 — Gold prefix-cal を水平ラテラルのみで較正 (honest 773 CV, baseline 8.2582)",
             fontsize=12, y=1.02)
plt.tight_layout()
out = os.path.join(HERE, "fig_exp182.png")
plt.savefig(out, dpi=130, bbox_inches="tight")
print("saved", out)
