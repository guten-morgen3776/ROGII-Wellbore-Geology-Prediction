"""exp117 / plot_matrix.py — group-aware 近傍選択の honest 773 結果を可視化。"""
import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "matrix_results.csv"))
base = df[df.name == "dist_k4"].pooled.iloc[0]

# Fig1: 全config を pooled 昇順で bar(baseline 線)
fig, ax = plt.subplots(figsize=(12, 9))
d = df.sort_values("pooled", ascending=True)
colors = {"distance": "gray", "penalty": "C0", "same_first": "C1",
          "augment": "C2", "same_only": "C3"}
cols = [colors.get(m, "k") for m in d["mode"]]
y = np.arange(len(d))
ax.barh(y, d.pooled, color=cols)
ax.set_yticks(y); ax.set_yticklabels(d.name, fontsize=8)
ax.invert_yaxis()
ax.axvline(base, color="red", ls="--", lw=1.5, label=f"baseline dist_k4={base:.4f}")
ax.axvline(15.9099, color="black", ls=":", lw=1, label="flat persistence=15.9099")
ax.set_xlabel("honest 773 pooled RMSE (低いほど良い)")
ax.set_xlim(min(d.pooled.min() - 0.05, base - 0.1), d.pooled.max() + 0.05)
best = d.iloc[0]
ax.set_title(f"exp117 group-aware 近傍選択(全773 honest CV)\n"
             f"baseline 距離のみK4={base:.4f} / 最良={best['name']} {best.pooled:.4f} "
             f"({best.pooled-base:+.4f})")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
ax.legend(handles + [plt.Line2D([0], [0], color="red", ls="--")],
          list(colors.keys()) + [f"baseline {base:.3f}"], loc="lower right", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_matrix.png"), dpi=130)
plt.close(fig)

# Fig2: penalty gamma sweep @ k4 と same_first/dist K sweep
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axes[0]
pen = df[df.name.str.startswith("penalty_") & df.name.str.endswith("_k4")].copy()
pen["gamma"] = pen.gamma.astype(float)
pen = pen.sort_values("gamma")
ax.plot(pen.gamma, pen.pooled, "o-", color="C0", label="penalty(soft同group優先) k4")
ax.axhline(base, color="red", ls="--", label=f"距離のみ k4={base:.4f}")
ax.set_xscale("log"); ax.set_xlabel("group penalty γ(別group距離×γ, →∞=同group優先)")
ax.set_ylabel("pooled RMSE"); ax.set_title("同group優先の強さ(γ)スイープ @ K=4")
ax.legend(fontsize=9)

ax = axes[1]
for mode, col in [("distance", "gray"), ("same_first", "C1")]:
    s = df[df["mode"] == mode].copy().sort_values("k")
    ax.plot(s.k, s.pooled, "o-", color=col, label=mode)
ax.axhline(base, color="red", ls="--", lw=1, alpha=0.6)
ax.set_xlabel("近傍選択数 K"); ax.set_ylabel("pooled RMSE")
ax.set_title("K スイープ: 距離のみ vs 同group優先(same_first)")
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_sweeps.png"), dpi=130)
plt.close(fig)

print(f"baseline dist_k4 = {base:.4f}")
print(d[["name", "mode", "k", "pooled", "delta_vs_distK4", "wins"]].to_string(index=False))
print("\nsaved fig_matrix.png, fig_sweeps.png")
