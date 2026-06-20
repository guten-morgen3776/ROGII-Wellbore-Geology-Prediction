"""exp094 結果の可視化(後処理ごとの honest CV 改善 + projection スイープ)。"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import postproc as PP

BASE = 8.2582
df = pd.read_csv(os.path.join(HERE, "exp094_results.csv"))

# projection grid 再計算(ヒートマップ用)
ab = np.load(os.path.join(ROOT, "EXP", "exp093", "analysis_bundle.npz"), allow_pickle=True)
well = ab["well"].astype(str); tgt = ab["target"].astype(np.float64)
blend = 0.85 * ab["d41"] + 0.15 * ab["sub75"]
import pyarrow.parquet as pq
pdf = pq.read_table(os.path.join(ROOT, "EXP", "exp059", "sub1_features.parquet"),
                    columns=["md_since", "dz"]).to_pandas()
md_since = pdf["md_since"].to_numpy(np.float64); dz = pdf["dz"].to_numpy(np.float64)
def pooled(d): return float(np.sqrt(np.mean((d - tgt) ** 2)))

degs = [2, 3, 4, 5, 6]
raws = [0.0, 0.1, 0.25, 0.4, 0.5, 0.6]
grid = np.zeros((len(degs), len(raws)))
for i, deg in enumerate(degs):
    for j, rw in enumerate(raws):
        grid[i, j] = pooled(PP.projection(blend, well, md_since, dz, deg=deg, raw_w=rw))

fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))

# --- (1) 各後処理の best Δ ---
best = {
    "baseline\n(exp075 blend)": (BASE, "#888"),
    "SavGol\n(win101)": (df[df.method == "savgol"]["pooled"].min(), "#6aa"),
    "projection\n(deg4 raw0.45)": (8.1824, "crimson"),
    "apply_pp\n(α=1.05)": (df[df.method == "applypp_alpha"]["pooled"].min(), "#caa"),
    "Gold honest\n(conservative)": (df[(df.method == "gold_honest") & (df.params == "conservative")]["pooled"].iloc[0], "#a86"),
}
names = list(best.keys()); vals = [best[k][0] for k in names]; cols = [best[k][1] for k in names]
b = ax[0].bar(names, vals, color=cols)
ax[0].axhline(BASE, color="k", ls="--", lw=0.8, alpha=0.6)
for r, v in zip(b, vals):
    ax[0].text(r.get_x() + r.get_width() / 2, v + 0.005, f"{v:.4f}\n({v-BASE:+.4f})",
               ha="center", va="bottom", fontsize=9)
ax[0].set_ylim(8.10, 8.62)
ax[0].set_ylabel("honest CV pooled RMSE (ft, 773井)")
ax[0].set_title("後処理ごとの honest CV(低いほど良い)\nprojection deg-4 のみ明確改善")

# --- (2) projection ヒートマップ ---
im = ax[1].imshow(grid, aspect="auto", cmap="RdYlGn_r", vmin=8.18, vmax=8.40)
ax[1].set_xticks(range(len(raws))); ax[1].set_xticklabels([f"{r:.2f}" for r in raws])
ax[1].set_yticks(range(len(degs))); ax[1].set_yticklabels([f"deg{d}" for d in degs])
ax[1].set_xlabel("raw_w (生blendの割合; 0=純射影)"); ax[1].set_ylabel("多項式次数")
for i in range(len(degs)):
    for j in range(len(raws)):
        ax[1].text(j, i, f"{grid[i,j]:.3f}", ha="center", va="center", fontsize=8,
                   color="white" if grid[i, j] > 8.30 else "black")
ax[1].set_title("projection スイープ(dU空間 robust多項式)\ndeg4×raw0.4-0.5 が最良プラトー")
plt.colorbar(im, ax=ax[1], label="pooled RMSE")

# --- (3) apply_pp alpha 曲線 + Gold profile ---
aa = df[df.method == "applypp_alpha"].copy()
aa["alpha"] = aa["params"].str.extract(r"a([\d.]+)_").astype(float)
aa = aa.sort_values("alpha")
ax[2].plot(aa["alpha"], aa["pooled"], "o-", color="#caa", label="apply_pp 再scale (no τ)")
ax[2].axhline(BASE, color="k", ls="--", lw=0.8, alpha=0.6, label="baseline 8.2582")
ax[2].axhline(8.1824, color="crimson", ls=":", lw=1.2, label="projection deg4 best 8.1824")
ax[2].set_xlabel("alpha (blend Δ への global scale)"); ax[2].set_ylabel("pooled RMSE")
ax[2].set_title("apply_pp 再適用: α>1 で僅か改善だが CI が0跨ぎ\n(τ再ダンプ・α<1 は悪化)")
ax[2].legend(fontsize=8); ax[2].grid(alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(HERE, "fig_exp094.png"), dpi=120)
print("saved fig_exp094.png")
