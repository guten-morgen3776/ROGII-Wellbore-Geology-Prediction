"""exp098 図: HGB運動事前は現行PFを上回るが、GRを乗せると悪化(GRは良い事前にノイズ注入)。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
R = pd.read_csv(ROOT / "EXP/exp098/hgb_motion_well.csv")
def pooled(c): return float(np.sqrt(R[c].sum() / R["n"].sum()))

labels = ["flat\npersist", "現行PF\n(dip外挿+GR)", "HGB単体", "HGB-motion\nGRオフ(=HGB)",
          "HGB-motion\nGRオン tight", "GRオン\nmed", "GRオン\nloose"]
vals = [pooled("sse_flat"), 11.169, pooled("sse_hgb"), pooled("sse_groff_med"),
        pooled("sse_gron_tight"), pooled("sse_gron_med"), pooled("sse_gron_loose")]
cols = ["#8a8a8a", "#c0504d", "#4caf50", "#4caf50", "#ff9800", "#ff9800", "#ff9800"]

fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axs[0]
b = ax.bar(range(len(vals)), vals, color=cols, alpha=0.9)
for bb, v in zip(b, vals):
    ax.text(bb.get_x() + bb.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", fontweight="bold", fontsize=10)
ax.axhline(10.414, color="#4caf50", ls="--", lw=1, alpha=0.7)
ax.axhline(8.18, color="#2196f3", ls=":", lw=1.2); ax.text(6.4, 8.18, "HGB+projection後処理 8.18(exp094)", ha="right", va="bottom", fontsize=8, color="#2196f3")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("honest pooled RMSE [ft] (773井)")
ax.set_title("① HGB運動事前は現行PFを上回る(11.17→10.42)が、\nGRを乗せると単調悪化(10.42→12.56→14.85→21.09)", fontsize=12, fontweight="bold")
ax.grid(alpha=0.25, axis="y")

ax = axs[1]
R["hgb_w"] = np.sqrt(R["sse_hgb"] / R["n"])
R["gron_w"] = np.sqrt(R["sse_gron_tight"] / R["n"])
d = R["gron_w"] - R["hgb_w"]
ax.scatter(R["hgb_w"], R["gron_w"], s=12, alpha=0.4, color="#555")
lim = [0, min(60, R[["hgb_w", "gron_w"]].max().max())]
ax.plot(lim, lim, "k--", lw=1, label="y=x(GR効果なし)")
ax.set_xlabel("HGB単体 RMSE [ft]"); ax.set_ylabel("HGB-motion GRオンtight RMSE [ft]")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_title(f"② 井別: GRを乗せると多くが対角線上(悪化)\n改善{(d<-0.1).sum()} vs 悪化{(d>0.1).sum()}", fontsize=12, fontweight="bold")
ax.legend(fontsize=9); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(ROOT / "EXP/exp098/fig1_hgb_motion.png", dpi=130); plt.close(fig)
print("pooled:", {l.replace(chr(10), " "): round(v, 3) for l, v in zip(labels, vals)})
print("saved fig1_hgb_motion.png")
