"""exp100 図 — dip補正は微小かつ弱予測(R²0.093)、再帰適用は発散。saved artifactsから(再学習なし)。"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
r0 = pd.read_parquet(ROOT / "EXP/exp100/round0_feats.parquet")
td = r0["target_dip"].values

fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2))

# ① 補正すべきdipの分布(微小・0中心)
ax = axs[0]
ax.hist(np.clip(td, -0.2, 0.2), bins=120, color="#4caf50", alpha=0.85)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("target_dip = 真の局所dip − 現dip [ft/ft]")
ax.set_ylabel("step数")
ax.set_title(f"① 補正すべきdipは微小・ほぼ0中心\nstd={td.std():.3f} ft/ft, |>0.05|={np.mean(np.abs(td)>0.05)*100:.1f}%\n"
             f"→ honest OOF で R²=0.093(corr0.31)=信号9%・ノイズ91%", fontsize=11, fontweight="bold")
ax.grid(alpha=0.2)

# ② standalone RMSE(既知値) + 再帰適用は発散
ax = axs[1]
labels = ["flat", "正準GR-PF\n(8seed)", "exp075\nd_sub1", "dip補正PF\n(再帰, α=1)"]
vals = [15.9099, 12.62, 10.41, 60]  # 最後は発散をバーで頭打ち表示(実測~453, subset)
cols = ["#999", "#c0504d", "#2196f3", "#9c27b0"]
b = ax.bar(range(4), vals, color=cols)
for i, (bb, v) in enumerate(zip(b, vals)):
    txt = "≈453\n(発散)" if i == 3 else f"{v:.2f}"
    ax.text(bb.get_x()+bb.get_width()/2, min(v, 58)+0.5, txt, ha="center", fontweight="bold", fontsize=9.5)
ax.set_ylim(0, 64); ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("honest pooled RMSE [ft]")
ax.set_title("② MLでdipを再帰補正→発散(subset 453ft)\n微小dip誤差が積分+慣性MOM0.998で500倍増幅\n"
             "(全773再帰は1掃引2.5h未完=in-loop MLは計算非現実的)", fontsize=11, fontweight="bold")
ax.grid(alpha=0.2, axis="y")

fig.tight_layout(); fig.savefig(ROOT / "EXP/exp100/fig_dip_ml.png", dpi=130); plt.close(fig)
print(f"target_dip std={td.std():.4f} |>0.05|={np.mean(np.abs(td)>0.05):.3f}")
print("saved fig_dip_ml.png")
