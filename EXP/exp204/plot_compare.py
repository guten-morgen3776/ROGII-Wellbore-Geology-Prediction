"""
exp204 比較図: 純GR WARP を天井ラダーと typewell ablation で位置づける。
  ../exp008/.venv/bin/python plot_compare.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

HERE = Path(__file__).resolve().parent
cv_tw = json.load(open(HERE / "cv_tw.json"))["cv"]
cv_notw = json.load(open(HERE / "cv_notw.json"))["cv"] if (HERE / "cv_notw.json").exists() else None

# 天井ラダー(pooled TVT RMSE, 773)
ladder = [
    ("flat persistence", 15.9099, "gray"),
    ("純GR WARP (exp204, typewell ON)", cv_tw, "tab:red"),
    ("isolated PF (exp160)", 10.7248, "tab:blue"),
    ("full-feature U2Net (exp140)", 10.18, "tab:green"),
]
if cv_notw is not None:
    ladder.insert(1, ("純GR WARP (typewell OFF, 生GRのみ)", cv_notw, "tab:orange"))

labels = [x[0] for x in ladder]; vals = [x[1] for x in ladder]; cols = [x[2] for x in ladder]
order = np.argsort(vals)  # 小さい(良い)順に上へ
labels = [labels[i] for i in order]; vals = [vals[i] for i in order]; cols = [cols[i] for i in order]

fig, ax = plt.subplots(figsize=(9, 4.5))
y = np.arange(len(labels))
ax.barh(y, vals, color=cols, alpha=0.85)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()
for i, v in enumerate(vals):
    ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=9)
ax.set_xlabel("pooled TVT RMSE (ft, 773井 honest OOF)")
ax.set_title("exp204: 純GR WARP アームの位置づけ(小さいほど良い)")
ax.axvline(10.18, color="tab:green", ls=":", lw=1, alpha=0.6)
ax.axvline(15.9099, color="gray", ls=":", lw=1, alpha=0.6)
ax.set_xlim(9, 16.5)
plt.tight_layout()
plt.savefig(HERE / "ceiling_ladder.png", dpi=120)
print("saved ceiling_ladder.png")
print("CV typewell ON:", cv_tw, "| OFF:", cv_notw)
