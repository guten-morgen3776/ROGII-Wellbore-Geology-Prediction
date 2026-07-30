#!/usr/bin/env python3
"""exp270 — full249 を wody geo_kmeans で refold した結果を、exp266(well/typewell)と並べて可視化."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# py3.12: japanize-matplotlib broken -> ipaexg 直add(env-japanize-matplotlib-broken-py312)
for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
e266 = json.load(open(HERE.parent / "exp266" / "artifacts" / "main" / "results.json"))
e270 = json.load(open(HERE / "artifacts" / "main" / "results.json"))

rows = [
    ("well\n(exp266)", e266["well"], "#377eb8"),
    ("geo_kmeans\n(exp270 ★)", e270["geo"], "#e41a1c"),
    ("typewell\n(exp266)", e266["csv"], "#4daf4a"),
]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))

# (1) pooled CV
ax = axes[0]
names = [r[0] for r in rows]
pooled = [r[1]["pooled_rmse"] for r in rows]
leak = [r[1]["audit"]["leak_pct_mean"] for r in rows]
cols = [r[2] for r in rows]
bars = ax.bar(names, pooled, color=cols, alpha=.85)
for b, p, lk in zip(bars, pooled, leak):
    ax.text(b.get_x()+b.get_width()/2, p+0.02, f"{p:.3f}\n型井リーク{lk:.0f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylim(7.5, 8.6)
ax.set_ylabel("pooled 773 honest CV (RMSE, ft)")
ax.set_title("full249 の CV は分割で変わる\n★geo は well とほぼ同じ(≠ typewell)", fontsize=12)
ax.axhline(pooled[0], color="#377eb8", ls=":", lw=1, alpha=.6)

# (2) level^2 / swing^2 分解
ax = axes[1]
x = np.arange(len(rows))
lv2 = [r[1]["level"]**2 for r in rows]
sw2 = [r[1]["swing"]**2 for r in rows]
ax.bar(x, lv2, color="#984ea3", label="level²(井別オフセット)", alpha=.85)
ax.bar(x, sw2, bottom=lv2, color="#ff7f00", label="swing²(形状)", alpha=.85)
for i in range(len(rows)):
    ax.text(i, lv2[i]/2, f"{lv2[i]:.1f}", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
    ax.text(i, lv2[i]+sw2[i]/2, f"{sw2[i]:.1f}", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylabel("RMSE² 分解 (= level² + swing²)")
ax.set_title("楽観の正体は level(フィールドdatum)\ngeo の level²=35.3 ≈ well 34.1 ≪ typewell 40.1", fontsize=12)
ax.legend(fontsize=9, loc="lower right")

# (3) fold別
ax = axes[2]
w = 0.26
for j, (nm, v, c) in enumerate(rows):
    fr = [f["rmse"] for f in v["folds"]]
    ax.bar(np.arange(5)+(j-1)*w, fr, width=w, color=c, alpha=.85, label=nm.replace("\n", " "))
ax.set_xticks(np.arange(5)); ax.set_xticklabels([f"fold{i}" for i in range(5)])
ax.set_ylabel("fold別 RMSE (ft)")
ax.set_title("fold別: typewell だけ fold2 が 11.76 と突出\n(型井リーク0%=真の外挿)。geo は突出なし", fontsize=12)
ax.legend(fontsize=8)
ax.axhline(15.91, color="gray", ls="--", lw=.8, alpha=.5)

plt.suptitle("exp270 — full249 を wody geo_kmeans_5fold で再学習(773 honest CV = 7.954)",
             fontsize=13, y=1.02)
plt.tight_layout()
out = HERE / "exp270_geo_refold_cv.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
