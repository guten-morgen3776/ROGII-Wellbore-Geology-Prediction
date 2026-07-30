#!/usr/bin/env python3
"""exp271 — WARP(exp207 raw)を wody geo_kmeans で refold した結果を、legacy/typewell と並べて可視化."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
geo = json.load(open(HERE / "res_geo.json"))
tw = json.load(open(HERE.parent / "exp268" / "res_s1049.json"))

# WARP raw standalone: (label, cv, corr, blendΔ, seed, leak%, color)
ARMS = [
    ("legacy\n(exp207)", 11.3089, 0.378, -1.60, "49", 98.1, "#377eb8"),
    ("geo_kmeans\n(exp271 ★)", geo["raw"]["cv"], geo["raw"]["corr"], geo["raw"]["blend_delta"], "49", 96.5, "#e41a1c"),
    ("typewell\n(exp268)", tw["raw"]["cv"], tw["raw"]["corr"], tw["raw"]["blend_delta"], "1049", 0.0, "#4daf4a"),
]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))

# (1) raw standalone CV
ax = axes[0]
names = [a[0] for a in ARMS]
cvs = [a[1] for a in ARMS]
cols = [a[6] for a in ARMS]
bars = ax.bar(names, cvs, color=cols, alpha=.85)
for b, a in zip(bars, ARMS):
    ax.text(b.get_x()+b.get_width()/2, a[1]+0.01, f"{a[1]:.3f}\nseed{a[4]} / リーク{a[5]:.0f}%",
            ha="center", va="bottom", fontsize=9.5)
ax.set_ylim(10.5, 12.0)
ax.set_ylabel("WARP raw standalone 773 CV (RMSE, ft)")
ax.set_title("WARP raw の CV は分割で変わる\n★geo(11.05)≈legacy(11.31) 同seed49・高リーク帯", fontsize=12)

# (2) geo fold別 best_raw vs flat(全fold健全=崩壊なし)
ax = axes[1]
info = geo["info"]
fids = sorted(info, key=int)
x = np.arange(len(fids)); w = 0.38
flats = [info[f]["flat"] for f in fids]
brs = [info[f]["best_raw"] for f in fids]
ax.bar(x-w/2, flats, w, color="#bbb", label="flat(persistence 床)", alpha=.85)
ax.bar(x+w/2, brs, w, color="#e41a1c", label="best_raw(WARP)", alpha=.85)
for i, f in enumerate(fids):
    ax.text(i+w/2, brs[i]+0.1, f"{brs[i]:.2f}", ha="center", va="bottom", fontsize=9)
    ax.text(i, max(flats[i], brs[i])+0.5, f"Δ{brs[i]-flats[i]:+.1f}", ha="center", fontsize=8.5, color="#333")
ax.set_xticks(x); ax.set_xticklabels([f"fold{f}" for f in fids])
ax.set_ylabel("RMSE (ft)")
ax.set_title("geo は全5fold で床を明確に下回る=崩壊なし\n(exp268 typewell の fold2=14.96/床20.08 と対照)", fontsize=12)
ax.legend(fontsize=9)

# (3) PF×WARP 脱相関(blend Δ と corr)は分割不変
ax = axes[2]
deltas = [a[3] for a in ARMS]
corrs = [a[2] for a in ARMS]
bars = ax.bar(names, deltas, color=cols, alpha=.85)
for b, a in zip(bars, ARMS):
    ax.text(b.get_x()+b.get_width()/2, a[3]-0.03, f"{a[3]:+.3f}\nρ={a[2]:.3f}",
            ha="center", va="top", fontsize=9.5)
ax.set_ylabel("PF×WARP blend Δ (ft, 負=改善)")
ax.set_ylim(-1.75, 0)
ax.set_title("★脱相関(blend価値)は分割で不変\ngeo Δ−1.60 = legacy −1.60(typewell −1.44)", fontsize=12)
ax.axhline(0, color="k", lw=.6)

plt.suptitle("exp271 — WARP(exp207 raw)を wody geo_kmeans_5fold で再学習"
             f"(raw 773 CV = {geo['raw']['cv']:.3f} / seed49 / 100ep / 早期停止なし / 全fold健全)",
             fontsize=13, y=1.02)
plt.tight_layout()
out = HERE / "exp271_geo_refold_cv.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
