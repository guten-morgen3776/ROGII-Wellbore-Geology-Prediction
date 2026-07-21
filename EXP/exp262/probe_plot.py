#!/usr/bin/env python3
"""probe.json -> probe.png"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    import japanize_matplotlib as _jm  # pragma: no cover

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts" / "leak_audit"
res = json.loads((OUT / "probe.json").read_text(encoding="utf-8"))
R = res["runs"]

names = ["control", "shuffle_full", "shuffle_full_seed777", "shuffle_level",
         "pc_broken_folds", "pc_level_leak"]
labels = ["対照\n(通常 target)", "全シャッフル\nseed A", "全シャッフル\nseed B", "レベルのみ\nシャッフル",
          "陽性対照1\nfold破壊", "陽性対照2\n井平均target注入"]

fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))

ax = axes[0]
x = np.arange(len(names))
w = 0.36
ax.bar(x - w / 2, [R[n]["rmse_persistence"] for n in names], w, label="persistence (predict 0)", color="#c9c9c9")
ax.bar(x + w / 2, [R[n]["rmse_model"] for n in names], w, label="ModelB v4 CV (OOF)", color="#2b6cb0")
for i, n in enumerate(names):
    ax.text(i + w / 2, R[n]["rmse_model"] + 0.3, f"{R[n]['rmse_model']:.2f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("pooled OOF RMSE (ft)")
ax.set_title("shuffled-target test (250井, 368特徴)")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3)

ax = axes[1]
g = [R[n]["gain_vs_persistence"] for n in names]
lo = [R[n]["gain_vs_persistence"] - R[n]["boot_gain_vs_pers_ci95"][0] for n in names]
hi = [R[n]["boot_gain_vs_pers_ci95"][1] - R[n]["gain_vs_persistence"] for n in names]
ax.bar(x, g, 0.55, yerr=[lo, hi], capsize=5,
       color=["#2b6cb0", "#e07b39", "#e07b39", "#7a9e3f", "#a03050", "#a03050"])
for i, n in enumerate(names):
    ax.text(i, g[i] + 0.4, f"{g[i]:+.3f}\nP={R[n]['boot_P_model_better_than_pers']:.3f}",
            ha="center", fontsize=9)
ax.axhline(0, color="k", lw=.8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("persistence からの改善量 (ft)")
ax.set_title("学習可能な信号量 (井単位 bootstrap n=10000)")
ax.grid(axis="y", alpha=.3)

ax = axes[2]
ax.bar(x - w / 2, [R[n]["level_resid"] for n in names], w, label="level 残差", color="#a03050")
ax.bar(x + w / 2, [R[n]["swing_resid"] for n in names], w, label="swing 残差", color="#4a9ab0")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("残差 (ft)")
ax.set_title("level / swing 分解")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3)

fig.suptitle("exp262 リーク検出 probe: target を井単位でシャッフルすると CV は persistence まで崩壊する = リーク無し",
             fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT / "probe.png", dpi=140)
print("wrote", OUT / "probe.png")
