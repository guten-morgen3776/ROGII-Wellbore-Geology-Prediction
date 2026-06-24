"""
exp121 — 介入結果のまとめ図。
  左:  in-loop soft factorial (baseline -> maponly[commit] -> postmean[hedge=平均])
  中:  seed-ensemble 読み出し (lw/mean/median/trim20/modeaware/spreadgate)、全体 vs 発散井 vs 非発散井
  右:  「平均は発散の尾だけ救い、本体を悪化させる」= hedge のトレードオフ
出力: fig3_intervention.png
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
OUT = ROOT / "EXP/exp121"
intv = json.load(open(OUT / "intervention_pooled.json"))
seed = json.load(open(OUT / "seedmodes_pooled.json"))

fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))

# --- 左: in-loop soft factorial
keys = ["persist", "baseline", "maponly", "postmean"]
labs = ["persistence", "baseline\n(生多峰GR)", "maponly\n(commit)", "postmean\n(hedge=平均)"]
vals = [intv[k] for k in keys]
colors = ["#888", "#1f77b4", "#ff7f0e", "#2ca02c"]
b = ax[0].bar(labs, vals, color=colors)
ax[0].bar_label(b, fmt="%.2f", fontsize=9)
ax[0].axhline(intv["baseline"], color="#1f77b4", ls=":", lw=1)
ax[0].set_ylabel("pooled RMSE (773 honest)")
ax[0].set_title("in-loop: 生GRを単峰ソフトに置換すると悪化\n(広帯域で競合罠へ飛ぶ)", fontsize=11)
ax[0].set_ylim(0, max(vals) * 1.15)

# --- 中: seed-ensemble 読み出し, 全体
ro = ["lw", "mean", "median", "trim20", "modeaware", "spreadgate"]
rl = ["lw\n(尤度加重)", "mean", "median", "trim20", "modeaware\n(二峰時mean)", "spreadgate\n(分散gate)"]
allv = [seed[f"pooled_{k}"] for k in ro]
b2 = ax[1].bar(rl, allv, color=["#1f77b4", "#2ca02c", "#2ca02c", "#2ca02c", "#9467bd", "#d62728"])
ax[1].bar_label(b2, fmt="%.2f", fontsize=8)
ax[1].axhline(seed["pooled_lw"], color="#1f77b4", ls=":", lw=1)
ax[1].set_ylabel("pooled RMSE (773)")
ax[1].set_title(f"seed読み出し(全体): 平均は本体を悪化\n(lw={seed['pooled_lw']:.2f} が最良)", fontsize=11)
ax[1].set_ylim(min(allv) * 0.9, max(allv) * 1.05)
ax[1].tick_params(axis="x", labelsize=8)

# --- 右: 発散井 vs 非発散井(条件付き)
divv = [seed[f"pooled_{k}_div"] for k in ro]
ndivv = [seed[f"pooled_{k}_ndiv"] for k in ro]
x = np.arange(len(ro)); wd = 0.38
ax[2].bar(x - wd/2, divv, wd, label=f"発散井 (n={seed['n_diverged']})", color="#d62728")
ax[2].bar(x + wd/2, ndivv, wd, label="非発散井", color="#1f77b4")
ax[2].set_xticks(x); ax[2].set_xticklabels(rl, fontsize=8)
ax[2].set_ylabel("pooled RMSE (条件付き)")
ax[2].set_title("平均/hedge は発散井を救うが\n非発散井を悪化(トレードオフ)", fontsize=11)
ax[2].legend(fontsize=9)
for xi, v in zip(x - wd/2, divv):
    ax[2].text(xi, v + 0.3, f"{v:.0f}", ha="center", fontsize=7, color="#d62728")

fig.suptitle("exp121 — 「二峰なら平均」介入: 発散の尾だけ救い、本体は悪化(GR非一意は背景定数; exp096/097と整合)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT / "fig3_intervention.png", dpi=130)
print("saved fig3_intervention.png")
