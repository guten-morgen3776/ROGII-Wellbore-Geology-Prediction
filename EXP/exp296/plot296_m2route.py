#!/usr/bin/env python3
"""exp296 補遺の作図 — 「C354 は M2 の言い換えか」「A1 の public 見込み」."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
D = json.loads((E / "artifacts" / "supp296_m2_route.json").read_text())

fig, ax = plt.subplots(1, 3, figsize=(16, 5.0))

# --- (1) T1: 加法性 ------------------------------------------------------
tags = ["V5", "M6*", "A1", "A3", "F6", "B1"]
lab = {"V5": "V5\n(base)", "M6*": "V5+M2", "A1": "A1\nV5+C354",
       "A3": "A3\n+C354+M2", "F6": "F6\n(exp293)", "B1": "B1\n(exp297)"}
cv = [D["blend"][k]["cv"] for k in tags]
col = ["#9aa5b1", "#7fb5b0", "#e0663d", "#8e44ad", "#7fb5b0", "#8e44ad"]
b = ax[0].bar(range(len(tags)), cv, color=col, edgecolor="black", lw=0.7)
for i, v in enumerate(cv):
    ax[0].text(i, v + 0.008, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")
ax[0].annotate("", xy=(3, 6.030), xytext=(2, 6.030),
               arrowprops=dict(arrowstyle="->", color="darkgreen", lw=2))
ax[0].text(2.5, 6.037, "M2 を足すと\nさらに −0.0705", ha="center", fontsize=9,
           color="darkgreen", fontweight="bold")
ax[0].set_xticks(range(len(tags)))
ax[0].set_xticklabels([lab[k] for k in tags], fontsize=8.5)
ax[0].set_ylabel("773 honest CV (RMSE, ft)")
ax[0].set_ylim(5.96, 6.36)
m2w = D["T1"]["A3_m2_weight"]
ax[0].set_title(f"T1 — C354 と M2 は代替でなく加法\nA3 で M2 はまだ w={m2w:.3f} を取る", fontsize=10)
ax[0].grid(axis="y", alpha=0.3)

# --- (2) T3: 難易度五分位ごとの Δ ----------------------------------------
x = np.arange(5)
w = 0.2
series = [("M6*", "V5+M2", "#7fb5b0"), ("F6", "F6(exp293)", "#3498db"),
          ("A1", "A1(exp296)", "#e0663d"), ("B1", "B1(exp297)", "#8e44ad")]
for j, (tag, name, c) in enumerate(series):
    d = D["T3"][tag + "_delta_vs_V5"]
    ax[1].bar(x + (j - 1.5) * w, d, w, color=c, edgecolor="black", lw=0.5, label=name)
ax[1].axhline(0, c="black", lw=1)
ax[1].set_xticks(x)
ax[1].set_xticklabels([f"Q{i+1}" for i in range(5)])
ax[1].set_xlabel("base(V5)難易度 五分位  ← 易   難 →")
ax[1].set_ylabel("V5 からの Δ pooled RMSE (負=改善)")
ax[1].legend(fontsize=8.5)
ax[1].set_title("T3 — 利得は全部 Q5(最難)。★易井 Q1 の損傷は\nA1 +0.095 が F6 +0.267 の 1/3 で済む", fontsize=10)
ax[1].grid(axis="y", alpha=0.3)

# --- (3) T4: 52井 draw --------------------------------------------------
k = "易井寄り(public 模擬)"
names = ["V5", "M6*", "A1", "F6", "B1"]
disp = {"V5": "V5\nexp292", "M6*": "V5+M2", "A1": "A1\nexp296", "F6": "F6\nexp293", "B1": "B1\nexp297"}
vals = [D["T4"][k][f"mean_{n}"] for n in names]
base = D["T4"][k]["mean_V5"]
c2 = ["#9aa5b1", "#7fb5b0", "#e0663d", "#3498db", "#8e44ad"]
bb = ax[2].bar(range(len(names)), vals, color=c2, edgecolor="black", lw=0.7)
for i, v in enumerate(vals):
    ax[2].text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    if i:
        ax[2].text(i, base - 0.045, f"{v - base:+.3f}", ha="center", fontsize=9,
                   color="darkred", fontweight="bold")
ax[2].axhline(base, ls="--", c="gray", lw=1)
ax[2].set_xticks(range(len(names)))
ax[2].set_xticklabels([disp[n] for n in names], fontsize=9)
ax[2].set_ylabel("52井 draw の平均 RMSE (5000回)")
ax[2].set_ylim(2.55, 2.83)
p = D["T4"][k]["P(A1<F6)"]
ax[2].set_title(f"T4 — 易井寄り 52井 draw(public 模擬)\n★P(A1 < F6) = {p:.3f} / A1 の悪化は F6 の 57%", fontsize=10)
ax[2].grid(axis="y", alpha=0.3)

fig.suptitle("exp296 補遺 — 「C354 は M2 の言い換えか」の検証(ユーザ指摘への回答)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(E / "exp296_m2route.png", dpi=140)
print("saved", E / "exp296_m2route.png")
