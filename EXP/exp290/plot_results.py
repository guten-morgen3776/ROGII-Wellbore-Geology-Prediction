#!/usr/bin/env python3
"""exp290 — UPF を第5アームにした 2x2 要因計画の結果を図示する."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for pat in ["/Users/aokitenju/Library/Fonts/ipaexg.ttf",
            "/Users/aokitenju/.cache/uv/archive-v0/*/japanize_matplotlib/fonts/ipaexg.ttf",
            "**/site-packages/japanize_matplotlib/fonts/ipaexg.ttf"]:
    hit = glob.glob(pat, recursive=True)
    if hit:
        font_manager.fontManager.addfont(hit[0])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=hit[0]).get_name()
        break

E = Path(__file__).resolve().parent
R = json.loads((E / "artifacts" / "results.json").read_text())
C = R["cells"]
SEEDS = (42, 43, 44)
cv = lambda mb, n, p, s: C[f"{mb}|{n}arm|{p}|s{s}"]["cv"]      # noqa: E731
mean = lambda mb, n, p: float(np.mean([cv(mb, n, p, s) for s in SEEDS]))  # noqa: E731

fig = plt.figure(figsize=(16.5, 10))
gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.24)

# (1) 2x2 要因計画(P3, seed 平均)
ax = fig.add_subplot(gs[0, 0])
labels = ["ModelB=none(411)\nUPF 無し", "ModelB=upf10(421)\nUPF を特徴に"]
four = [mean("none", 4, "P3"), mean("upf10", 4, "P3")]
five = [mean("none", 5, "P3"), mean("upf10", 5, "P3")]
x = np.arange(2)
b1 = ax.bar(x - 0.19, four, 0.36, label="4アーム", color="#7f8c8d")
b2 = ax.bar(x + 0.19, five, 0.36, label="5アーム(+UPF)", color="#1a7f37")
ax.bar_label(b1, fmt="%.4f", fontsize=9.5)
ax.bar_label(b2, fmt="%.4f", fontsize=9.5)
for i in range(2):
    ax.annotate(f"Δ{five[i]-four[i]:+.4f}", xy=(x[i] + 0.19, five[i]), xytext=(x[i] + 0.19, five[i] - 0.017),
                ha="center", fontsize=10, color="#0a7", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("773 CV (held-fold crossfit, P3)")
ax.set_ylim(min(five) - 0.028, max(four) + 0.012)
ax.legend(fontsize=9)
ax.set_title("(1) 2×2 要因計画(P3, seed3本平均)\n★UPF が特徴に入っていると、アーム追加の利得は 39% に減る", fontsize=11)

# (2) seed ごとの対応差
ax = fig.add_subplot(gs[0, 1])
for j, mb in enumerate(("none", "upf10")):
    d = [cv(mb, 5, "P3", s) - cv(mb, 4, "P3", s) for s in SEEDS]
    ax.bar(np.arange(3) + (j - 0.5) * 0.36, d, 0.34,
           label=f"{mb}: mean {np.mean(d):+.4f}", color=["#2e86c1", "#8e44ad"][j])
ax.axhline(0, color="0.3", lw=1)
ax.set_xticks(range(3))
ax.set_xticklabels([f"seed {s}" for s in SEEDS])
ax.set_ylabel("Δ CV(5アーム − 4アーム)")
ax.legend(fontsize=9)
ax.set_title("(2) 対応のある差 — ★3/3 seed で符号一致\n利得は none で −0.049、upf10 で −0.019", fontsize=11)

# (3) 後処理ラダー — ★UPF は winsor が無いと効かない
ax = fig.add_subplot(gs[1, 0])
w = 0.2
for j, (mb, n) in enumerate([("none", 4), ("none", 5), ("upf10", 4), ("upf10", 5)]):
    vals = [mean(mb, n, "P0"), mean(mb, n, "P3")]
    ax.plot([0, 1], vals, marker="o", lw=2, ms=7,
            label=f"{mb} {n}arm  (Δ{vals[1]-vals[0]:+.3f})",
            color=["#95a5a6", "#27ae60", "#5d6d7e", "#145a32"][j],
            ls="--" if n == 4 else "-")
    ax.annotate(f"{vals[1]:.4f}", xy=(1, vals[1]), xytext=(1.04, vals[1]), fontsize=9, va="center")
ax.set_xticks([0, 1])
ax.set_xticklabels(["P0(凸重みのみ)", "P3(Winsor + 奇3次)"])
ax.set_xlim(-0.12, 1.30)
ax.set_ylabel("773 CV")
ax.legend(fontsize=8.5, loc="upper right")
_p0d = mean("upf10", 5, "P0") - mean("upf10", 4, "P0")
ax.set_title(f"(3) 後処理ラダー — ★P0(凸のみ)では upf10 への UPF 追加は利得ゼロ({_p0d:+.4f})\n"
             "UPF が効くのは Winsor で暴走を刈った後だけ", fontsize=11)

# (4) UPF の獲得重み
ax = fig.add_subplot(gs[1, 1])
names = C["upf10|5arm|P3|s42"]["arm_names"]
wn = np.mean([C[f"none|5arm|P3|s{s}"]["fullfit_weights"] for s in SEEDS], axis=0)
wu = np.mean([C[f"upf10|5arm|P3|s{s}"]["fullfit_weights"] for s in SEEDS], axis=0)
xx = np.arange(len(names))
b1 = ax.bar(xx - 0.19, wn, 0.36, label="ModelB=none", color="#7f8c8d")
b2 = ax.bar(xx + 0.19, wu, 0.36, label="ModelB=upf10", color="#1a7f37")
ax.bar_label(b1, fmt="%.3f", fontsize=8.5)
ax.bar_label(b2, fmt="%.3f", fontsize=8.5)
ax.set_xticks(xx)
ax.set_xticklabels(names, fontsize=9.5)
ax.set_ylabel("full-fit 重み")
ax.legend(fontsize=9)
ax.set_title("(4) アーム重み(P3, seed平均)\n★UPF の重み 0.093 → 0.060(特徴として既に露出しているぶん減る)", fontsize=11)

best = mean("upf10", 5, "P3")
fig.suptitle("exp290 — UPF を「特徴」でなく「第5アーム」として線形ブレンドに置く\n"
             f"★最良 {best:.4f}(exp289 6.4604 から −{mean('upf10',4,'P3')-best:.4f}) / "
             f"★『特徴にする』と『アームにする』はほぼ同じ終点 = [[exp286]] の再現", fontsize=13)
fig.subplots_adjust(top=0.87, bottom=0.07, left=0.06, right=0.98)
out = E / "exp290_upf_as_arm.png"
fig.savefig(out, dpi=140)
print(f"[write] {out}")
