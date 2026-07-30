#!/usr/bin/env python3
"""exp288 結果図 — pooled CV / fold別Δ と best_iter / gain と価値の乖離・ブレンド転移."""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for pat in ["/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp008/.venv/lib/python3.11/"
            "site-packages/japanize_matplotlib/fonts/ipaexg.ttf",
            "/Users/aokitenju/Library/Fonts/ipaexg.ttf",
            "/Users/aokitenju/.cache/uv/archive-v0/*/japanize_matplotlib/fonts/ipaexg.ttf"]:
    hit = glob.glob(pat)
    if hit:
        font_manager.fontManager.addfont(hit[0])
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=hit[0]).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

E = Path(__file__).resolve().parent
ART = E / "artifacts"
VAR = [("none", "V0 none\n411列(=geo_v5na)", "#4c72b0"),
       ("msign", "B msign\n415列 median+符号", "#c44e52"),
       ("msr", "C msr\n418列 mean/std/range", "#dd8452"),
       ("full", "A full\n422列 11列すべて", "#55a868")]

S = {}
for v, _, _ in VAR:
    S[v] = json.loads((ART / "modelb" / f"{v}_s42" / "summary.json").read_text())
TR = json.loads((ART / "blend_transfer.json").read_text())
base = S["none"]["rmse"]
MDE = 0.0132   # [[exp282]] σ_run=0.0188 -> MDE

fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))

# ---- (1) pooled CV
cv = [S[v]["rmse"] for v, _, _ in VAR]
b = ax[0].bar(range(4), cv, color=[c for _, _, c in VAR])
ax[0].bar_label(b, fmt="%.4f", fontsize=10)
for i, x in enumerate(cv[1:], 1):
    ax[0].text(i, x + 0.0055, f"Δ{x-base:+.4f}", ha="center", fontsize=9.5, color="#b00")
ax[0].axhline(base, color="k", ls="--", lw=1.2)
ax[0].axhspan(base - MDE, base + MDE, color="0.6", alpha=.25)
ax[0].text(3.45, base + MDE + 0.001, f"±MDE {MDE}", fontsize=8, ha="right", color="0.35")
ax[0].set_xticks(range(4))
ax[0].set_xticklabels([l for _, l, _ in VAR], fontsize=8.5)
ax[0].set_ylim(base - 0.03, max(cv) + 0.022)
ax[0].set_ylabel("773井 honest CV (ft)")
ax[0].set_title("(1) pooled CV — ★3変種すべて悪化\n灰帯=測定限界(MDE)", fontsize=11)
ax[0].grid(axis="y", alpha=.3)

# ---- (2) fold別 Δ と best_iter
w = 0.26
for i, (v, lab, col) in enumerate(VAR[1:]):
    d = [S[v]["folds"][k]["rmse"] - S["none"]["folds"][k]["rmse"] for k in range(5)]
    bb = ax[1].bar(np.arange(5) + (i - 1) * w, d, w, label=lab.split("\n")[0], color=col)
    ax[1].bar_label(bb, fmt="%+.3f", fontsize=7, rotation=90, padding=2)
ax[1].axhline(0, color="k", lw=1)
ax[1].set_xticks(range(5))
ax[1].set_xticklabels([f"fold{k}\n(iter {S['none']['folds'][k]['best_iteration']})" for k in range(5)],
                      fontsize=8.5)
ax[1].set_ylabel("Δ CV vs none (ft) — 負が改善")
ax[1].set_ylim(-0.085, 0.20)
ax[1].set_title("(2) fold別Δ — ★fold0-2 は改善、fold3/4 が全部食う\n"
                f"msign の fold3 best_iter は {S['none']['folds'][3]['best_iteration']} → "
                f"{S['msign']['folds'][3]['best_iteration']} に崩壊", fontsize=10.5)
ax[1].legend(fontsize=8.5)
ax[1].grid(axis="y", alpha=.3)

# ---- (3) gain と価値の乖離 + ブレンド転移
def gain_share(v, prefix="cons_"):
    rows = list(csv.DictReader((ART / "modelb" / f"{v}_s42" / "feature_importances.csv").open()))
    k0 = list(rows[0])[0]
    kg = "gain" if "gain" in rows[0] else list(rows[0])[1]
    tot = sum(float(r[kg]) for r in rows)
    return sum(float(r[kg]) for r in rows if r[k0].startswith(prefix)) / tot

x = np.arange(3)
g = [gain_share(v) * 100 for v, _, _ in VAR[1:]]
d_st = [TR[v]["d_standalone"] for v, _, _ in VAR[1:]]
d_bl = [TR[v]["d_blend"] for v, _, _ in VAR[1:]]
ax2 = ax[2]
bb = ax2.bar(x - 0.22, g, 0.44, color="#8172b3", label="cons_* の gain シェア (%)")
ax2.bar_label(bb, fmt="%.2f%%", fontsize=9)
ax2.set_ylabel("gain シェア (%)", color="#8172b3")
ax2.set_ylim(0, 12)
ax2.tick_params(axis="y", labelcolor="#8172b3")
ax3 = ax2.twinx()
b1 = ax3.bar(x + 0.12, d_st, 0.2, color="#c44e52", label="Δ 単体 CV")
b2 = ax3.bar(x + 0.33, d_bl, 0.2, color="#dd8452", label="Δ ブレンド CV")
ax3.bar_label(b1, fmt="%+.4f", fontsize=7.5, rotation=90, padding=2)
ax3.bar_label(b2, fmt="%+.4f", fontsize=7.5, rotation=90, padding=2)
ax3.axhline(0, color="k", lw=1)
ax3.set_ylim(-0.012, 0.075)
ax3.set_ylabel("Δ CV (ft) — 正が悪化")
ax2.set_xticks(x)
ax2.set_xticklabels([l.split("\n")[0] for _, l, _ in VAR[1:]], fontsize=9)
ax2.set_title("(3) ★gain は上位でも価値はマイナス\n"
              "msign: gain 7.7%(cons_all_median は 5位/415)なのに単体+0.028・blend+0.025", fontsize=10.5)
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax3.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

fig.suptitle("exp288 — geo_v5na に arm D の cons_*(4経路の median + 符号一致)を足す → NO-GO",
             fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.955])
out = E / "exp288_cons_transplant.png"
fig.savefig(out, dpi=130)
print(f"[ok] {out}")
