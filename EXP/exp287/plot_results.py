#!/usr/bin/env python3
"""exp287 結果図 — 後処理ラダー / アームアブレーション / 重み構成+bootstrap."""
from __future__ import annotations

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
R = json.loads((E / "artifacts" / "results.json").read_text())
ABL = json.loads((E / "artifacts" / "ablation_arms.json").read_text())
MB = R["standalone"]["modelb_geo_v5na"]

SDF = [("e264_argmin", "exp264 argmin\n(8.083 / LB6.004実績)", "#937860"),
       ("e284_argmin_sg", "exp284 argmin_sg\n(7.490 / LB安全)", "#4c72b0"),
       ("e284_fused", "exp284 fused\n(7.451 / Viterbi罰)", "#c44e52")]
LAD = ["P0", "P1", "P2", "P3"]
LADL = ["P0\n重みのみ", "P1\n+winsor", "P2\n+奇3次", "P3\n両方"]

fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))

# ---- (1) 後処理ラダー x SDF 変種
w = 0.26
for i, (k, lab, col) in enumerate(SDF):
    v = [R["blend"][f"{k}|{p}"]["cv"] for p in LAD]
    b = ax[0].bar(np.arange(4) + (i - 1) * w, v, w, label=lab, color=col)
    ax[0].bar_label(b, fmt="%.4f", fontsize=7.5, rotation=90, padding=2)
ax[0].axhline(MB, color="k", ls="--", lw=1.3)
ax[0].axhline(6.577, color="#55a868", ls=":", lw=1.3)
ax[0].set_xlim(-1.25, 3.62)
ax[0].text(-1.2, MB + 0.007, f"ModelB単体 {MB:.4f}", fontsize=8.5, ha="left")
ax[0].text(-1.2, 6.5793, "exp279 6.5775 /\nexp283 v6arm 6.5766", fontsize=8, ha="left", color="#3d7a4c")
ax[0].set_xticks(range(4))
ax[0].set_xticklabels(LADL, fontsize=9)
ax[0].set_ylim(6.42, 6.82)
ax[0].set_ylabel("773井 honest CV (ft)")
ax[0].set_title("(1) 後処理ラダー × SDF変種\nModelB=exp276 geo_v5na / M2なし", fontsize=11)
ax[0].legend(fontsize=8, loc="upper right")
ax[0].grid(axis="y", alpha=.3)

# ---- (2) アームアブレーション(P3)
combos = ["modelb+sdf", "modelb+sdf+warp", "modelb+sdf+hmm", "modelb+sdf+warp+hmm"]
cl = ["+SDF\n(2アーム)", "+SDF+WARP", "+SDF+HMM", "+SDF+WARP+HMM"]
for i, (k, lab, col) in enumerate(SDF[1:]):
    v = [ABL[f"{k}|{c}"] for c in combos]
    b = ax[1].bar(np.arange(4) + (i - 0.5) * 0.34, v, 0.34, label=lab, color=col)
    ax[1].bar_label(b, fmt="%.4f", fontsize=8, padding=2)
ax[1].axhline(MB, color="k", ls="--", lw=1.3)
ax[1].set_xlim(-0.95, 3.55)
ax[1].text(-0.9, MB + 0.007, f"ModelB単体 {MB:.4f}", fontsize=8.5, ha="left")
ax[1].set_xticks(range(4))
ax[1].set_xticklabels(cl, fontsize=9)
ax[1].set_ylim(6.42, 6.82)
ax[1].set_ylabel("773井 honest CV (ft)")
ax[1].set_title("(2) アームアブレーション(P3)\n★WARP単独は寄与ゼロ、効くのは HMM", fontsize=11)
ax[1].legend(fontsize=8, loc="upper right")
ax[1].grid(axis="y", alpha=.3)

# ---- (3) P3 の held-fold 重み構成 + seed sd + bootstrap
arms = ["modelb", "warp", "hmm", "sdf"]
cols = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
bottom = np.zeros(3)
for j, (a, c) in enumerate(zip(arms, cols)):
    vals = np.array([np.mean([w[j] for w in R["blend"][f'{k}|P3']["held_weights"]]) for k, _, _ in SDF])
    ax[2].bar(range(3), vals, 0.55, bottom=bottom, label=a, color=c)
    for x, (v, b0) in enumerate(zip(vals, bottom)):
        if v > 0.04:
            ax[2].text(x, b0 + v / 2, f"{v:.3f}", ha="center", va="center", fontsize=9, color="w")
    bottom += vals
for x, (k, _, _) in enumerate(SDF):
    s = R["seed_sigma"][k]["sd"]
    bt = R["bootstrap"][k]
    ax[2].text(x, 1.03, f"CV {R['blend'][f'{k}|P3']['cv']:.4f}\nseed sd {s:.4f}\n"
                        f"boot Δ95% [{bt['delta_p05']:.3f}, {bt['delta_p95']:.3f}]\nP(改善)={bt['p_improve']:.3f}",
               ha="center", fontsize=8)
ax[2].set_xticks(range(3))
ax[2].set_xticklabels([l for _, l, _ in SDF], fontsize=8.5)
ax[2].set_ylim(0, 1.34)
ax[2].set_ylabel("held-fold 平均重み(和=1)")
ax[2].set_title("(3) P3 の重み構成と有意性\n井単位 paired bootstrap 2000回", fontsize=11)
ax[2].legend(fontsize=8, loc="lower right", ncol=4)

fig.suptitle("exp287 — exp276 geo_v5na を1アームとして HMM/WARP/CNN-SDF と線形ブレンド(M2なし)",
             fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.955])
out = E / "exp287_modelb_arm_blend.png"
fig.savefig(out, dpi=130)
print(f"[ok] {out}")
