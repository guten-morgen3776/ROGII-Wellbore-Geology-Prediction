#!/usr/bin/env python3
"""exp297 — C354 を exp293 F6 に第7アームとして加えた結果を作図する."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
ART = E / "artifacts"
D = json.loads((ART / "blend297.json").read_text())

ORDER = ["F6", "B1", "B2"]
LABEL = {"F6": "F6\nexp293 base\n(6arm)", "B1": "B1 ★主処置\n+C354\n(7arm)",
         "B2": "B2 副次\nModelB→C354\n(6arm)"}
ARMS = ["modelb441", "warp", "hmm", "sdf", "tabm", "m2", "c354"]
ARM_JP = {"modelb441": "ModelB441", "warp": "WARP", "hmm": "HMM", "sdf": "CNN-SDF",
          "tabm": "TabM", "m2": "M2(e233)", "c354": "C354(新)"}
COL = {"modelb441": "#6b8fb5", "warp": "#8fbf7f", "hmm": "#d9b45b", "sdf": "#c96f6f",
       "tabm": "#9b7fb5", "m2": "#7fb5b0", "c354": "#e0663d"}

fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.2))

# --- (1) CV ラダー -------------------------------------------------------
cv = [D["blend"][k]["cv"] for k in ORDER]
base = D["blend"]["F6"]["cv"]
bars = ax[0].bar(range(len(ORDER)), cv,
                 color=["#9aa5b1", "#e0663d", "#f0a080"], edgecolor="black", lw=0.7)
for i, (b, v) in enumerate(zip(bars, cv)):
    ax[0].text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}",
               ha="center", fontsize=11, fontweight="bold")
    if i:
        ax[0].text(b.get_x() + b.get_width() / 2, v - 0.035, f"{v - base:+.4f}",
                   ha="center", fontsize=10, color="darkgreen", fontweight="bold")
ax[0].axhline(base, ls="--", c="gray", lw=1)
ax[0].set_xticks(range(len(ORDER)))
ax[0].set_xticklabels([LABEL[k] for k in ORDER], fontsize=9)
ax[0].set_ylabel("773 honest CV (RMSE, ft)")
ax[0].set_ylim(min(cv) - 0.055, max(cv) + 0.030)
bs = D["bootstrap"]["B1_vs_F6"]
ax[0].set_title(f"CV ラダー — B1: {base:.4f} → {cv[1]:.4f}(チーム最良 CV 更新)\n"
                f"井単位 bootstrap CI90 [{bs['delta_p05']:+.3f}, {bs['delta_p95']:+.3f}] "
                f"/ P(改善)={bs['p_improve']:.3f}", fontsize=10)
ax[0].grid(axis="y", alpha=0.3)

# --- (2) 重み構成 --------------------------------------------------------
x = np.arange(2)
bottom = np.zeros(2)
for a in ARMS:
    vals = np.array([D["blend"][k]["held_weights_mean"].get(a, 0.0) for k in ("F6", "B1")])
    ax[1].bar(x, vals, 0.55, bottom=bottom, color=COL[a], edgecolor="white", lw=0.8,
              label=ARM_JP[a])
    for i, v in enumerate(vals):
        if v > 0.03:
            ax[1].text(i, bottom[i] + v / 2, f"{v:.3f}", ha="center", va="center",
                       fontsize=9, color="white", fontweight="bold")
    bottom += vals
ax[1].set_xticks(x)
ax[1].set_xticklabels(["F6 (base)", "B1 (+C354)"], fontsize=10)
ax[1].set_ylabel("held-fold 平均 凸重み")
ax[1].set_ylim(0, 1.02)
ax[1].set_title("重み構成 — ★ModelB441 が .147 → .017、SDF が .288 → .354", fontsize=10)
ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4)

# --- (3) C354 の脱相関 ---------------------------------------------------
peers = ["modelb441", "tabm", "hmm", "m2", "sdf", "warp"]
rl = [D["rho_level"]["c354"][p] for p in peers]
ax[2].barh(range(len(peers)), rl,
           color=["#c0392b" if v > 0.8 else "#2e86c1" for v in rl],
           edgecolor="black", lw=0.7)
for i, v in enumerate(rl):
    ax[2].text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=10)
ax[2].set_yticks(range(len(peers)))
ax[2].set_yticklabels([ARM_JP[p] for p in peers], fontsize=10)
ax[2].set_xlabel("ρ_level (井単位平均残差の相関)")
ax[2].set_xlim(0, 1.0)
ax[2].axvline(0.8, ls=":", c="gray")
ax[2].set_title("C354 の脱相関\nSDF 0.552 / WARP 0.496 = 別軸、\nModelB441 0.868 / TabM 0.834 = 同族", fontsize=10)
ax[2].grid(axis="x", alpha=0.3)

fig.suptitle("exp297 — exp293(6アーム, 過去最良 CV 6.0744)に C354 を第7アームとして追加",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(E / "exp297_summary.png", dpi=140)
print("saved", E / "exp297_summary.png")
