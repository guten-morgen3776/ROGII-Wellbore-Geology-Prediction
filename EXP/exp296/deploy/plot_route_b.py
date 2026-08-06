#!/usr/bin/env python3
"""ルートB — 統合コスト vs CV を作図する."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
D = json.loads((E / "route_b_configs.json").read_text())["configs"]
C = json.loads((E / "route_b_cheap.json").read_text())
K = lambda d, pre: next(v for k, v in d.items() if k.startswith(pre))  # noqa: E731

# (表示名, CV, 統合コスト0-4, 推奨か)
ROWS = [
    ("L0\n彼らの5本\n(CV6.10)", K(D, "L0")["cv"], 0, "base"),
    ("L1bs\nm2n→我々M2\n(m2lib のみ)", K(C, "L1bs")["cv"], 1, "cheap"),
    ("L1\n+TabM\nのみ", K(D, "L1 ")["cv"], 2, "no"),
    ("L2\n+TabM+M2\n(m2n 残す)", K(D, "L2 ")["cv"], 3, "no"),
    ("L2s ★推奨\n+TabM+M2\n(m2n 落とす)", K(D, "L2s")["cv"], 3, "best"),
    ("L3s\n+GSN→我々SDF", K(D, "L3s")["cv"], 4, "bad"),
    ("L4s\n+ModelB441", K(D, "L4s")["cv"], 5, "no"),
]
REF_B1 = K(D, "参考 exp297")["cv"]
REF_A1 = K(D, "参考 exp296")["cv"]

fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.4))

# --- (1) ラダー ----------------------------------------------------------
names = [r[0] for r in ROWS]
cvs = [r[1] for r in ROWS]
col = {"base": "#9aa5b1", "cheap": "#f0a080", "best": "#e0663d", "no": "#c8ccd1", "bad": "#b03a3a"}
bars = ax[0].bar(range(len(ROWS)), cvs, color=[col[r[3]] for r in ROWS], edgecolor="black", lw=0.7)
for i, (b, v) in enumerate(zip(bars, cvs)):
    ax[0].text(i, v + 0.004, f"{v:.4f}", ha="center", fontsize=9.5, fontweight="bold")
    if i:
        ax[0].text(i, cvs[0] - 0.128, f"{v - cvs[0]:+.4f}", ha="center", fontsize=9,
                   color="darkgreen", fontweight="bold")
ax[0].axhline(cvs[0], ls="--", c="gray", lw=1)
ax[0].axhline(REF_B1, ls=":", c="#8e44ad", lw=1.6)
ax[0].text(len(ROWS) - 0.4, REF_B1 - 0.011, f"exp297 B1(我々のエンジン) {REF_B1:.4f}",
           ha="right", fontsize=9, color="#8e44ad", fontweight="bold")
ax[0].set_xticks(range(len(ROWS)))
ax[0].set_xticklabels(names, fontsize=8.2)
ax[0].set_ylabel("773 honest CV (RMSE, ft)")
ax[0].set_ylim(min(cvs + [REF_B1]) - 0.030, max(cvs) + 0.022)
ax[0].set_title("ルートB — yiyu の kernel に我々のアームを足す\n"
                "★L2s 6.0003 は我々の B1 5.9947 と MDE(0.0132)以下の差", fontsize=10.5)
ax[0].grid(axis="y", alpha=0.3)

# --- (2) L2s の重み ------------------------------------------------------
L2S = K(D, "L2s")
arms = L2S["arms"]
jp = {"y_c354": "C354(彼ら)", "y_gsn": "GSN dual(彼ら)", "y_warp": "WARP(彼ら)",
      "y_hmm": "HMM(彼ら)", "o_tabm": "TabM(我々★)", "o_m2": "M2 e233(我々★)"}
cc = {"y_c354": "#e0663d", "y_gsn": "#c96f6f", "y_warp": "#8fbf7f",
      "y_hmm": "#d9b45b", "o_tabm": "#9b7fb5", "o_m2": "#7fb5b0"}
L0 = K(D, "L0")
x = np.arange(2)
bottom = np.zeros(2)
for a in ["y_c354", "y_gsn", "y_warp", "y_hmm", "y_m2n", "o_tabm", "o_m2"]:
    vals = np.array([L0["held_weights_mean"].get(a, 0.0), L2S["held_weights_mean"].get(a, 0.0)])
    if vals.max() == 0:
        continue
    lab = jp.get(a, "m2_nested(彼ら)")
    ax[1].bar(x, vals, 0.55, bottom=bottom, color=cc.get(a, "#7f8c8d"),
              edgecolor="white", lw=0.8, label=lab)
    for i, v in enumerate(vals):
        if v > 0.03:
            ax[1].text(i, bottom[i] + v / 2, f"{v:.3f}", ha="center", va="center",
                       fontsize=9, color="white", fontweight="bold")
    bottom += vals
ax[1].set_xticks(x)
ax[1].set_xticklabels(["L0 = CV6.10\n(彼らの5アーム)", "L2s ★推奨\n(+TabM +M2, −m2_nested)"], fontsize=9.5)
ax[1].set_ylabel("held-fold 平均 凸重み")
ax[1].set_ylim(0, 1.02)
ax[1].set_title("L2s の重み構成 — 我々が渡す2本で w=0.37 を占める", fontsize=10.5)
ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)

fig.suptitle("exp296/exp297 deploy — ルートB(yiyu kernel + 我々のアーム)の構成決定",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(E.parent / "exp296_route_b.png", dpi=140)
print("saved", E.parent / "exp296_route_b.png")
