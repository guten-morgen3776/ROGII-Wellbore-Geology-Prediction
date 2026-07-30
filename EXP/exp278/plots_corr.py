#!/usr/bin/env python3
"""exp278 図 — 「難井で脱相関が弱い」の分解。

配色: ペアは検証済6色を固定順で割り当て(CVD 隣接 ΔE 9.1 protan / 19.6 normal)。
発散は 2色+中央グレー。
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    from matplotlib import font_manager as fm
    for p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
        if Path(p).exists():
            fm.fontManager.addfont(p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
            break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 130,
                     "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8a85", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "text.color": "#0b0b0b", "font.size": 9})

ARMS = ["full249", "hmm", "warp", "sdf"]
SH = {"full249": "f249", "hmm": "HMM", "warp": "WARP", "sdf": "SDF"}
PAIRS = list(itertools.combinations(ARMS, 2))
PC = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]
INK, INK2, MUT = "#0b0b0b", "#52514e", "#8a8a85"
GOOD, BAD = "#1baf7a", "#eb6834"

d = json.load(open(ART / "corr_analysis.json"))
b7 = json.load(open(ART / "b7_deshrink.json"))
B1, B2, B3, B5, B6 = d["B1"], d["B2"], d["B3"], d["B5"], d["B6"]
x = np.arange(1, 11)


def tag(ax, s):
    ax.set_title(s, loc="left", fontsize=10.3, color=INK, pad=7, fontweight="bold")


fig, ax = plt.subplots(2, 3, figsize=(16.5, 9.2))

# (a) B1 ペア相関
a = ax[0, 0]
for k, (p, q) in enumerate(PAIRS):
    a.plot(x, [r[f"{p}x{q}"] for r in B1], "-o", color=PC[k], lw=1.6, ms=4.5,
           label=f"{SH[p]}×{SH[q]}")
a.plot(x, [r["corr_mean"] for r in B1], "-", color=INK, lw=3, label="6ペア平均", zorder=5)
a.set_xticks(x); a.set_xlabel("井の難易度 十分位(D1=易 … D10=難)")
a.set_ylabel("誤差 Pearson 相関")
a.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
a.set_ylim(0, 0.82)
tag(a, "(a) 生の誤差相関は難井で上がる(D9-D10 で段差)")

# (b) ★B2 本題
a = ax[0, 1]
a.plot(x, [r["corr_raw"] for r in B2], "-o", color=BAD, lw=2.6, ms=6, label="生の相関")
a.plot(x, [r["corr_resid"] for r in B2], "-o", color=GOOD, lw=2.6, ms=6,
       label="「縮み」成分を除いた相関")
a.set_xticks(x); a.set_xlabel("井の難易度 十分位")
a.set_ylabel("6ペア平均の誤差相関"); a.set_ylim(0, 0.72)
a.annotate(f"+{B2[-1]['corr_raw']-B2[0]['corr_raw']:.3f}",
           xy=(10, B2[-1]["corr_raw"]), xytext=(-46, 14), textcoords="offset points",
           color=BAD, fontsize=9, fontweight="bold")
a.annotate(f"{B2[-1]['corr_resid']-B2[0]['corr_resid']:+.3f} = ほぼ平坦",
           xy=(10, B2[-1]["corr_resid"]), xytext=(-96, -20), textcoords="offset points",
           color=GOOD, fontsize=9, fontweight="bold")
a.legend(frameon=False, fontsize=8.5, loc="upper left")
tag(a, "(b) ★上昇は全部「共通の縮み」— 除くと平坦")

# (c) B2 縮み由来シェア
a = ax[0, 2]
sh = [r["shrink_share"] * 100 for r in B2]
a.bar(x, sh, 0.62, color=BAD, edgecolor="white", lw=1.2)   # 単色(順位で色を変えない)
for i, v in enumerate(sh):
    a.text(x[i], v + 1.4, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
a.axhline(50, color=INK2, lw=1, ls=":")
a.annotate("誤差の半分が「共通の縮み」", (1, 50), xytext=(4, 6),
           textcoords="offset points", fontsize=7.5, color=INK2)
a.set_xticks(x); a.set_xlabel("井の難易度 十分位")
a.set_ylabel("誤差共分散のうち「共通の縮み」由来 (%)"); a.set_ylim(0, 78)
tag(a, "(c) 難井ほど誤差は「揃った縮み」で占められる")

# (d) B3 level vs swing
a = ax[1, 0]
a.plot(x, [r["level"] for r in B3], "-o", color="#eb6834", lw=2.2, ms=5.5,
       label="level(井別オフセット)の相関")
a.plot(x, [r["swing"] for r in B3], "-o", color="#2a78d6", lw=2.2, ms=5.5,
       label="swing(井内の形)の相関")
a.set_xticks(x); a.set_xlabel("井の難易度 十分位"); a.set_ylabel("6ペア平均の相関")
a.legend(frameon=False, fontsize=8.5, loc="upper left"); a.set_ylim(0, 0.72)
tag(a, "(d) level も swing も同じように上がる")

# (e) B6 多様化利得
a = ax[1, 1]
a.bar(x - 0.19, [-r["gain"] for r in B6], 0.36, color="#2a78d6", edgecolor="white", lw=1.1,
      label="絶対利得 (ft)")
for i, r in enumerate(B6):
    a.text(x[i] - 0.19, -r["gain"] + 0.03, f"{-r['gain']:.2f}", ha="center", fontsize=7,
           color=INK2)
a.set_xticks(x); a.set_xlabel("井の難易度 十分位")
a.set_ylabel("blend が最良単体より稼いだ量 (ft)")
a.set_ylim(0, 1.45)
a.text(0.02, 0.95, "★絶対 ft では難井ほど大きい(D1 0.82 → D10 1.21)\n"
                   "  相対%では 14.1% → 8.7% と下がるだけ",
       transform=a.transAxes, fontsize=8, va="top", color=INK,
       bbox=dict(fc="#fcfcfb", ec=MUT, lw=0.8, boxstyle="round,pad=0.4"))
tag(a, "(e) blend の利得は難井で「弱い」どころか最大")

# (f) B7 de-shrink
a = ax[1, 2]
names = list(b7["by_quintile"].keys())
qs = np.arange(5)
for k, n in enumerate(names):
    lab = n.replace("c を", "").replace("で条件付け", "")
    a.plot(qs, b7["by_quintile"][n], "-o", color=PC[k % len(PC)], lw=1.8, ms=5, label=lab)
a.axhline(0, color=INK, lw=1.4)
a.set_xticks(qs); a.set_xticklabels([f"Q{k+1}" for k in range(5)])
a.set_xlabel("井の難易度 5分位"); a.set_ylabel("exp265 からの差 (ft)  ↓良い")
a.legend(frameon=False, fontsize=7, loc="lower left")
a.text(0.98, 0.96, "縮みを戻す(×c)は難井のみ改善・易井は悪化。\n"
                   "leak-free に条件付けても大域 c を超えない\n"
                   f"(大域 {b7['honest']['大域スケール c (exp277 A13)']:.4f} が最良)",
       transform=a.transAxes, ha="right", va="top", fontsize=7.5, color=INK,
       bbox=dict(fc="#fcfcfb", ec=MUT, lw=0.8, boxstyle="round,pad=0.4"))
tag(a, "(f) 処方箋 = 縮みを戻す。ただし易井を痛める")

fig.suptitle("exp278  「脱相関は難井で弱い」の分解 — 上昇の正体は全アーム共通の『縮み』だった"
             "(773井 honest OOF / geo_kmeans fold)",
             fontsize=12.5, fontweight="bold", x=0.006, ha="left", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(HERE / "exp278_fig1_corr_decomposition.png", bbox_inches="tight")
plt.close(fig)
print("saved exp278_fig1_corr_decomposition.png")
