#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HGB系統(単一HistGradientBoosting standalone / HGB gated・blend / 打切り)に絞った
ローカルCV(773井) ↔ public LB(≈52井) の関係を整理して可視化する。
出力: docs/cv_lb_hgb_lineage.png
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patheffects import withStroke
from matplotlib.patches import FancyArrowPatch

FONT = "/Users/aokitenju/.pyenv/versions/3.12.8/lib/python3.12/site-packages/japanize_matplotlib/fonts/ipaexg.ttf"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

# subgroup colors (colorblind-safe / 前図と整合: standalone=緑, blend=青, REFUTED=赤)
C_STD, C_BL, C_REF = "#009E73", "#0072B2", "#D55E00"

# (label, CV, LB, subgroup)  subgroup: std / blend / ref
P = [
    ("exp075 std",   10.4373, 9.971, "std"),
    ("exp170",        8.4275, 8.853, "std"),
    ("exp174",        8.4192, 8.831, "std"),
    ("exp041",        8.396,  8.907, "blend"),
    ("exp059",        8.354,  8.729, "blend"),
    ("exp075 blend",  8.311,  8.640, "blend"),
    ("exp094",        8.236,  8.545, "blend"),
    ("exp119",        8.229,  8.399, "blend"),
    ("exp124",        8.06,   8.831, "ref"),
]
D = {p[0]: p for p in P}
col = {"std": C_STD, "blend": C_BL, "ref": C_REF}

fig = plt.figure(figsize=(15.5, 7.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.24,
                      left=0.06, right=0.985, top=0.88, bottom=0.11)
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])

# =============== Panel A: CV vs LB(本命帯を拡大) ===============
lo, hi = 8.0, 9.05
axA.fill_between([lo, hi], [lo, hi], [hi, hi], color="#D55E00", alpha=0.05, zorder=0)
axA.fill_between([lo, hi], [lo, lo], [lo, hi], color="#0072B2", alpha=0.05, zorder=0)
axA.plot([lo, hi], [lo, hi], ls="--", lw=1.5, color="#888888", zorder=1)
axA.text(8.92, 8.99, "LB = CV", color="#666666", fontsize=9, rotation=45,
         rotation_mode="anchor", ha="right", va="bottom", style="italic")
axA.text(8.72, 8.86, "LB > CV(gap +)", color="#B24700", fontsize=9.2, ha="center",
         va="center", rotation=45, rotation_mode="anchor", fontweight="bold")

# 点(exp075 std は枠外なので除く)
for name, cv, lb, sg in P:
    if name == "exp075 std":
        continue
    mk = "s" if sg == "blend" else ("X" if sg == "ref" else "o")
    axA.scatter(cv, lb, s=150, marker=mk, c=col[sg], edgecolors="white",
                linewidths=1.1, zorder=5)

# ラベル(leader付き)
off = {
    "exp170":       (0.045,  0.02,  "left"),
    "exp174":       (0.045, -0.055, "left"),
    "exp041":       (0.03,   0.045, "left"),
    "exp059":       (0.035,  0.02,  "left"),
    "exp075 blend": (-0.03,  0.045, "right"),
    "exp094":       (0.035, -0.01,  "left"),
    "exp119":       (0.035,  0.0,   "left"),
    "exp124":       (0.0,   -0.075, "center"),
}
for name, (dx, dy, ha) in off.items():
    _, cv, lb, sg = D[name]
    axA.annotate(name, (cv, lb), xytext=(cv + dx, lb + dy), ha=ha, fontsize=9.2,
                 color="#1a1a1a", fontweight="bold" if name in ("exp094", "exp119") else "normal",
                 path_effects=[withStroke(linewidth=2.4, foreground="white")],
                 arrowprops=dict(arrowstyle="-", lw=0.7, color="#aaaaaa",
                                 shrinkA=0, shrinkB=4), zorder=7)

# blend 系譜の矢印(exp041 -> exp119, gap 漸減)
axA.add_patch(FancyArrowPatch((8.396, 8.907), (8.229, 8.399), connectionstyle="arc3,rad=-0.28",
              arrowstyle="-|>", mutation_scale=15, lw=1.8, color=C_BL, alpha=0.55, zorder=3))
axA.annotate("blend 系譜: 多様性+projection\ngap +0.51 → +0.17(漸減・素直に転移)",
             (8.30, 8.66), ha="center", va="center", fontsize=8.6, color="#005b8f",
             path_effects=[withStroke(linewidth=2.4, foreground="white")])

# exp075 std(枠外)への注記
axA.annotate("← exp075 std: CV10.44 / LB9.97(枠外)\n  +UK117・PF160 特徴で CV−2.0 / LB−1.12\n"
             "  だが gap が −0.47 → +0.43 に符号反転\n  (uk117 の spatial-CV楽観が顕在化)",
             (8.4275, 8.853), xytext=(8.50, 8.55), ha="left", va="center", fontsize=8.4,
             color=C_STD, fontweight="bold",
             path_effects=[withStroke(linewidth=2.2, foreground="white")],
             arrowprops=dict(arrowstyle="-|>", lw=1.4, color=C_STD,
                             connectionstyle="arc3,rad=0.2"))

axA.set_xlim(lo, hi); axA.set_ylim(lo, hi)
axA.set_aspect("equal", adjustable="box")
axA.set_xlabel("ローカル CV(773井 pooled RMSE, ft)→ 低いほど良い", fontsize=10.5)
axA.set_ylabel("public LB(≈52井 pooled RMSE, ft)→ 低いほど良い", fontsize=10.5)
axA.grid(True, ls=":", lw=0.6, color="#cccccc", zorder=0)
axA.set_title("HGB系統 CV↔LB(本命帯 拡大)", fontsize=13, fontweight="bold", pad=8)
handles = [
    plt.Line2D([], [], marker="o", ls="", ms=10, mfc=C_STD, mec="white", label="単一HGB standalone"),
    plt.Line2D([], [], marker="s", ls="", ms=10, mfc=C_BL, mec="white", label="HGB gated / blend"),
    plt.Line2D([], [], marker="X", ls="", ms=11, mfc=C_REF, mec="white", label="exp124(REFUTED)"),
]
axA.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.92, edgecolor="#dddddd")

# =============== Panel B: LB−CV ギャップ(系譜順の水平バー) ===============
ORD = ["exp075 std", "exp170", "exp174",
       "exp041", "exp059", "exp075 blend", "exp094", "exp119", "exp124"]
y = np.arange(len(ORD))[::-1]  # 上から
gaps = np.array([D[n][2] - D[n][1] for n in ORD])
cols = [col[D[n][3]] for n in ORD]

axB.axvspan(0, 0.95, color="#D55E00", alpha=0.05, zorder=0)
axB.axvspan(-0.65, 0, color="#0072B2", alpha=0.05, zorder=0)
axB.axvline(0, color="#555555", lw=1.4, zorder=3)
bars = axB.barh(y, gaps, color=cols, edgecolor="white", height=0.62, zorder=4)
# exp124 はハッチで警告
bars[ORD.index("exp124")].set_hatch("///")
bars[ORD.index("exp124")].set_edgecolor("#7a2900")

for yi, n, g in zip(y, ORD, gaps):
    ha = "left" if g >= 0 else "right"
    dx = 0.015 if g >= 0 else -0.015
    axB.annotate(f"{g:+.2f}", (g + dx, yi), ha=ha, va="center", fontsize=9,
                 color="#222222", fontweight="bold",
                 path_effects=[withStroke(linewidth=2.0, foreground="white")])

axB.set_yticks(y)
axB.set_yticklabels(ORD, fontsize=9.5)
axB.set_xlim(-0.65, 0.95)
axB.set_xlabel("LB − CV(ft)   ← LB<CV(良転移/public易)      LB>CV(CV楽観が顕在) →", fontsize=10)
axB.set_title("HGB系統 LB−CV ギャップ(系譜順)", fontsize=13, fontweight="bold", pad=8)
axB.grid(True, axis="x", ls=":", lw=0.6, color="#cccccc", zorder=0)

# 群ラベル
axB.text(-0.63, y[0] + 0.62, "◆ 単一HGB standalone", fontsize=9, color=C_STD, fontweight="bold", va="bottom")
axB.text(-0.63, y[3] + 0.55, "◆ HGB gated / blend", fontsize=9, color=C_BL, fontweight="bold", va="bottom")
axB.text(-0.63, y[8] + 0.42, "◆ CV最小狙いで gap破裂 = thin-tail過適合", fontsize=8.6, color=C_REF, fontweight="bold", va="bottom")
axB.axhline(y[3] + 0.5, color="#dddddd", lw=1)
axB.axhline(y[8] + 0.5, color="#dddddd", lw=1)

fig.suptitle("HGB系統の CV↔LB 整理  —  基本 LB≧CV(対角のすぐ上・良転移)/ gap符号は spatial(UK)特徴量で決まる / "
             "CV最小化の gate過剰自由度は thin-tail で gap破裂",
             fontsize=11.5, y=0.965, color="#333333")

OUT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/docs/cv_lb_hgb_lineage.png"
fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
print("saved:", OUT)
for n in ORD:
    _, cv, lb, sg = D[n]
    print(f"  {n:14s} CV={cv:7.4f} LB={lb:6.3f}  gap={lb-cv:+.3f}  [{sg}]")
