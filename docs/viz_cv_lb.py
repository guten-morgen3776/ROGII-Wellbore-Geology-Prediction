#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""docs/cv_lb_scores.md の CV↔LB 対応を可視化する。
同系統(手法ファミリ)は同じ色。左=散布図(CV vs LB, y=x基準線), 右=LB−CVギャップ棒。
出力: docs/cv_lb_relationship.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401  日本語フォント
import numpy as np

# ---- データ (docs/cv_lb_scores.md の表より) -------------------------------
# (exp, label, CV, LB, family)
# CV/LB の両方が数値で揃う提出のみ散布図に載せる。
ROWS = [
    # baseline
    ("exp001", "flat persistence",        15.9099, 15.883, "baseline"),
    # offset 空間 (IDW平面 / Kriging) — CV>LB(LB悲観)系
    ("exp004", "offset spatial K3",        12.2919, 14.419, "offset"),
    ("exp021", "offset UK",                10.8638, 12.197, "offset"),
    ("exp024", "offset-UK shrink",          9.8750, 12.329, "offset"),
    ("exp029", "offset-UK K4",             10.6414, 12.005, "offset"),
    # 公開NB DWT-GBDT 系
    ("公開NB", "9-251 dwt GBDT",           10.4046,  9.800, "nb_dwt"),
    ("exp007", "NB+cloudplane",             9.9754,  9.587, "nb_dwt"),
    ("exp013", "cloudplane CB1本",         10.1964, 10.084, "nb_dwt"),
    # PF 物理モデル系 (重テール / favorable-draw)
    ("exp011", "PF-only",                  11.0791,  9.150, "pf"),
    ("exp012", "PF+global縮小",            10.5688,  8.942, "pf"),
    ("exp017", "PF+seed_std ramp",         10.4867,  8.986, "pf"),
    ("exp023", "selector-PF",              10.3680,  8.777, "pf"),
    # honest stack / blend
    ("exp019", "PF×KNN blend",              9.5119,  9.559, "stack"),
    ("exp034", "refined PF×KNN stack",      8.6175,  9.221, "stack"),
    ("exp041", "gated combiner",            8.3960,  8.907, "stack"),
    ("exp059", "exp041×ridge-sp45",         8.3050,  8.729, "stack"),
]

# CV が無い / honest でない特別ケース (散布図には載せず注記)
SPECIAL = [
    ("exp047(凍結)", 11.844, "offset", "CV不確実(変分×peer)"),
    ("公開NB dual-pipeline", 7.620, "leak", "公開最強だが非honest(リーク+重テール)"),
]

FAMILIES = {
    "baseline": ("flat persistence (基準)",        "#7f7f7f", "o"),
    "offset":   ("offset 空間 (IDW/Kriging)",       "#1f77b4", "s"),
    "nb_dwt":   ("公開NB DWT-GBDT",                 "#2ca02c", "^"),
    "pf":       ("PF 物理モデル (重テール)",        "#d62728", "v"),
    "stack":    ("honest stack / blend",            "#9467bd", "D"),
    "leak":     ("公開NB dual-pipeline (非honest)", "#000000", "*"),
}

# ---- 図 -------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(17, 8.2),
                               gridspec_kw={"width_ratios": [1.25, 1]})

# ===== 左: 散布図 CV vs LB ==================================================
lo, hi = 7.4, 16.6
axL.plot([lo, hi], [lo, hi], color="k", ls="--", lw=1, alpha=0.6, zorder=1)
axL.text(hi - 0.15, hi - 0.15, "LB = CV", ha="right", va="top",
         rotation=45, fontsize=9, color="k", alpha=0.7)
# CV楽観 / CV悲観 の領域注記
axL.text(8.0, 14.8, "上側 = LB が CV より悪い\n(CV 楽観: spatial が顕著)",
         fontsize=9, color="#1f77b4", alpha=0.85,
         bbox=dict(boxstyle="round", fc="white", ec="#1f77b4", alpha=0.6))
axL.text(13.6, 8.3, "下側 = LB が CV より良い\n(CV 悲観: PF重テール / 強NB)",
         fontsize=9, color="#d62728", ha="center", alpha=0.85,
         bbox=dict(boxstyle="round", fc="white", ec="#d62728", alpha=0.6))

for fam, (name, color, marker) in FAMILIES.items():
    pts = [(r[2], r[3], r[0]) for r in ROWS if r[4] == fam]
    if not pts:
        continue
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    axL.scatter(xs, ys, c=color, marker=marker, s=130, edgecolors="white",
                linewidths=1.0, zorder=3, label=name)

# 点ラベル
for exp, label, cv, lb, fam in ROWS:
    color = FAMILIES[fam][1]
    dy = 0.13 if lb >= cv else -0.20
    axL.annotate(exp, (cv, lb), xytext=(cv + 0.08, lb + dy),
                 fontsize=8, color=color, zorder=4)

# 特別ケース: LB-only 参照線
for label, lb, fam, note in SPECIAL:
    color = FAMILIES[fam][1]
    axL.axhline(lb, color=color, ls=":", lw=1.3, alpha=0.7, zorder=2)
    axL.text(lo + 0.1, lb + 0.06, f"{label}  LB={lb}  ({note})",
             fontsize=8, color=color, va="bottom")

# ---- 競合手法が密集する左下を拡大するインセット --------------------------
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
zlo_x, zhi_x, zlo_y, zhi_y = 8.2, 11.3, 8.6, 10.3
axin = axL.inset_axes([0.50, 0.06, 0.47, 0.45])
axin.plot([lo, hi], [lo, hi], color="k", ls="--", lw=1, alpha=0.6)
for fam, (name, color, marker) in FAMILIES.items():
    pts = [(r[2], r[3]) for r in ROWS if r[4] == fam]
    if not pts:
        continue
    axin.scatter([p[0] for p in pts], [p[1] for p in pts], c=color,
                 marker=marker, s=110, edgecolors="white", linewidths=1.0, zorder=3)
for exp, label, cv, lb, fam in ROWS:
    if zlo_x <= cv <= zhi_x and zlo_y <= lb <= zhi_y:
        axin.annotate(exp, (cv, lb), xytext=(cv + 0.04, lb + 0.05),
                      fontsize=8, color=FAMILIES[fam][1], zorder=4)
axin.set_xlim(zlo_x, zhi_x); axin.set_ylim(zlo_y, zhi_y)
axin.grid(alpha=0.25); axin.tick_params(labelsize=7)
axin.set_title("競合域 拡大", fontsize=8.5)
mark_inset(axL, axin, loc1=2, loc2=3, fc="none", ec="0.5", lw=0.8)

axL.set_xlim(lo, hi); axL.set_ylim(lo, hi)
axL.set_xlabel("ローカル CV (773坑井 pooled RMSE)", fontsize=11)
axL.set_ylabel("public LB (≈52坑井 pooled RMSE)", fontsize=11)
axL.set_title("CV ↔ LB 散布図  (y=x に近いほど転移が素直)", fontsize=12, weight="bold")
axL.grid(alpha=0.25)
axL.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

# ===== 右: LB−CV ギャップ棒 ================================================
rows_sorted = sorted(ROWS, key=lambda r: (r[3] - r[2]))
labels = [f"{r[0]} {r[1]}" for r in rows_sorted]
gaps = [r[3] - r[2] for r in rows_sorted]
colors = [FAMILIES[r[4]][1] for r in rows_sorted]
ypos = np.arange(len(rows_sorted))

axR.barh(ypos, gaps, color=colors, edgecolor="white", height=0.7)
axR.axvline(0, color="k", lw=1)
for y, g in zip(ypos, gaps):
    axR.text(g + (0.08 if g >= 0 else -0.08), y, f"{g:+.2f}",
             va="center", ha="left" if g >= 0 else "right", fontsize=8)
axR.set_yticks(ypos)
axR.set_yticklabels(labels, fontsize=8)
axR.set_xlabel("LB − CV  (負=LBが良い/CV悲観, 正=LBが悪い/CV楽観)", fontsize=11)
axR.set_title("LB − CV ギャップ  (手法ファミリ別)", fontsize=12, weight="bold")
axR.set_xlim(-2.6, 2.9)
axR.grid(axis="x", alpha=0.25)

fig.suptitle("ROGII Wellbore: ローカル CV ↔ public LB の関係  (同系統=同色)",
             fontsize=14, weight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/docs/cv_lb_relationship.png"
fig.savefig(out, dpi=140, bbox_inches="tight")
print("saved:", out)

# ---- 相関の数値も出す -----------------------------------------------------
cv = np.array([r[2] for r in ROWS]); lb = np.array([r[3] for r in ROWS])
print(f"全{len(ROWS)}点 corr(CV,LB) = {np.corrcoef(cv, lb)[0,1]:.3f}")
# offset を除いた(CV悲観方向で揃う)群
mask = np.array([r[4] != "offset" for r in ROWS])
print(f"offset除く{mask.sum()}点 corr = {np.corrcoef(cv[mask], lb[mask])[0,1]:.3f}")
for fam in FAMILIES:
    g = [r[3]-r[2] for r in ROWS if r[4]==fam]
    if g:
        print(f"  {fam:9s} n={len(g)} 平均LB−CV={np.mean(g):+.2f}")
