#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
docs/cv_lb_scores.md の記録から ローカルCV(773井 pooled RMSE) ↔ public LB(≈52井) の
関係を可視化する。手法ファミリ別に色分けし、y=x(完全転移)線に対する LB−CV ギャップの
系統性(spatial=CV楽観で上側 / PF・WARP=favorable draw で下側 / stack・CNN=良転移)を示す。

出力: docs/cv_lb_relationship.png
(2026-07-11 更新: exp181/185/192/195/197/201/202/207/209/210/211/212/213/218 まで反映、
 純GR WARP を新ファミリとして追加。team public LB 最良は exp213 safe = 7.348)
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patheffects import withStroke

# ---- 日本語フォント(japanize_matplotlib が py3.12 で壊れているため ipaexg を直接登録) ----
FONT = "/Users/aokitenju/.pyenv/versions/3.12.8/lib/python3.12/site-packages/japanize_matplotlib/fonts/ipaexg.ttf"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

# ---- カラーパレット(Okabe-Ito 由来 + warp用の colorblind-safe な indigo) ----
C = {
    "flat":    "#444444",  # flat/幾何(坑井内完結)= 良転移アンカー
    "spatial": "#D55E00",  # spatial/UK offset = CV楽観(上側)
    "pf":      "#0072B2",  # PF(重テール)= favorable public draw(下側)
    "gbdt":    "#009E73",  # GBDT / stack / blend = 我々の本命
    "cnn":     "#CC79A7",  # U2Net(CNN)
    "warp":    "#785EF0",  # 純GR WARP(dTVT積分 NN)= 別クラス重テール
    "public":  "#E69F00",  # 公開NB系 / 外部参照
}
LABEL = {
    "flat":    "flat / 幾何 (坑井内完結)",
    "spatial": "spatial / UK offset (CV楽観)",
    "pf":      "PF (重テール)",
    "gbdt":    "GBDT / stack / blend",
    "cnn":     "U2Net (CNN)",
    "warp":    "純GR WARP",
    "public":  "公開NB系 / 外部参照",
}
ORDER = ["flat", "spatial", "pf", "gbdt", "cnn", "warp", "public"]

# ---- データ: (label, CV_773, LB_52, family) ----
# CV は clean(deployed)値を採用(exp059/075/094/152 は surface リーク訂正後の値)
# 出典: docs/cv_lb_scores.md(提出実測)
P = [
    # ---- flat / 幾何 ----
    ("exp001 flat",         15.9099, 15.883, "flat"),
    ("exp116 dip",          12.15,   11.989, "flat"),
    # ---- spatial / UK offset ----
    ("exp004 spatial K3",   12.2919, 14.419, "spatial"),
    ("exp021 UK",           10.8638, 12.197, "spatial"),
    ("exp024 UK+shrink",     9.875,  12.329, "spatial"),
    ("exp029 UK K4",        10.6414, 12.005, "spatial"),
    ("exp117 augUK",        10.6217, 11.523, "spatial"),
    ("exp161 grp+peer",     10.6217, 12.112, "spatial"),
    ("exp192 GATE1",        10.5661, 11.960, "spatial"),
    ("exp195 K16 spline",    9.7766, 10.793, "spatial"),
    ("exp197 UK+kappa",      9.4091, 11.367, "spatial"),
    ("exp197b UK+k195",      9.742,  11.094, "spatial"),
    # ---- PF(重テール)----
    ("exp011 PF",           11.0791,  9.15,  "pf"),
    ("exp012 PF+shrink",    10.5688,  8.942, "pf"),
    ("exp017 PF ramp",      10.4867,  8.986, "pf"),
    ("exp023 selPF",        10.3680,  8.777, "pf"),
    ("exp132 PF ramp",      10.784,   9.220, "pf"),
    ("exp133 selPF ramp",   10.055,   8.817, "pf"),
    ("exp149 kde PF",       10.6306,  8.993, "pf"),
    ("exp159 t8",           10.7259,  8.999, "pf"),
    ("exp159 3way",         10.736,   9.021, "pf"),
    ("exp160 numbaPF",      10.7248,  8.929, "pf"),
    ("exp166 t8",           10.6324,  9.245, "pf"),
    ("exp166 combined",     10.5195,  9.153, "pf"),
    ("exp166 kde",          10.6930,  8.867, "pf"),
    ("exp166 selector",     10.1683,  8.670, "pf"),
    ("exp181 GPU PF128",    10.8123,  9.018, "pf"),
    ("exp201 decorr PF",    10.5480,  8.604, "pf"),
    ("exp212 base+C PF",    10.293,   8.562, "pf"),
    # ---- GBDT / stack / blend(我々の本命)----
    ("exp019 PF+KNN",        9.5119,  9.559, "gbdt"),
    ("exp034 stack",         8.6175,  9.221, "gbdt"),
    ("exp041 gated",         8.396,   8.907, "gbdt"),
    ("exp059 blend",         8.354,   8.729, "gbdt"),
    ("exp075 HGB std",      10.4373,  9.971, "gbdt"),
    ("exp075 blend",         8.311,   8.640, "gbdt"),
    ("exp094 blend+proj",    8.236,   8.545, "gbdt"),
    ("exp119 augUK stack",   8.229,   8.399, "gbdt"),
    ("exp124 joint gate",    8.06,    8.831, "gbdt"),
    ("exp152 diversity",     8.07,    8.160, "gbdt"),
    ("exp168 gate3",        10.4641,  8.901, "gbdt"),
    ("exp168 gate2",        10.4618,  8.902, "gbdt"),
    ("exp169A K4",           8.344,   9.185, "gbdt"),
    ("exp169A aug",          8.329,   8.966, "gbdt"),
    ("exp169B rescue",      10.128,   8.892, "gbdt"),
    ("exp169C selPF+UK",     9.773,   8.593, "gbdt"),
    ("exp170 aug HGB",       8.4275,  8.853, "gbdt"),
    ("exp174 online",        8.4192,  8.831, "gbdt"),
    ("exp178 balanced",      8.078,   8.014, "gbdt"),
    ("exp178 public_max",    8.252,   8.050, "gbdt"),
    ("exp178 private_safe",  7.987,   8.342, "gbdt"),
    ("exp185 gbdt_noUK",     9.0401,  8.639, "gbdt"),
    ("exp202 exp195-HGB",    8.3540,  8.139, "gbdt"),
    ("exp209 balanced",      8.009,   7.773, "gbdt"),
    ("exp211 decorr BlendC", 9.5710,  8.271, "gbdt"),
    ("exp218 CB swap",       8.2251,  8.011, "gbdt"),
    ("exp213 safe",          7.640,   7.348, "gbdt"),
    ("exp213 private",       7.5717,  7.353, "gbdt"),
    # ---- U2Net (CNN) ----
    ("exp137 r31",           9.3045,  9.158, "cnn"),
    ("exp137 f56",           9.4695,  9.313, "cnn"),
    ("exp144 kitchen-sink",  8.5790, 11.673, "cnn"),
    ("exp176 r31 5段",       9.2589,  9.107, "cnn"),
    ("exp210 EMA",           9.2567,  9.139, "cnn"),
    ("exp210 raw bo50",      9.1905,  9.285, "cnn"),
    # ---- 純GR WARP ----
    ("exp207 WARP raw",     11.3089,  9.422, "warp"),
    ("exp207 WARP ema",     11.4567,  9.658, "warp"),
    # ---- 公開NB系 / 外部参照 ----
    ("公開NB dwt",          10.4046,  9.8,   "public"),
    ("exp007 cloudplane",    9.9754,  9.587, "public"),
    ("exp013 cb1",          10.1964, 10.084, "public"),
    ("lb7295 (他者)",        9.136,   7.295, "public"),
]

names = np.array([p[0] for p in P])
cv    = np.array([p[1] for p in P])
lb    = np.array([p[2] for p in P])
fam   = np.array([p[3] for p in P])
gap   = lb - cv

# ============================ 描画 ============================
fig = plt.figure(figsize=(17.5, 9.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.20,
                      left=0.055, right=0.985, top=0.90, bottom=0.095)
ax = fig.add_subplot(gs[0, 0])   # メイン散布図
axg = fig.add_subplot(gs[0, 1])  # ファミリ別 LB−CV ギャップ

# ---------- メイン散布図: CV vs LB ----------
lo, hi = 6.8, 16.6
# 領域シェーディング(上=CV楽観 / 下=favorable draw)
ax.fill_between([lo, hi], [lo, hi], [hi, hi], color="#D55E00", alpha=0.045, zorder=0)
ax.fill_between([lo, hi], [lo, lo], [lo, hi], color="#0072B2", alpha=0.045, zorder=0)
ax.plot([lo, hi], [lo, hi], ls="--", lw=1.6, color="#888888", zorder=1)
ax.text(6.98, 7.25, "LB = CV\n(完全転移)", color="#666666", fontsize=9.5,
        ha="left", va="bottom", style="italic", rotation=45, rotation_mode="anchor")
ax.text(13.5, 15.05, "LB > CV : CV楽観 (spatial / UK)", color="#B24700", fontsize=11,
        ha="center", va="center", rotation=45, rotation_mode="anchor", fontweight="bold")
ax.text(14.75, 13.55, "LB < CV : favorable draw / 良転移 (PF・WARP・強NB)", color="#005b8f",
        fontsize=11, ha="center", va="center", rotation=45, rotation_mode="anchor",
        fontweight="bold")

for f in ORDER:
    m = fam == f
    ax.scatter(cv[m], lb[m], s=95, c=C[f], edgecolors="white", linewidths=0.9,
               label=LABEL[f], zorder=4, alpha=0.95)

# 注釈するランドマーク点(メイン)
def annot(ax, label, dx, dy, ha="left", fs=9.2, col="#222222"):
    i = int(np.where(names == label)[0][0])
    ax.annotate(label.split(" ")[0], (cv[i], lb[i]),
                xytext=(cv[i] + dx, lb[i] + dy), ha=ha, fontsize=fs, color=col,
                path_effects=[withStroke(linewidth=2.4, foreground="white")],
                arrowprops=dict(arrowstyle="-", lw=0.8, color="#999999",
                                shrinkA=0, shrinkB=3), zorder=6)

annot(ax, "exp001 flat",        -0.15,  0.45, ha="right")
annot(ax, "exp004 spatial K3",   0.30,  0.35)
annot(ax, "exp029 UK K4",        0.35, -0.25)
annot(ax, "exp197 UK+kappa",    -0.35,  0.55, ha="right", col="#8a3b00")
annot(ax, "exp144 kitchen-sink", -0.35, 0.55, ha="right", col="#8a2f5e")
annot(ax, "exp011 PF",           0.35,  0.35)
annot(ax, "exp160 numbaPF",      0.45, -0.55)
annot(ax, "exp207 WARP raw",     0.35,  0.35, col="#4b2fb0")
annot(ax, "lb7295 (他者)",       0.40,  0.30, col="#a06a00")

# team 最良 exp213 を明示(bottom-left cluster を指す)
i213 = int(np.where(names == "exp213 safe")[0][0])
ax.annotate("exp213 safe = LB 7.348\n(team public LB 最良)", (cv[i213], lb[i213]),
            xytext=(8.9, 7.02), ha="left", fontsize=9.4, color="#00664d", fontweight="bold",
            path_effects=[withStroke(linewidth=2.6, foreground="white")],
            arrowprops=dict(arrowstyle="->", lw=1.1, color="#009E73",
                            shrinkA=0, shrinkB=4), zorder=7)

ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("ローカル CV  (773井 pooled RMSE, ft) →  低いほど良い", fontsize=11.5)
ax.set_ylabel("public LB  (≈52井 pooled RMSE, ft) →  低いほど良い", fontsize=11.5)
ax.grid(True, ls=":", lw=0.6, color="#cccccc", zorder=0)
ax.set_title("ローカル CV ↔ public LB の関係(手法ファミリ別)", fontsize=14, fontweight="bold", pad=10)
ax.legend(loc="upper left", fontsize=9.3, framealpha=0.92, edgecolor="#dddddd",
          bbox_to_anchor=(0.012, 0.988))

# ---------- インセット拡大: 我々のチャンピオン帯 CV∈[7.2,8.7](空きの右下象限に配置) ----------
axi = ax.inset_axes([0.55, 0.075, 0.42, 0.42])
zlo, zhi = 7.2, 8.7
axi.plot([zlo, zhi], [zlo, zhi], ls="--", lw=1.2, color="#888888", zorder=1)
axi.fill_between([zlo, zhi], [zlo, zhi], [zhi, zhi], color="#D55E00", alpha=0.05, zorder=0)
axi.fill_between([zlo, zhi], [zlo, zlo], [zlo, zhi], color="#0072B2", alpha=0.05, zorder=0)
for f in ORDER:
    m = (fam == f) & (cv >= zlo) & (cv <= zhi) & (lb >= zlo) & (lb <= zhi)
    axi.scatter(cv[m], lb[m], s=66, c=C[f], edgecolors="white", linewidths=0.8, zorder=4)
# インセット内ラベル(frontier の主要点のみ、exp213 は safe/private 近接ゆえ1つで代表)
zoff = {
    "exp213 safe":       (-0.03, -0.055, "right"),
    "exp209 balanced":   (0.045,  0.010, "left"),
    "exp218 CB swap":    (0.045, -0.055, "left"),
    "exp202 exp195-HGB": (0.045,  0.020, "left"),
    "exp178 balanced":   (-0.05,  0.055, "right"),
    "exp152 diversity":  (0.045,  0.045, "left"),
    "exp094 blend+proj": (0.040,  0.035, "left"),
    "exp119 augUK stack":(-0.05, -0.050, "right"),
    "exp075 blend":      (0.040,  0.035, "left"),
}
for lz, (dx, dy, ha) in zoff.items():
    i = int(np.where(names == lz)[0][0])
    axi.annotate(lz.split(" ")[0], (cv[i], lb[i]), xytext=(cv[i] + dx, lb[i] + dy),
                 ha=ha, fontsize=7.3, color="#1a1a1a",
                 path_effects=[withStroke(linewidth=2.0, foreground="white")], zorder=6)
axi.set_xlim(zlo, zhi); axi.set_ylim(zlo, zhi)
axi.set_title("拡大: チャンピオン帯 (CV 7.2–8.7)", fontsize=9, color="#444444")
axi.tick_params(labelsize=7.5)
axi.grid(True, ls=":", lw=0.5, color="#dddddd")
ax.indicate_inset_zoom(axi, edgecolor="#999999", alpha=0.7)

# ---------- 右パネル: ファミリ別 LB−CV ギャップ(dot plot) ----------
ypos = {f: i for i, f in enumerate(ORDER[::-1])}  # 上から flat..public
axg.axvline(0, color="#555555", lw=1.4, zorder=2)
axg.axvspan(0, 3.3, color="#D55E00", alpha=0.05, zorder=0)
axg.axvspan(-2.6, 0, color="#0072B2", alpha=0.05, zorder=0)
rng = np.random.default_rng(7)
for f in ORDER:
    m = fam == f
    y0 = ypos[f]
    jit = (rng.random(m.sum()) - 0.5) * 0.44
    axg.scatter(gap[m], np.full(m.sum(), y0) + jit, s=58, c=C[f],
                edgecolors="white", linewidths=0.8, zorder=4, alpha=0.95)
    mean = gap[m].mean()
    axg.plot([mean, mean], [y0 - 0.36, y0 + 0.36], color=C[f], lw=3.4, zorder=5,
             solid_capstyle="round")
    axg.annotate(f"平均 {mean:+.2f}", (mean, y0 + 0.42), ha="center", va="bottom",
                 fontsize=8.6, color=C[f], fontweight="bold",
                 path_effects=[withStroke(linewidth=2.2, foreground="white")])

# exp144(kitchen-sink 失敗)の外れ値を明示
i144 = int(np.where(names == "exp144 kitchen-sink")[0][0])
axg.annotate("exp144\n(kitchen-sink 失敗)", (gap[i144], ypos["cnn"]),
             xytext=(gap[i144] - 0.15, ypos["cnn"] - 0.60), ha="center", va="top",
             fontsize=8.0, color="#8a2f5e",
             path_effects=[withStroke(linewidth=2.2, foreground="white")],
             arrowprops=dict(arrowstyle="-", lw=0.8, color="#b06a8a"))
# exp197(UK+κ 最大ギャップ)を明示
i197 = int(np.where(names == "exp197 UK+kappa")[0][0])
axg.annotate("exp197\n(UK+κ 最大 gap +1.96)", (gap[i197], ypos["spatial"]),
             xytext=(gap[i197] + 0.05, ypos["spatial"] + 0.62), ha="center", va="bottom",
             fontsize=8.0, color="#8a3b00",
             path_effects=[withStroke(linewidth=2.2, foreground="white")],
             arrowprops=dict(arrowstyle="-", lw=0.8, color="#c88030"))

axg.set_yticks([ypos[f] for f in ORDER])
axg.set_yticklabels([LABEL[f] for f in ORDER], fontsize=10)
axg.set_ylim(-0.7, len(ORDER) - 0.3)
axg.set_xlim(-2.6, 3.3)
axg.set_xlabel("LB − CV  (ft)   ← LB<CV(下側)          LB>CV(上側) →", fontsize=11)
axg.set_title("ファミリ別 LB−CV ギャップ\n(ファミリが転移の符号を決める)",
              fontsize=13, fontweight="bold", pad=10)
axg.grid(True, axis="x", ls=":", lw=0.6, color="#cccccc", zorder=0)
axg.text(1.7, len(ORDER) - 0.50, "CV楽観", color="#B24700", fontsize=9.5,
         ha="center", fontweight="bold")
axg.text(-1.35, len(ORDER) - 0.50, "favorable draw / 良転移", color="#005b8f",
         fontsize=9.5, ha="center", fontweight="bold")

fig.suptitle("ROGII Wellbore — ローカル CV(773井) ↔ public LB(≈52井) 対応  "
             "[public LB は std≈1.6 のノイズ / 主指標は 773井 CV / team最良 exp213=LB7.348]",
             fontsize=12.5, y=0.975, color="#333333")

OUT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/docs/cv_lb_relationship.png"
fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
print("saved:", OUT)
print(f"n points = {len(P)}")
for f in ORDER:
    m = fam == f
    print(f"  {LABEL[f]:26s} n={m.sum():2d}  mean(LB-CV)={gap[m].mean():+.3f}")
