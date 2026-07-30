#!/usr/bin/env python3
"""exp277 STEP4 — 図。3枚(アーム別プロファイル / regime / 天井と回収)。

配色は固定順(アームという実体に紐付ける。順位で色を変えない):
  full249=青 / HMM=橙 / WARP=アクア / CNN-SDF=黄。
  検証済(CVD 隣接 ΔE 9.1 protan / 22.9 normal, validate_palette.js)。
発散ヒートマップは 2色+中央グレー(レインボー禁止)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = HERE / "artifacts"

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    from matplotlib import font_manager as fm
    for p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
              "/Library/Fonts/ipaexg.ttf"]:
        if Path(p).exists():
            fm.fontManager.addfont(p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
            break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 130,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8a85", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "text.color": "#0b0b0b", "font.size": 9})

ARMS = ["full249", "hmm", "warp", "sdf"]
LBL = {"full249": "full249", "hmm": "HMM", "warp": "WARP", "sdf": "CNN-SDF"}
CLR = {"full249": "#2a78d6", "hmm": "#eb6834", "warp": "#1baf7a", "sdf": "#eda100"}
INK, INK2, MUT = "#0b0b0b", "#52514e", "#8a8a85"
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#e8e8e6", "#eb6834"])

# 図での共変量の読み(左が leak-free / 右が oracle=正解TVT由来)
JA = {
    "or_drift_range": "TVT変位の幅 [or]", "or_persist_rmse": "井の難易度 [or]",
    "or_drift_absmax": "TVT変位の最大 [or]", "or_drift_std": "TVT変位のばらつき [or]",
    "or_monotone_frac": "片方向に流れる割合 [or]", "or_fault_throw_max": "断層 throw 最大 [or]",
    "or_has_fault_eval": "評価ゾーンに断層 [or]", "or_fault_steps_eval": "断層ステップ数 [or]",
    "lf_arm_disagree": "アーム間の不一致", "lf_arm_spread_level": "アーム間レベル差",
    "lf_arm_spread_shape": "アーム間の形の差", "lf_eval_len": "評価ゾーン長",
    "lf_lat_len": "水平ラテラル長", "lf_gr_std_eval": "GR のばらつき",
    "lf_dogleg_mean": "曲がり(dogleg)", "lf_y": "座標 Y", "lf_x": "座標 X",
    "lf_dzdmd_std": "dZ/dMD のばらつき", "lf_gr_miss_eval": "GR 欠損率(評価域)",
}

tab = pd.read_csv(ART / "well_table.csv")
an = json.load(open(ART / "analysis.json"))
lv = json.load(open(ART / "lever.json"))
band = pd.read_csv(ART / "band_table.csv")
cor = pd.read_csv(ART / "cov_correlation.csv")
cnt = tab["n_eval"].to_numpy(np.float64)
N = cnt.sum()
W = len(tab)


def tag(ax, s):
    ax.set_title(s, loc="left", fontsize=10.5, color=INK, pad=8, fontweight="bold")


# ==================================================================== 図1
fig, ax = plt.subplots(2, 2, figsize=(13.2, 8.6))

# (a) 井別 RMSE の CDF
a = ax[0, 0]
# 曲線が中央付近で密集するため、直接ラベルは「中央値マーカー + 値つき凡例」で与える
hs = []
for arm in ARMS:
    v = np.sort(tab[f"{arm}_rmse"].to_numpy())
    cdf = np.arange(1, W + 1) / W * 100
    ln, = a.plot(v, cdf, color=CLR[arm], lw=2,
                 label=f"{LBL[arm]}   中央 {np.median(v):.2f}ft")
    a.plot([np.median(v)], [50], "o", color=CLR[arm], ms=7, mec="white", mew=1.4, zorder=5)
    hs.append(ln)
a.axhline(50, color=MUT, lw=0.8, ls=":")
a.set_xlim(0, 30); a.set_ylim(0, 104)
a.set_xlabel("井別 RMSE (ft)"); a.set_ylabel("累積 井割合 (%)")
a.legend(handles=hs, frameon=False, fontsize=8.5, loc="lower right",
         title="●=中央値", title_fontsize=8)
tag(a, "(a) 井別 RMSE の分布 — 左ほど良い")

# (b) SSE ローレンツ(悪い井から累積)
a = ax[0, 1]
x = np.arange(1, W + 1) / W * 100
for arm in ARMS:
    s = np.sort(tab[f"{arm}_sse"].to_numpy())[::-1]
    a.plot(x, np.cumsum(s) / s.sum() * 100, color=CLR[arm], lw=2, label=LBL[arm])
a.axvline(5, color=MUT, lw=1, ls="--")
a.annotate("最悪 5% の井", (5, 12), xytext=(9, 8), textcoords="offset points",
           color=INK2, fontsize=8)
for k, arm in enumerate(sorted(ARMS, key=lambda x: -an["A1"][x]["sse_share"]["5"])):
    v = an["A1"][arm]["sse_share"]["5"] * 100
    a.annotate(f"{LBL[arm]} {v:.0f}%", (5, v), color=CLR[arm], fontsize=8,
               fontweight="bold", xytext=(11, 14 - 11 * k), textcoords="offset points",
               arrowprops=dict(arrowstyle="-", color=CLR[arm], lw=0.7, shrinkA=0, shrinkB=1))
a.set_xlim(0, 40); a.set_ylim(0, 100)
a.set_xlabel("悪い順に並べた井の割合 (%)"); a.set_ylabel("総 SSE に占める累積割合 (%)")
tag(a, "(b) 誤差の集中 — 上ほど少数の破綻井に依存")

# (c) 勝ち井シェアと「勝ちの価値」
a = ax[1, 0]
xp = np.arange(4)
wn = [an["A2"]["win_wells"][LBL[x]] / W * 100 for x in ARMS]
wv = [an["A2"]["win_value_share"][LBL[x]] * 100 for x in ARMS]
a.bar(xp - 0.19, wn, 0.36, color=[CLR[x] for x in ARMS], edgecolor="white", lw=1.2)
a.bar(xp + 0.19, wv, 0.36, color=[CLR[x] for x in ARMS], edgecolor="white", lw=1.2,
      alpha=0.45, hatch="///")
for i in range(4):
    a.text(xp[i] - 0.19, wn[i] + 0.8, f"{wn[i]:.0f}%", ha="center", fontsize=8, color=INK2)
    a.text(xp[i] + 0.19, wv[i] + 0.8, f"{wv[i]:.0f}%", ha="center", fontsize=8, color=INK2)
a.set_xticks(xp); a.set_xticklabels([LBL[x] for x in ARMS])
a.set_ylabel("割合 (%)")
a.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=MUT, ec="white"),
                  plt.Rectangle((0, 0), 1, 1, fc=MUT, ec="white", alpha=0.45, hatch="///")],
         labels=["その井で最良だった井の割合", "2位比 SSE 削減の取り分"],
         frameon=False, fontsize=8, loc="upper left")
tag(a, "(c) どのアームが「その井で最良」か")

# (d) 総当たり勝率
a = ax[1, 1]
M = np.full((4, 4), np.nan)
for i, p in enumerate(ARMS):
    for j, q in enumerate(ARMS):
        if i != j:
            M[i, j] = an["A2"]["head_to_head"][f"{p}>{q}"] * 100
im = a.imshow(M, cmap=DIV, vmin=20, vmax=80)
for i in range(4):
    for j in range(4):
        a.text(j, i, "—" if i == j else f"{M[i,j]:.0f}%", ha="center", va="center",
               fontsize=9.5, color=INK, fontweight="bold" if i != j else "normal")
a.set_xticks(range(4)); a.set_xticklabels([LBL[x] for x in ARMS])
a.set_yticks(range(4)); a.set_yticklabels([LBL[x] for x in ARMS])
a.set_xlabel("相手"); a.set_ylabel("自分"); a.grid(False)
plt.colorbar(im, ax=a, fraction=0.04, pad=0.03, label="行が列に勝った井の割合 (%)")
tag(a, "(d) 総当たり — 50% が互角")

fig.suptitle("exp277 図1  4アームの井別プロファイル(773井 honest OOF / geo_kmeans fold)",
             fontsize=12.5, fontweight="bold", x=0.008, ha="left", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(HERE / "exp277_fig1_arm_profiles.png", bbox_inches="tight")
plt.close(fig)

# ==================================================================== 図2
fig, ax = plt.subplots(2, 2, figsize=(13.2, 9.0))

# (a) 相対優位の相関ヒートマップ
a = ax[0, 0]
top = cor.head(12)
M = np.array([[top[f"rel_{arm}"].to_numpy()[i] for arm in ARMS] for i in range(len(top))])
im = a.imshow(M, cmap=DIV, vmin=-0.25, vmax=0.25, aspect="auto")
for i in range(len(top)):
    for j in range(4):
        a.text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center", fontsize=8,
               color=INK if abs(M[i, j]) < 0.18 else "white")
a.set_xticks(range(4)); a.set_xticklabels([LBL[x] for x in ARMS], fontsize=8.5)
a.set_yticks(range(len(top)))
a.set_yticklabels([JA.get(c, c) for c in top["cov"]], fontsize=7.5)
a.grid(False)
plt.colorbar(im, ax=a, fraction=0.04, pad=0.03, label="Spearman(共変量, 相対RMSE)")
tag(a, "(a) 相対優位の軸 — 青=その井で相対的に強い")

# (b) 難易度(persistence RMSE)5分位ごとの相対優位
a = ax[0, 1]
qb = pd.qcut(tab["or_persist_rmse"], 5, labels=False)
xs = np.arange(5)
for arm in ARMS:
    v = [np.sqrt((tab[f"{arm}_sse"][qb == k].sum()) / cnt[qb == k].sum()) for k in range(5)]
    base = [np.sqrt(np.mean([np.sqrt(tab[f"{b}_sse"][qb == k].sum() / cnt[qb == k].sum()) ** 2
                             for b in ARMS])) for k in range(5)]
    a.plot(xs, np.array(v) - np.array(base), "-o", color=CLR[arm], lw=2, ms=6, label=LBL[arm])
a.axhline(0, color=MUT, lw=1)
a.set_xticks(xs)
a.set_xticklabels([f"Q{k+1}\n{tab['or_persist_rmse'][qb==k].median():.0f}ft" for k in range(5)],
                  fontsize=8)
a.set_xlabel("井の難易度(persistence RMSE の5分位。右ほど大きく動く井)")
a.set_ylabel("4アーム平均からの差 (ft)  ↓良い")
a.legend(frameon=False, fontsize=8, ncol=2)
tag(a, "(b) ★難易度が上がるほど HMM が相対的に伸び、WARP は落ちる")

# (c) PS からの距離プロファイル
a = ax[1, 0]
b = band[band["lo"] >= 0].copy()
xc = [(b["lo"].iloc[i] + (b["lo"].iloc[i + 1] if i + 1 < len(b) else 6000)) / 2
      for i in range(len(b))]
a.plot(xc, b["persist"], color=MUT, lw=1.6, ls="--", label="persistence")
for arm in ARMS:
    a.plot(xc, b[arm], "-o", color=CLR[arm], lw=2, ms=5, label=LBL[arm])
a.set_xscale("log"); a.set_xlabel("PS からの距離 (ft, log)"); a.set_ylabel("RMSE (ft)")
a.legend(frameon=False, fontsize=8, ncol=2)
tag(a, "(c) 誤差の育ち方 — PS 直近100ftのみ HMM 最良、以降は full249/SDF")

# (d) 距離バンド別の最適重み(全データ。honest 検証は A10b)
a = ax[1, 1]
bw = np.load(ART / "band_weights.npy")
DB = [0, 50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 2750, 3500, 4500, 6000, 8000]
xm = [(DB[i] + DB[i + 1]) / 2 for i in range(len(bw))]
bot = np.zeros(len(bw))
for j, arm in enumerate(ARMS):
    a.fill_between(xm, bot, bot + bw[:, j], color=CLR[arm], lw=1.2, ec="white",
                   label=LBL[arm], step="mid")
    bot = bot + bw[:, j]
a.set_xscale("log"); a.set_xlim(40, 8000); a.set_ylim(0, 1)
a.set_xlabel("PS からの距離 (ft, log)"); a.set_ylabel("最適重み(累積)")
a.legend(fontsize=8, ncol=4, loc="lower center", frameon=True, framealpha=0.95,
         edgecolor=MUT, facecolor="#fcfcfb")
sh = lv["A10b_shrink"]
a.text(0.02, 0.94, f"★この距離依存を honest CV で入れると悪化\n  "
                   f"exp265 固定 {sh['0.0']:.4f} → 全部入れ {sh['1.0']:.4f} (+{sh['1.0']-sh['0.0']:.4f})",
       transform=a.transAxes, fontsize=8, color=INK, va="top",
       bbox=dict(fc="#fcfcfb", ec=MUT, lw=0.8, boxstyle="round,pad=0.4"))
tag(a, "(d) 重みは距離で動くが、それは学習可能な信号でない")

fig.suptitle("exp277 図2  どういう井・どこで各アームが強いか(regime)",
             fontsize=12.5, fontweight="bold", x=0.008, ha="left", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(HERE / "exp277_fig2_regimes.png", bbox_inches="tight")
plt.close(fig)

# ==================================================================== 図3
fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.6))

# (a) 天井
a = ax[0, 0]
A7 = an["A7"]
names = ["exp265\n固定重み", "global\n最適線形", "oracle\n井別選択", "oracle\n井別重み"]
vals = [A7["cv_exp265"], A7["cv_global"], A7["cv_oracle_select"], A7["cv_oracle_perwell"]]
cols = [MUT, "#2a78d6", "#eda100", "#eb6834"]
a.bar(range(4), vals, 0.6, color=cols, edgecolor="white", lw=1.2)
for i, v in enumerate(vals):
    a.text(i, v + 0.08, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold", color=INK)
a.set_xticks(range(4)); a.set_xticklabels(names, fontsize=8)
a.set_ylabel("773井 CV (ft)"); a.set_ylim(0, 7.8)
a.set_xlim(-0.6, 4.3)
a.annotate("", xy=(3.62, A7["cv_oracle_perwell"]), xytext=(3.62, A7["cv_global"]),
           arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.2))
a.text(3.72, (A7["cv_global"] + A7["cv_oracle_perwell"]) / 2,
       f"余地\n{A7['headroom_perwell']:.2f}ft", fontsize=8, color=INK2, va="center")
tag(a, "(a) in-sample oracle の天井")

# (b) leak-free 回収
a = ax[0, 1]
A8 = an["A8"]
keys = [k for k in A8 if k != "exp265 固定重み(参考・fold非依存)"]
keys = sorted(keys, key=lambda k: A8[k])
y = np.arange(len(keys))
d = [A8[k] - an["A8_wall"] for k in keys]
a.barh(y, d, 0.62, color=["#1baf7a" if v < 0 else "#eb6834" for v in d],
       edgecolor="white", lw=1.1)
a.axvline(0, color=INK2, lw=1.2)
a.set_yticks(y); a.set_yticklabels([k.replace("(", "\n(") for k in keys], fontsize=7)
a.set_xlabel("壁(global 最適線形 honest)からの差 (ft)  ←良い")
for i, v in enumerate(d):
    a.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.3f}", va="center",
           ha="left" if v >= 0 else "right", fontsize=7.5, color=INK2)
a.set_xlim(-0.25, 1.85)
a.text(0.98, 0.06, f"oracle 余地 {an['A7']['headroom_perwell']:.2f}ft の\n回収率 = "
                   f"{an['A8_recovery_best']*100:.1f}%",
       transform=a.transAxes, ha="right", fontsize=8.5, color=INK, fontweight="bold",
       bbox=dict(fc="#fcfcfb", ec=MUT, lw=0.8, boxstyle="round,pad=0.4"))
tag(a, "(b) ★leak-free では1つも壁を割れない")

# (c) oracle 利得の内訳
a = ax[0, 2]
A11 = lv["A11"]
xs = np.arange(2)
a.bar(xs - 0.18, [A11["level_global"], A11["level_oracle"]], 0.34, color="#eb6834",
      edgecolor="white", lw=1.2, label="level(井別オフセット)")
a.bar(xs + 0.18, [A11["swing_global"], A11["swing_oracle"]], 0.34, color="#2a78d6",
      edgecolor="white", lw=1.2, label="swing(井内の形)")
for i, (l, s) in enumerate([(A11["level_global"], A11["swing_global"]),
                            (A11["level_oracle"], A11["swing_oracle"])]):
    a.text(i - 0.18, l + 0.06, f"{l:.2f}", ha="center", fontsize=8, color=INK2)
    a.text(i + 0.18, s + 0.06, f"{s:.2f}", ha="center", fontsize=8, color=INK2)
a.set_xticks(xs); a.set_xticklabels(["global 最適重み", "井別 oracle 重み"], fontsize=8.5)
a.set_ylabel("RMSE 成分 (ft)"); a.set_ylim(0, 6.9)
a.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
a.text(0.98, 0.97, f"oracle 利得の {A11['level_share_of_gain']*100:.0f}% は\nlevel の修正",
       transform=a.transAxes, ha="right", va="top", fontsize=9, color=INK,
       fontweight="bold")
tag(a, "(c) ルータが直すのは主に「井別オフセット」")

# (d) A12 井別 bias の予測可能性
a = ax[1, 0]
A12 = lv["A12"]
r0, ro = A12["cv_now"], A12["cv_oracle_debias"]
nm = [x["name"].replace(" × ", "\n×") for x in A12["results"]]
vv = [x["cv"] for x in A12["results"]]
a.barh(np.arange(len(vv)), [v - r0 for v in vv], 0.6,
       color=["#1baf7a" if v < r0 else "#eb6834" for v in vv], edgecolor="white", lw=1.1)
a.axvline(0, color=INK2, lw=1.2)
a.set_yticks(np.arange(len(vv))); a.set_yticklabels(nm, fontsize=7)
a.set_xlabel("exp265 ブレンドからの差 (ft)  ←良い")
a.text(0.97, 0.08, f"oracle: bias 完全除去なら {ro:.3f}\n(余地 {r0-ro:.2f}ft) → 回収 "
                   f"{A12['recovery']*100:.0f}%\ncorr(予測,実測)="
                   f"{A12['results'][0]['corr']:.3f}",
       transform=a.transAxes, ha="right", fontsize=8, color=INK,
       bbox=dict(fc="#fcfcfb", ec=MUT, lw=0.8, boxstyle="round,pad=0.4"))
tag(a, "(d) 井別オフセットは leak-free に読めない")

# (e) A10b shrink
a = ax[1, 1]
sh = lv["A10b_shrink"]
xs = sorted(float(k) for k in sh)
ys = [sh[f"{x}"] if f"{x}" in sh else sh[str(x)] for x in xs]
a.plot(xs, ys, "-o", color="#eb6834", lw=2, ms=7)
a.axhline(ys[0], color=MUT, lw=1, ls="--")
a.annotate("exp265 固定重み", (0.02, ys[0]), xytext=(4, 5), textcoords="offset points",
           fontsize=8, color=INK2)
for x, y in zip(xs, ys):
    a.text(x, y + 0.005, f"{y:.4f}", ha="center", fontsize=7.5, color=INK2)
a.set_xlabel("距離バンド別重みをどれだけ入れるか (shrink s)")
a.set_ylabel("honest CV (ft)")
tag(a, "(e) 距離依存ブレンドは単調に悪化 = NO-GO")

# (f) fold(地理)別の最適重み
a = ax[1, 2]
fw = lv["A10c_infold_weights"]
folds = sorted(fw, key=int)
xs = np.arange(len(folds))
bot = np.zeros(len(folds))
for arm in ARMS:
    v = np.array([fw[f][LBL[arm]] for f in folds])
    a.bar(xs, v, 0.6, bottom=bot, color=CLR[arm], edgecolor="white", lw=1.2, label=LBL[arm])
    for i, (vi, bi) in enumerate(zip(v, bot)):
        if vi > 0.05:
            a.text(xs[i], bi + vi / 2, f"{vi:.2f}", ha="center", va="center", fontsize=7.5,
                   color="white", fontweight="bold")
    bot = bot + v
a.set_xticks(xs); a.set_xticklabels([f"fold{f}" for f in folds], fontsize=8.5)
a.set_ylabel("その地理クラスタでの in-sample 最適重み"); a.set_ylim(0, 1)
a.legend(frameon=False, fontsize=7.5, ncol=4, loc="lower center")
a.text(0.5, 0.93, "HMM の重みは 0.00〜0.31 と地理で激変\n(= 単一の global 重みは地域の妥協)",
       transform=a.transAxes, ha="center", fontsize=8, color=INK, fontweight="bold")
tag(a, "(f) 重みは地理で不安定 — だが転移しない(A8)")

fig.suptitle("exp277 図3  天井はどこか、そしてそれは leak-free に取れるか",
             fontsize=12.5, fontweight="bold", x=0.006, ha="left", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(HERE / "exp277_fig3_ceiling.png", bbox_inches="tight")
plt.close(fig)

print("saved:", *[p.name for p in sorted(HERE.glob("exp277_fig*.png"))])
