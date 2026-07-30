#!/usr/bin/env python3
"""exp279 図 — ブレンド仮説スイートの結果。

配色は検証済パレット(2a78d6/eb6834/1baf7a/eda100/e87ba4/4a3aa7、CVD 隣接 ΔE≥9.1 protan)。
カテゴリ色はカテゴリという実体に固定。
"""
from __future__ import annotations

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
INK, INK2, MUT = "#0b0b0b", "#52514e", "#8a8a85"
CAT = {"基準": MUT, "ファミリー拡張": "#2a78d6", "目的関数": "#e87ba4", "前処理": "#4a3aa7",
       "条件付け": "#eda100", "ロバスト化": "#1baf7a", "推定器": "#eb6834"}

hyp = json.load(open(ART / "hypotheses.json"))
sw = json.load(open(ART / "winsor_sweep.json"))
ch = json.load(open(ART / "champion.json"))


def cat_of(name):
    if name.startswith("基準"):
        return "基準"
    if name[0] in "AJ":
        return "ファミリー拡張"
    if name[0] == "B":
        return "目的関数"
    if name[0] == "C":
        return "前処理"
    if name[0] in "DEF" or name.startswith("I"):
        return "条件付け"
    if name[0] == "G":
        return "ロバスト化"
    return "推定器"


def tag(ax, s):
    ax.set_title(s, loc="left", fontsize=10.3, color=INK, pad=7, fontweight="bold")


fig, ax = plt.subplots(2, 3, figsize=(17.0, 9.6))

# (a) STEP1 仮説マップ
a = ax[0, 0]
items = sorted(hyp["cv"].items(), key=lambda kv: -kv[1])
names = [k for k, _ in items]
vals = [v for _, v in items]
cols = [CAT[cat_of(k)] for k in names]
yp = np.arange(len(names))
a.barh(yp, np.array(vals) - 6.55, left=6.55, color=cols, edgecolor="white", lw=0.8)
a.axvline(hyp["cv"]["基準: exp265 凸重み(凍結)"], color=MUT, lw=1.3, ls="--")
a.axvline(hyp["cv"]["基準: × 大域スケール c(exp277 A13)"], color=INK, lw=1.3, ls=":")
a.text(hyp["cv"]["基準: exp265 凸重み(凍結)"], len(names) - 0.2, " exp265", fontsize=7, color=INK2)
a.text(hyp["cv"]["基準: × 大域スケール c(exp277 A13)"], len(names) - 0.2, " 大域c", fontsize=7, color=INK2)
a.set_yticks(yp)
a.set_yticklabels([n.split(":")[0] if ":" in n else n for n in names], fontsize=6.6)
for i, v in enumerate(vals):
    a.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=6.2, color=INK2)
a.set_xlim(6.55, 7.08)
a.set_xlabel("honest CV (ft)  ←良い")
hs = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="white") for c in CAT.values()]
a.legend(hs, CAT.keys(), frameon=True, framealpha=0.95, edgecolor=MUT,
         facecolor="#fcfcfb", fontsize=6.4, loc="upper right", ncol=1)
tag(a, "(a) STEP1: 仮説マップ(観点別に色分け)")

# (b) τ sweep
a = ax[0, 1]
taus = [2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 30, 50]
tv = [sw["cv"][f"winsor±{t} ×c"] for t in taus]
a.plot(taus, tv, "-o", color="#1baf7a", lw=2, ms=5, label="固定 τ (ft)")
a.axhline(sw["cv"]["大域c(基準)"], color=INK, lw=1.2, ls=":")
a.annotate("大域c 6.7049(τ→∞ の極限)", (30, sw["cv"]["大域c(基準)"]), xytext=(0, 5),
           textcoords="offset points", fontsize=7.5, color=INK2)
i12 = taus.index(12)
a.annotate(f"τ*=12ft\n{tv[i12]:.4f}", (12, tv[i12]), xytext=(8, -26),
           textcoords="offset points", fontsize=8, color="#1baf7a", fontweight="bold",
           arrowprops=dict(arrowstyle="-", color="#1baf7a", lw=0.8))
a.set_xscale("log")
a.set_xticks([2, 3, 5, 8, 12, 20, 50]); a.set_xticklabels([2, 3, 5, 8, 12, 20, 50])
a.set_xlabel("winsor 幅 τ(median±τ にクリップ, log)")
a.set_ylabel("honest CV (ft)")
tag(a, "(b) STEP2: τ sweep — 内点最適 12ft")

# (c) 次数 probe
a = ax[0, 2]
degs = [1, 2, 3, 4, 5]
dv = [ch["cv"][f"w12 poly{d}"] for d in degs]
a.plot(degs, dv, "-o", color="#eda100", lw=2, ms=6)
for d, v in zip(degs, dv):
    a.text(d, v + 0.0015, f"{v:.4f}", ha="center", fontsize=7.5, color=INK2)
a.annotate("3次で底 → 4次・5次は改善せず\n(テール追い過学習ではない)", (3, dv[2]),
           xytext=(6, 26), textcoords="offset points", fontsize=8, color=INK,
           arrowprops=dict(arrowstyle="-", color=MUT, lw=0.8))
a.set_xticks(degs)
a.set_xlabel("奇関数基底の数(v, v|v|, v³, …)")
a.set_ylabel("honest CV (ft)")
tag(a, "(c) STEP3: 多項式は3次で止まる")

# (d) 再較正カーブ f(v)
a = ax[1, 0]
coef = ch["deploy"]["coef"]; scal = ch["deploy"]["scales"]
v = np.linspace(-80, 80, 401)
F = np.vstack([v * scal[0], v * np.abs(v) * scal[1], v ** 3 * scal[2]])
fv = np.array(coef) @ F
a.plot(v, v, color=MUT, lw=1.3, ls="--", label="恒等(exp265 のまま)")
a.plot(v, 1.0966 * v, color=INK, lw=1.3, ls=":", label="× 大域c 1.0966")
a.plot(v, fv, color="#eb6834", lw=2.4, label="採用: 奇3次多項式")
a.set_xlabel("winsor 後ブレンド v (ft)")
a.set_ylabel("出力 f(v) (ft)")
a.legend(frameon=False, fontsize=8, loc="upper left")
with np.errstate(divide="ignore", invalid="ignore"):
    ratio = np.where(np.abs(v) > 1e-9, fv / v, np.nan)
a2txt = f"実効倍率 f(v)/v:  v=±5→{np.interp(5,v,ratio):.2f}  ±20→{np.interp(20,v,ratio):.2f}  ±50→{np.interp(50,v,ratio):.2f}"
a.text(0.02, 0.02, a2txt, transform=a.transAxes, fontsize=7.5, color=INK2,
       bbox=dict(fc="#fcfcfb", ec=MUT, lw=0.7, boxstyle="round,pad=0.35"))
tag(a, "(d) 何をしているか — |v| が大きいほど強く伸ばす")

# (e) 難易度プロファイル
a = ax[1, 1]
prof_c = ch["quintile_vs_exp265"]
prof_s = sw["quintile_vs_exp265"]
series = [("大域c(基準)", prof_c["大域c(基準)"], INK, ":"),
          ("winsor±12 のみ(c=1)", prof_s["winsor±12(c=1)"], "#1baf7a", "-"),
          ("winsor±12 → 2次", prof_c["w12 poly2"], "#eda100", "-"),
          ("★κ=1.25 poly3(採用)", prof_c["κ=1.25 poly3"], "#eb6834", "-")]
qs = np.arange(5)
for nm, cells, col, ls in series:
    a.plot(qs, cells, marker="o", color=col, lw=2, ls=ls, ms=5, label=nm)
a.axhline(0, color=MUT, lw=1.2)
a.set_xticks(qs); a.set_xticklabels([f"Q{k+1}" for k in range(5)])
a.set_xlabel("井の難易度 5分位(Q1=易)")
a.set_ylabel("exp265 からの差 (ft)  ↓良い")
a.legend(frameon=False, fontsize=7.5, loc="lower left")
tag(a, "(e) 難易度プロファイル — 生c の Q1 損傷が半分以下に")

# (f) クリップ率(機序)
a = ax[1, 2]
ARMS = ["full249", "HMM", "WARP", "CNN-SDF"]
ACLR = {"full249": "#2a78d6", "HMM": "#eb6834", "WARP": "#1baf7a", "CNN-SDF": "#eda100"}
# sweep.log の Q別クリップ率(winsor_sweep 実行時の値をハードコードでなく再掲: json に無いため再計算はせず、S6 出力を転記)
clipq = {"full249": [1.8, 0.9, 1.7, 3.1, 4.8], "HMM": [8.1, 6.1, 9.4, 10.1, 14.2],
         "WARP": [6.0, 7.7, 8.3, 11.9, 21.5], "CNN-SDF": [4.2, 2.9, 3.7, 3.3, 9.3]}
x = np.arange(5)
for j, arm in enumerate(ARMS):
    a.bar(x + (j - 1.5) * 0.2, clipq[arm], 0.19, color=ACLR[arm], edgecolor="white",
          lw=0.8, label=arm)
a.set_xticks(x); a.set_xticklabels([f"Q{k+1}" for k in range(5)])
a.set_xlabel("井の難易度 5分位")
a.set_ylabel("クリップされた行の割合 (%)  (τ*=12ft)")
a.legend(frameon=False, fontsize=7.5, ncol=2)
a.text(0.02, 0.95, "切られるのは主に WARP / HMM(弱アームの暴れ)\n難井ほど多い(Q5 で WARP 21.5%)",
       transform=a.transAxes, va="top", fontsize=8, color=INK,
       bbox=dict(fc="#fcfcfb", ec=MUT, lw=0.7, boxstyle="round,pad=0.35"))
tag(a, "(f) 機序 — winsor は弱アームの単独暴走を刈る")

fig.suptitle("exp279  ブレンド方法の包括仮説スイート → 当たりは「winsor 集約 × 非線形 de-shrink」"
             "(honest 6.5775 = exp265 −0.231 / 大域c −0.127, P=0.99)",
             fontsize=12.3, fontweight="bold", x=0.006, ha="left", y=0.988)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(HERE / "exp279_fig1_blend_hypotheses.png", bbox_inches="tight")
plt.close(fig)
print("saved exp279_fig1_blend_hypotheses.png")
