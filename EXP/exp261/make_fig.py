"""exp261: 全設定の結果を1枚にまとめる。★本 exp の主張は「効果の有無」でなく「分散の大きさ」。"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
           "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
        break

BASE = 11.30889892578125
RUNS = [("A1", "base\n(aug なし)", None), ("B1", "ruleA\n747カット", 747),
        ("B1B", "ruleB\n671", 671), ("B1C", "ruleC\n542", 542), ("B1D", "ruleD\n456", 456),
        ("B1n2", "n=2\n1509カット", 1509), ("B1n3", "n=3\n2266カット", 2266),
        ("B1n5", "n=5\n(3/5fold)", 3776)]


def load(tag):
    p = os.path.join(HERE, f"res_{tag}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


A = load("A1")
fa = {f: A["info"][f]["best_raw"] for f in map(str, range(5))}

labels, pooled, folds = [], [], []
for tag, lab, _ in RUNS:
    r = load(tag)
    if r is None:
        continue
    labels.append(lab)
    pooled.append(r["raw"]["cv"] if "raw" in r and "cv" in r["raw"] else np.nan)
    folds.append([r["info"][f]["best_raw"] - fa[f] if f in r["info"] else np.nan
                  for f in map(str, range(5))])
folds = np.array(folds, float)

fig, ax = plt.subplots(1, 2, figsize=(15, 6))

# 左: pooled OOF
x = np.arange(len(labels))
c = ["#444"] + ["#c0392b" if (p - BASE) > 0 else "#2980b9" for p in pooled[1:]]
ax[0].bar(x, pooled, color=c)
ax[0].axhline(BASE, color="k", ls="--", lw=1, label=f"base {BASE:.4f}")
for i, p in enumerate(pooled):
    if not np.isnan(p):
        ax[0].text(i, p + 0.03, f"{p:.3f}\n{p-BASE:+.3f}" if i else f"{p:.3f}",
                   ha="center", fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8)
ax[0].set_ylabel("pooled honest OOF (RAW) [ft]")
ax[0].set_ylim(11.0, max(np.nanmax(pooled) + 0.3, 13.2))
ax[0].set_title("exp261: prefix-cut 設定別の pooled OOF\n★base 完全再現(Δ=+0.0000)の上での clean A/B")
ax[0].legend(); ax[0].grid(axis="y", alpha=0.3)

# 右: fold 別 Δ（分散の可視化 = 本 exp の主張）
for i in range(1, len(labels)):
    ax[1].scatter([i] * 5, folds[i], s=60, alpha=0.75,
                  color=["#c0392b" if d > 0 else "#2980b9" for d in folds[i]])
    ax[1].scatter([i], [np.nanmean(folds[i])], s=160, marker="_", color="k", lw=2)
ax[1].axhline(0, color="k", lw=1)
ax[1].set_xticks(range(1, len(labels))); ax[1].set_xticklabels(labels[1:], fontsize=8)
ax[1].set_ylabel("fold別 bestRAW の base からの差 [ft]")
ax[1].set_title("★本 exp の結論: 効果より分散が大きい\n"
                "fold間 ±0.9 / 設定間 ±1.8 / 散発的に +3〜+7 の破綻")
ax[1].grid(axis="y", alpha=0.3)
ax[1].annotate("n=2 fold1: +6.70\n(散発的破綻)", xy=(5, min(6.7, ax[1].get_ylim()[1])),
               xytext=(4.2, 4.5), fontsize=8,
               arrowprops=dict(arrowstyle="->", color="#c0392b"))

fig.suptitle("exp261 — WARP への lateral prefix-cut augmentation: 一貫した利得なし", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "exp261_results.png"), dpi=130)
print("wrote exp261_results.png")

print(f"\n{'設定':12s} {'pooled':>9s} {'Δ':>9s} {'fold別Δ'}")
for i, lab in enumerate(labels):
    fl = " ".join(f"{d:+6.2f}" for d in folds[i]) if i else ""
    print(f"{lab.replace(chr(10),' '):12s} {pooled[i]:9.4f} "
          f"{pooled[i]-BASE:+9.4f} {fl}")
print(f"\n分散の実測: fold間 sd={np.nanstd(folds[1:]):.3f} / "
      f"設定間 sd(pooled)={np.nanstd(pooled[1:]):.3f} / 最大破綻={np.nanmax(folds):+.2f}")
