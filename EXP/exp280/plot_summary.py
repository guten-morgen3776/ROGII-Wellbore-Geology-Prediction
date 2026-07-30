#!/usr/bin/env python3
"""exp280 — AutoGluon(411特徴の天井測定)の結果サマリ図。全て同一 geo_kmeans fold・773 honest OOF。"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
G = json.load(open(HERE / "runs" / "main_grp_s4" / "result.json"))
N = json.load(open(HERE / "runs" / "main_s4" / "result.json"))

g_pool, n_pool = G["pooled_rmse"], N["pooled_rmse"]
g_fold = [x["rmse"] for x in G["per_fold"]]
n_fold = [x["rmse"] for x in N["per_fold"]]
l_fold = [x["lgbm_ref"] for x in G["per_fold"]]
LGBM, LIN, ANC, V4 = 6.7735, 6.8073, 6.8087, 7.4242

# 各 fold のアンサンブル重み(ログから)
W = [
    {"XGBoost": .333, "NeuralNetTorch": .333, "CatBoost": .167, "LightGBMLarge": .125, "LightGBMXT": .042},
    {"LightGBMLarge": .333, "NeuralNetTorch": .333, "LightGBMXT": .222, "CatBoost": .111},
    {"NeuralNetTorch": .412, "LightGBMLarge": .294, "CatBoost": .235, "LightGBMXT": .059},
    {"LightGBM": .375, "LightGBMXT": .208, "NeuralNetTorch": .208, "CatBoost": .125, "LightGBMLarge": .083},
    {"LightGBMLarge": .381, "NeuralNetTorch": .286, "CatBoost": .19, "LightGBM": .048, "LightGBMXT": .048, "XGBoost": .048},
]
MODELS = ["NeuralNetTorch", "LightGBMLarge", "CatBoost", "LightGBMXT", "LightGBM", "XGBoost"]
MC = {"NeuralNetTorch": "#C0392B", "LightGBMLarge": "#4C72B0", "CatBoost": "#55A868",
      "LightGBMXT": "#8172B2", "LightGBM": "#CCB974", "XGBoost": "#64B5CD"}

fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.36, wspace=0.26)

# ── (1) pooled 比較 ──────────────────────────────────────────────
ax = fig.add_subplot(gs[0, 0])
rows = [("geo_v4", V4, "#bbb"), ("exp265\nanchor", ANC, "#aaa"),
        ("geo線形\nブレンド", LIN, "#999"), ("LGBM\ngeo_v5na", LGBM, "#4C72B0"),
        ("AG\nbag無し", n_pool, "#8172B2"), ("★AG\n井grp bag", g_pool, "#C0392B")]
b = ax.bar([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows], alpha=.9)
for bar, r in zip(b, rows):
    ax.text(bar.get_x() + bar.get_width() / 2, r[1] + 0.012, f"{r[1]:.4f}", ha="center", fontsize=10)
ax.axhline(LGBM, color="#4C72B0", ls="--", lw=1.2)
ax.set_ylim(6.4, 7.55); ax.set_ylabel("773 honest OOF pooled RMSE [ft]")
ax.set_title("★AutoGluon(井グループbag)= 6.6678\n(stride3/stack1 では 6.6496, LB 5.945)", fontsize=12.5)
ax.tick_params(axis="x", labelsize=9.5)

# ── (2) fold 別 AG vs LGBM ────────────────────────────────────────
ax = fig.add_subplot(gs[0, 1])
x = np.arange(5); w = 0.38
ax.bar(x - w/2, l_fold, w, color="#4C72B0", alpha=.85, label="LGBM geo_v5na")
ax.bar(x + w/2, g_fold, w, color="#C0392B", alpha=.85, label="AG 井グループbag")
for i in range(5):
    d = g_fold[i] - l_fold[i]
    ax.text(i, max(l_fold[i], g_fold[i]) + 0.09, f"{d:+.3f}", ha="center", fontsize=9.5,
            color="#C0392B", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"fold{i}" for i in range(5)])
ax.set_ylabel("fold別 val RMSE [ft]"); ax.set_ylim(5.0, 8.0)
ax.set_title("★全5foldで符号が揃って改善(5/5)\nしかも学習は stride=4(1/4行)のハンディ付き", fontsize=12.5)
ax.legend(fontsize=9)

# ── (3) bagging の効き(fold0 の3条件)─────────────────────────────
ax = fig.add_subplot(gs[0, 2])
abl = [("bagging無し\n(tuning_data)", n_fold[0], "#8172B2"),
       ("井grp bag\nGBM1種/s8", 7.3924, "#E8A33D"),
       ("井grp bag\n全モデル/s4", g_fold[0], "#C0392B")]
b = ax.bar([a[0] for a in abl], [a[1] for a in abl], color=[a[2] for a in abl], alpha=.9)
for bar, a_ in zip(b, abl):
    ax.text(bar.get_x() + bar.get_width()/2, a_[1] + 0.012, f"{a_[1]:.4f}", ha="center", fontsize=10)
ax.axhline(l_fold[0], color="#4C72B0", ls="--", lw=1.3, label=f"LGBM fold0 {l_fold[0]:.4f}")
ax.set_ylim(7.2, 7.62); ax.set_ylabel("fold0 val RMSE [ft]")
ax.set_title("★効いたのは「井グループbagging」\n無し 7.539 → 有り 7.366(−0.174)", fontsize=12.5)
ax.legend(fontsize=9); ax.tick_params(axis="x", labelsize=9.5)

# ── (4) アンサンブル構成 ──────────────────────────────────────────
ax = fig.add_subplot(gs[1, 0])
bottom = np.zeros(5)
for m in MODELS:
    v = np.array([W[i].get(m, 0.0) for i in range(5)])
    ax.bar(np.arange(5), v, bottom=bottom, color=MC[m], label=m, alpha=.9)
    bottom += v
ax.set_xticks(np.arange(5)); ax.set_xticklabels([f"fold{i}" for i in range(5)])
ax.set_ylabel("WeightedEnsemble の重み")
mean_nn = np.mean([W[i].get("NeuralNetTorch", 0) for i in range(5)])
ax.set_title(f"★NeuralNetTorch が全foldで主力(平均 {mean_nn:.2f})\n単体は GBDT に劣るのに脱相関で効いている", fontsize=12.5)
ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10))

# ── (5) 内部OOF vs 外側(リーク診断)────────────────────────────────
ax = fig.add_subplot(gs[1, 1])
inner = [x["inner_oof_rmse"] for x in G["per_fold"]]
ax.plot(np.arange(5), inner, "o-", color="#55A868", lw=2, ms=8, label="内部OOF(井グループbag)")
ax.plot(np.arange(5), g_fold, "s-", color="#C0392B", lw=2, ms=8, label="外側val(honest)")
ax.set_xticks(np.arange(5)); ax.set_xticklabels([f"fold{i}" for i in range(5)])
ax.set_ylabel("RMSE [ft]"); ax.set_ylim(5.0, 7.8)
ax.set_title("リーク診断: 内部OOF(6.53-6.89)は外側と同帯\n井グループ化で内部が楽観化していない", fontsize=12.5)
ax.legend(fontsize=9); ax.grid(alpha=.3)

# ── (6) まとめ ────────────────────────────────────────────────────
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
txt = (
    "★ 設計の核心(リーク回避)\n\n"
    "  TVT は井内ほぼ一定 → 行ランダム分割は壊滅的リーク。\n"
    "  AutoGluon 1.5.0 の groups は **TabularPredictor の\n"
    "  コンストラクタ引数**(fit ではない)。指定すると\n"
    "  splitter が LeaveOneGroupOut になる。\n"
    "  → inner_fold = 残り4つの geo fold id を渡し、\n"
    "     内側 bagging も井単位・地理クラスタ単位にした。\n"
    "  実行時 assert: k_fold=4 / features=411 /\n"
    "                groups列が特徴に非混入。\n\n"
    "★ 結果\n\n"
    "  AG(井グループbag)  6.6678\n"
    "  LGBM geo_v5na      6.7735   (−0.106, 5/5 fold)\n"
    "  AG bagging無し     6.7696   (LGBM と同着)\n"
    "  geo線形ブレンド     6.8073   (−0.140)\n\n"
    "★ LB 実測(2026-07-26)\n\n"
    "  AG(stride3/stack1) CV 6.6496 → LB 5.945\n"
    "  LGBM geo_v5na      CV 6.7735 → LB 5.939\n"
    "  → CV −0.124 が LB +0.006 = 実質 tie\n"
    "     **転移率 −4.8%(ほぼゼロ)**\n\n"
    "  機序: AG の利得は「モデルクラスの多様化」で\n"
    "  あって「新しい脱相関軸」ではない。アーム・\n"
    "  anchor・特徴が同一なら最終段だけ強くしても\n"
    "  public には乗らない。\n\n"
    "★ 限界: これは凍結 AG 設定下の値=天井の下界。\n"
    "  ※別 fold の値(exp279 6.5775 等)とは比較不可。"
)
ax.text(0.01, 0.99, txt, va="top", ha="left", fontsize=10.2,
        bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#ccc"))

plt.suptitle("exp280 — geo_v5na の411特徴に AutoGluon をかけて「特徴セットの天井」を測る"
             "(全て同一 geo_kmeans fold・773 honest OOF・drift 空間 pooled RMSE)",
             fontsize=13.5, y=0.975)
out = HERE / "exp280_summary.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"saved {out}")
