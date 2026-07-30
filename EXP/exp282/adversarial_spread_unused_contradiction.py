"""exp282 敵対的検証: 「spread+unused 同時削除の -0.0715 乖離は内部矛盾」への反証。

指摘: singles Δ(spread +0.0307 / unused +0.0357) の加法予測 +0.0664 に対し
      cell09_001001 は -0.0051。乖離 -0.0715 は物理的に成立しない交互作用。

反証: この乖離量は「base コーナーにおける spread×unused の4セル対比」そのもの。
      同じ対比を残り4グループの16通りの背景すべてで測ると -0.0716 〜 +0.0712、
      平均 -0.0026、sd 0.0356 で符号対称に散る。純ノイズモデル(セル単位 sd
      0.0182 の4セル対比 → sd = 2s = 0.0365)の予測と 2.4% 差で一致する。
      つまり「0.07 の交互作用」は base コーナー固有の矛盾ではなく、要因計画の
      全コーナーに存在するランダムな抽選ノイズ。
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf",
           "/Users/aokitenju/.cache/uv/archive-v0/*/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break

HERE = os.path.dirname(os.path.abspath(__file__))
G = ["g_warporig", "g_dup", "g_spread", "g_membpath", "g_smallclus", "g_unused"]
BASE = 6.773527056297426

m = pd.read_csv(os.path.join(HERE, "results_full.csv"))
m = m[~m.is_repeat].copy()
key = {tuple(r[G].astype(int)): r.rmse for _, r in m.iterrows()}

others = [g for g in G if g not in ("g_spread", "g_unused")]
oi = [G.index(g) for g in others]
si, ui = G.index("g_spread"), G.index("g_unused")
rows = []
for bg in itertools.product([0, 1], repeat=4):
    def R(s, u):
        v = [0] * 6
        for k, i in enumerate(oi):
            v[i] = bg[k]
        v[si], v[ui] = s, u
        return key[tuple(v)]
    gap = R(1, 0) + R(0, 1) - R(0, 0) - R(1, 1)   # 指摘者の「加法予測 - 実測」
    rows.append(("".join(map(str, bg)), gap))
r = pd.DataFrame(rows, columns=["bg", "gap"])

# 純ノイズ床(加法モデル残差)
X = np.column_stack([np.ones(len(m))] + [m[g].values for g in G])
beta, *_ = np.linalg.lstsq(X, m.rmse.values, rcond=None)
resid = m.rmse.values - X @ beta
s = resid.std(ddof=7)

fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

ax = axes[0]
col = ["#c0392b" if b == "0000" else "#7f8c8d" for b in r.bg]
ax.bar(range(16), r.gap.values, color=col)
ax.axhline(0, color="k", lw=.8)
ax.axhline(r.gap.mean(), color="#2980b9", ls="--", lw=1.4,
           label=f"16背景の平均 {r.gap.mean():+.4f}")
ax.axhspan(-2 * s, 2 * s, color="#2980b9", alpha=.12,
           label=f"純ノイズ ±1sd (=±2×{s:.4f})")
ax.set_xticks(range(16))
ax.set_xticklabels(r.bg, rotation=90, fontsize=7.5)
ax.set_xlabel("他4グループの背景 (warporig,dup,membpath,smallclus)")
ax.set_ylabel("加法予測 − 実測 [ft]")
ax.set_title("指摘の『-0.0715 乖離』は base コーナー(赤)限定でない\n"
             "同じ対比が全16背景で ±0.07 に符号対称で散る", fontsize=11, weight="bold")
ax.legend(fontsize=8.5)
ax.grid(alpha=.25, axis="y")
ax.annotate(f"base コーナー\n{r.gap.iloc[0]:+.4f}", (0, r.gap.iloc[0]),
            textcoords="offset points", xytext=(14, 6), fontsize=8.5, color="#c0392b")
j = int(r.gap.values.argmin())
ax.annotate(f"ほぼ鏡像\n{r.gap.iloc[j]:+.4f}", (j, r.gap.iloc[j]),
            textcoords="offset points", xytext=(-8, -30), fontsize=8.5)

ax = axes[1]
obs = r.gap.std(ddof=1)
pred = 2 * s
ax.bar([0, 1], [pred, obs], color=["#2980b9", "#c0392b"], width=.55)
for i, v in enumerate([pred, obs]):
    ax.text(i, v + .0008, f"{v:.4f}", ha="center", fontsize=11, weight="bold")
ax.set_xticks([0, 1])
ax.set_xticklabels(["純ノイズ予測\n(交互作用ゼロ)\nsd = 2×セルsd", "実測\n16対比の sd"])
ax.set_ylabel("4セル対比の標準偏差 [ft]")
ax.set_title(f"『0.07の交互作用』は交互作用ゼロの予測と一致\n一致率 {obs / pred:.1%} → 実体のある交互作用は無い",
             fontsize=11, weight="bold")
ax.grid(alpha=.25, axis="y")
ax.set_ylim(0, .045)

ax = axes[2]
sd1 = np.sqrt(2) * s
pts = [("spread単独\n+0.0307", 0.030727436411961406, "#7f8c8d"),
       ("unused単独\n+0.0357", 0.03574270850679362, "#7f8c8d"),
       ("cell09 両方\n-0.0051", -0.0050897015725626105, "#c0392b"),
       ("cell63 全139列\n+0.0087", 0.008698, "#27ae60")]
ax.axhspan(-sd1, sd1, color="#2980b9", alpha=.14, label=f"単一Δの純ノイズ ±1sd (±{sd1:.4f})")
ax.axhspan(-2 * sd1, 2 * sd1, color="#2980b9", alpha=.07, label="±2sd")
ax.axhline(0, color="k", lw=.8)
for i, (lab, v, c) in enumerate(pts):
    ax.scatter([i], [v], s=170, color=c, zorder=5, edgecolor="k", lw=.7)
    ax.text(i, v + .0035, f"{v / sd1:+.2f}sd", ha="center", fontsize=9.5, weight="bold")
ax.set_xticks(range(4))
ax.set_xticklabels([p[0] for p in pts], fontsize=9)
ax.set_ylabel("baseline からの Δ RMSE [ft]")
ax.set_title("singles も cell09 も cell63 も 全て ±1.4sd 以内\n"
             "= どれも情報損失でなく抽選ノイズの1ドロー", fontsize=11, weight="bold")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=.25, axis="y")
ax.set_ylim(-.06, .06)

fig.suptitle("exp282 敵対的検証: 「spread×unused の内部矛盾」は矛盾でなく要因計画の抽選ノイズ "
             "→ 結論(剪定は無料/Δはノイズ)を覆さない", fontsize=13, weight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(HERE, "adversarial_spread_unused_contradiction.png")
fig.savefig(out, dpi=140)
print("saved", out)
print(r.to_string(index=False))
print(f"cell sd={s:.5f} pred contrast sd={pred:.5f} obs={obs:.5f} ratio={obs/pred:.3f}")
