"""exp215: fable2(再提案)の潜在力アセスメント図(知見+実コード検証ベース、学習は回さない)。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (ラベル, スコア0-3, 色, 補足)
items = [
    ("(3) 損失 masked RMSE→MSE 化",     2.4, "go",  "★実コード確認: per-batch pooled sqrt=正しい指摘・ほぼ無料"),
    ("(1前) Precise BN 診断",           2.3, "go",  "再学習ゼロで pad汚染仮説を切り分け=優秀な安診断"),
    ("(7) アンカー距離の拡張",          2.1, "go",  "★97.9%井がcrop・実PSアンカーほぼ0%=train/infer不一致実在"),
    ("(2) GR振幅/offset 拡張",          1.9, "go",  "物理整合・脱相関安全(但し生GRから再計算が正)"),
    ("(1) BN→GN 本移行",                1.7, "mid", "診断陽性なら。GはmidCh細で過大注意・LR振り直し"),
    ("(5) blend-aware FT / NCL",        1.4, "mid", "新規・脱相関を直接最適化だが standalone悪化=最後に"),
    ("(6) 重み付き増分損失",            1.2, "mid", "flat罠回避の良改良だが増分大=断層で予測不能"),
    ("(4) 信頼度ヘッド→適応blend",       1.0, "redu","機序は真=我々の最良レバー だが本線で実装済(より強信号)"),
]
cmap = {"go": "#2e7d32", "mid": "#f9a825", "redu": "#6a1b9a", "neg": "#c62828"}

fig, ax = plt.subplots(figsize=(13.2, 6.4))
labels = [x[0] for x in items][::-1]
scores = [x[1] for x in items][::-1]
colors = [cmap[x[2]] for x in items][::-1]
notes  = [x[3] for x in items][::-1]
y = range(len(labels))
ax.barh(list(y), scores, color=colors, edgecolor="black", linewidth=0.6, height=0.6, zorder=3)
for yi, s, n in zip(y, scores, notes):
    ax.text(s + 0.05, yi, n, va="center", ha="left", fontsize=8.8, color="#333")
ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=10.5)
ax.set_xlim(0, 3.7)
ax.set_xlabel("知見+実コード検証ベースの潜在力(0=見込み薄/負, 3=見込み大)", fontsize=11)
ax.set_title("exp215 — fable2(再提案)の潜在力アセスメント(純GR WARP・学習は未実行)",
             fontsize=13, weight="bold")
ax.axvline(1.0, color="#999", ls=":", lw=1, zorder=1)
ax.axvline(2.0, color="#999", ls=":", lw=1, zorder=1)
ax.grid(axis="x", ls="--", alpha=0.35, zorder=0)

from matplotlib.patches import Patch
leg = [Patch(fc=cmap["go"], ec="k", label="GO寄り(試す価値)"),
       Patch(fc=cmap["mid"], ec="k", label="中(条件付き/後回し)"),
       Patch(fc=cmap["redu"], ec="k", label="機序は真だが本線で実装済=冗長")]
ax.legend(handles=leg, loc="lower right", fontsize=9.3, framealpha=0.95)

note = ("★実コード検証: ① masked_rmse は batch全8井を1つの sqrt にプール=per-batch RMSE → 高誤差batchの勾配が 1/RMSE で\n"
        "  縮小し pooled SSE と不整合 → (3) MSE化は正しい.  ② L_max=2560 だが n_eval 中央値4840・97.9%井がcrop,\n"
        "  crop時 anchor=true[s-1](擬似)で 実PSアンカー使用はほぼ0% → 学習=擬似アンカーから2560以下の短距離外挿 vs\n"
        "  推論=実PSから~4840+長距離外挿 の不一致 → (7) は少数長井でなく98%井の問題(README『長尺cumsum drift』に直結).")
ax.text(0.0, -0.30, note, transform=ax.transAxes, fontsize=8.4, va="top", ha="left",
        color="#333", bbox=dict(boxstyle="round,pad=0.5", fc="#eef4ee", ec="#9c9"))

fig.subplots_adjust(left=0.235, right=0.985, top=0.925, bottom=0.31)
fig.savefig(HERE / "fable2_assessment.png", dpi=130)
print("saved", HERE / "fable2_assessment.png")
