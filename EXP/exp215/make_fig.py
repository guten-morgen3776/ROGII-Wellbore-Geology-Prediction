"""exp215: fable1 改善案の潜在力アセスメント図(知見ベース、学習は回さない)。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (ラベル, 潜在力スコア0-3, 判定色, 補足)
items = [
    ("BN→GroupNorm/LayerNorm",            2.2, "go",   "train/eval統計mismatch実在"),
    ("GR振幅/offset 拡張",                 2.0, "go",   "scale不変を強制=物理整合・脱相関安全"),
    ("増分にも損失(hybrid)",              1.4, "mid",  "drift直撃だが脱相関を潰す両刃"),
    ("容量 mid_ch 16→32",                 1.3, "mid",  "純GRは容量感度(exp206)/epochで大半回収"),
    ("warmup / ReLU→GELU",                1.0, "mid",  "ほぼ無料だが決定打でない"),
    ("xattn 位置エンコ / FiLM",           1.0, "mid",  "GRマッチ天井13に衝突"),
    ("ボトルネック self-attn",            0.7, "low",  "誤差=nugget offset≠大域shape"),
    ("TTA / 多シード",                    0.6, "low",  "cumsum方向構造でreversal不可"),
    ("Huber 損失",                        0.4, "neg",  "pooled RMSEはtail支配=metric逆行"),
    ("双方向cumsum / 複数アンカー",        0.4, "neg",  "遠端に既知アンカー無=過少決定悪化"),
]
# 既に決着済み(別バンド)
done = [
    ("deep supervision (side損失)", "既に実装済 (warp_ds_loss=fuse+6side)"),
    ("EMA",                          "既にテスト済=非レバー (exp207/210)"),
]

cmap = {"go": "#2e7d32", "mid": "#f9a825", "low": "#ef6c00", "neg": "#c62828"}

fig, ax = plt.subplots(figsize=(12.5, 7.2))
labels = [x[0] for x in items][::-1]
scores = [x[1] for x in items][::-1]
colors = [cmap[x[2]] for x in items][::-1]
notes  = [x[3] for x in items][::-1]
y = range(len(labels))
ax.barh(list(y), scores, color=colors, edgecolor="black", linewidth=0.6, height=0.62, zorder=3)
for yi, s, n in zip(y, scores, notes):
    ax.text(s + 0.05, yi, n, va="center", ha="left", fontsize=9.3, color="#333")
ax.set_yticks(list(y))
ax.set_yticklabels(labels, fontsize=11)
ax.set_xlim(0, 3.35)
ax.set_xlabel("知見ベースの潜在力(0=見込み薄/負, 3=見込み大)", fontsize=11)
ax.set_title("exp215 — fable1 改善案の潜在力アセスメント(純GR WARP / exp204-207・学習は未実行)",
             fontsize=13, weight="bold")
ax.axvline(1.0, color="#999", ls=":", lw=1, zorder=1)
ax.axvline(2.0, color="#999", ls=":", lw=1, zorder=1)
ax.grid(axis="x", ls="--", alpha=0.35, zorder=0)

# 凡例
from matplotlib.patches import Patch
leg = [Patch(fc=cmap["go"], ec="k", label="GO寄り(試す価値)"),
       Patch(fc=cmap["mid"], ec="k", label="中(条件付き)"),
       Patch(fc=cmap["low"], ec="k", label="低"),
       Patch(fc=cmap["neg"], ec="k", label="負リスク(逆効果懸念)")]
ax.legend(handles=leg, loc="lower right", fontsize=9.5, framealpha=0.95)

# 既決着バンド(下部注記)
txt = "【既に決着済み=上乗せ余地なし】\n" + "\n".join(f"・{a} … {b}" for a, b in done)
ax.text(0.02, -0.155, txt, transform=ax.transAxes, fontsize=9.5,
        va="top", ha="left", color="#444",
        bbox=dict(boxstyle="round,pad=0.5", fc="#f0f0f0", ec="#bbb"))

fig.subplots_adjust(left=0.24, right=0.98, top=0.93, bottom=0.20)
fig.savefig(HERE / "fable1_assessment.png", dpi=130)
print("saved", HERE / "fable1_assessment.png")
