"""exp153 — 近似式/単純化の到達階層と『なぜ床で止まるか』の可視化。"""
import numpy as np, pandas as pd, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
try: import japanize_matplotlib  # noqa
except Exception: pass
sys.path.insert(0, "EXP/exp152"); import harness as H

D = H.load(); t = D["target"]; well = D["well"]
df = pd.DataFrame({"w": well, "t": t})
pm = df.groupby("w")["t"].transform("mean").values   # oracle level

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))

# (1) approximation hierarchy
labels = ["persistence\n(横引き)", "formation\n分類reframe", "exp116\nディップ式", "★新3項式\n+likpf level",
          "HGB\n(重GBDT)", "U2Net\n(重CNN)", "stack\n(重アンサンブル)", "oracle\nレベル+ディップ"]
cv =     [15.91,            15.88,             12.17,          11.935,
          10.41,           9.30,            8.23,                7.62]
kind =   ["clean","clean","clean","clean","heavy","heavy","heavy","oracle"]
cmap = {"clean":"#2ca02c", "heavy":"#d62728", "oracle":"#999"}
colors = [cmap[k] for k in kind]
bars = ax[0].bar(range(len(labels)), cv, color=colors)
ax[0].set_xticks(range(len(labels))); ax[0].set_xticklabels(labels, fontsize=8.5)
ax[0].set_ylabel("honest 773 CV (pooled TVT RMSE, ft)"); ax[0].set_ylim(6, 16.5)
for i, v in enumerate(cv): ax[0].text(i, v+0.12, f"{v:.2f}", ha="center", fontsize=8.5)
ax[0].axhspan(6, 12.17, color="#2ca02c", alpha=0.05)
ax[0].set_title("① 近似式/単純化の到達階層\n緑=clean式(転移~1:1) / 赤=重モデル(draw-luck) / 灰=oracle上界")
ax[0].grid(alpha=0.3, axis="y")
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color="#2ca02c",label="clean式 (LB-CV≈-0.16, 転移堅牢)"),
                      Patch(color="#d62728",label="重モデル (CV-LB gap/draw-luck)"),
                      Patch(color="#999",label="oracle上界")], fontsize=8, loc="upper right")

# (2) WHY it floors: level offset is pure-nugget + GR-invisible
L = (pm)                                       # per-well level (oracle) as proxy for the level component
# show variance split + the two killed channels
ax[1].axis("off")
txt = (
 "② なぜ床(~11.9)で止まるか — 支配誤差=井別レベルoffset L*\n\n"
 "誤差の分解 (exp116式 12.15²):\n"
 "   between(レベル)² 9.40²  +  within(形状)² 7.70²\n"
 "   = レベルが 68% を占める支配成分\n\n"
 "L* を消す2つの経路は両方 死んでいる(実測):\n\n"
 "  ① 空間補間(IDW/group/krige) → 不可\n"
 "     L* は空間 PURE NUGGET\n"
 "     最近傍 corr(L*) = −0.008 (ゼロ)\n"
 "     semivariogram は全PS距離帯でフラット\n\n"
 "  ② GRレベル登録(型井GR照合) → 不可\n"
 "     corr(GR-shift, L*) = 0.069 (≈ノイズ)\n"
 "     std一致(9.2≈9.1)だが方向は無相関\n"
 "     = exp073/090/151 GR過少決定の壁\n\n"
 "重モデルが床を越える唯一の手 = likpf\n"
 "  (128-seed PF GR照合のper-well level, corr 0.215)\n"
 "  → これを1項として入れると 12.15→11.94。\n"
 "  それ以上の clean covariate は存在しない\n"
 "  (corr≤0.07 = 88ft²のbetween分散の<0.25%しか消せない)。\n\n"
 "∴ 近似式の天井 ≈ 11.9。8へは『弱い直交信号の結合』\n"
 "  (=重モデル/アンサンブル)でしか到達できない。"
)
ax[1].text(0.02, 0.98, txt, va="top", ha="left", fontsize=10, family="monospace",
           bbox=dict(boxstyle="round", fc="#f6f6f6", ec="#ccc"))

plt.tight_layout()
out = "EXP/exp153/exp153_hierarchy.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
print("saved", out)
