#!/usr/bin/env python3
"""exp276 追試 — アンカーを特徴として使わない場合の ModelB(全て同一 geo fold の clean A/B)。"""
import numpy as np, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=fp).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
HERE=Path(__file__).resolve().parent

# 実測値(全て 773 honest OOF, geo_kmeans fold)
V=[("アンカー無し\n(290列)",6.8823,"#999999"),
   ("実値のみ除去\n(397列)",6.8169,"#7fa8d0"),
   ("★弱anchor exp249\n(411列)",6.7735,"#C0392B"),
   ("強anchor exp265\n(411列)",6.8867,"#55A868")]
LIN=6.8073   # geo線形ブレンド(exp275)
A249, A265 = 7.5221, 6.8087

fig,ax=plt.subplots(1,2,figsize=(15.5,5.6))
names=[v[0] for v in V]; vals=[v[1] for v in V]; cols=[v[2] for v in V]
b=ax[0].bar(names,vals,color=cols,alpha=.88)
for bar,v in zip(b,vals):
    ax[0].text(bar.get_x()+bar.get_width()/2,v+0.006,f"{v:.4f}",ha="center",fontsize=10.5)
ax[0].axhline(LIN,color="k",ls="--",lw=1.4,label=f"geo線形ブレンド {LIN:.4f}")
ax[0].axhline(A265,color="gray",ls=":",lw=1.2,label=f"exp265 anchor単体 {A265:.4f}")
ax[0].set_ylim(6.70,6.95); ax[0].set_ylabel("773 honest CV [ft] (geo fold)")
ax[0].set_title("★アンカーを特徴から抜くと悪化するが\n強anchor(exp265)は「無し」と同等(+0.004)",fontsize=12)
ax[0].legend(fontsize=9,loc="upper left")

ax[1].axis("off")
txt=("★ 実測(全て同一 geo fold・同一レシピの clean A/B)\n\n"
     "  アンカー無し          6.8823\n"
     "  + アンカー実値を戻す   6.8169   (−0.065)\n"
     "  + path提案も弱anchor化 6.7735   (−0.043)\n"
     "  ── 強anchor(exp265)版  6.8867   (+0.113 対 弱)\n\n"
     "★ 読み取れること\n\n"
     "① アンカーは効いている(合計 −0.109)。\n"
     "   GBDT は base249+アームから\n"
     "   ブレンドを完全には再構築できない。\n\n"
     "② だが★強アンカー(exp265, 単体6.81)は\n"
     "   「アンカー無し」と同等(6.887 vs 6.882)。\n"
     "   6.81 の強力な予測子を与えているのに\n"
     "   何も足していない = 木が階段近似する\n"
     "   コストが情報利得を food い潰している。\n\n"
     "③ ★効くのは「弱いアンカー + 足りないアーム」。\n"
     "   exp249(SDF抜き)+ SDF特徴 = 6.7735 が最良。\n"
     "   GBDT に混合比を決めさせる余地が要る。\n"
     "   完成品(exp265)を渡すと余地が無い。\n\n"
     "④ λ*<1 は全変種で継続(0.79/0.81/0.85)\n"
     "   = どれもまだ動きすぎ。")
txt=txt.replace("food い潰して","食い潰して")
ax[1].text(0.02,0.98,txt,va="top",ha="left",fontsize=10.5,
           bbox=dict(boxstyle="round",fc="#f5f5f5",ec="#ccc"))
plt.suptitle("exp276 追試 — ModelB からアンカーを抜くとどうなるか(geo fold, SDF特徴あり)",fontsize=13,y=1.02)
plt.tight_layout(); out=HERE/"exp276_anchor_ablation.png"
plt.savefig(out,dpi=130,bbox_inches="tight"); print(f"saved {out}")
