#!/usr/bin/env python3
"""exp276 追補 — なぜ ModelB(GBDT)が線形アンカーを下回るのかの機序図。"""
import numpy as np, sys, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=fp).get_name(); break
plt.rcParams["axes.unicode_minus"]=False
HERE=Path(__file__).resolve().parent; REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/"EXP/exp242"))
from correlate import load_arms, rmse
well,target,_=load_arms()
anchor=np.load(HERE/"artifacts/anchors/exp265_oof.npy").astype(np.float64)
a249=np.load(HERE/"artifacts/anchors/exp249_oof.npy").astype(np.float64)
V={v:np.load(HERE/f"artifacts/modelb/{v}/oof.npy").astype(np.float64) for v in ["geo_v5base","geo_v5","geo_v5na"]}
def ls(p):
    w=pd.DataFrame({"w":well,"p":p,"t":target}); m=w.groupby("w",sort=False)[["p","t"]].transform("mean")
    return rmse(m["p"],m["t"]), rmse(w["p"]-m["p"],w["t"]-m["t"])

fig,ax=plt.subplots(1,3,figsize=(17.5,5.4))
# (1) level²/swing² 分解: どこで損しているか
rows=[("anchor\nexp265(線形)",anchor),("geo_v5base\n(GBDT)",V["geo_v5base"]),("geo_v5\n(GBDT)",V["geo_v5"])]
lv=[ls(p)[0]**2 for _,p in rows]; sw=[ls(p)[1]**2 for _,p in rows]
x=np.arange(len(rows))
ax[0].bar(x,lv,color="#984ea3",label="level²(井別オフセット)",alpha=.85)
ax[0].bar(x,sw,bottom=lv,color="#ff7f00",label="swing²(井内の形)",alpha=.85)
for i in range(len(rows)):
    ax[0].text(i,lv[i]/2,f"{lv[i]:.1f}",ha="center",va="center",color="white",fontsize=10)
    ax[0].text(i,lv[i]+sw[i]/2,f"{sw[i]:.1f}",ha="center",va="center",color="white",fontsize=10)
    ax[0].text(i,lv[i]+sw[i]+0.6,f"RMSE {np.sqrt(lv[i]+sw[i]):.3f}",ha="center",fontsize=9.5)
ax[0].set_xticks(x); ax[0].set_xticklabels([r[0] for r in rows]); ax[0].set_ylim(0,54)
ax[0].set_ylabel("RMSE² 分解"); ax[0].legend(fontsize=9,loc="lower right")
ax[0].set_title("★損は swing(井内の形)で出ている\nlevel は僅かに改善するが swing が +0.25 悪化",fontsize=12)

# (2) 収縮曲線
lams=np.arange(0,1.001,0.02)
for name,p,a,c in [("geo_v5base",V["geo_v5base"],anchor,"#4C72B0"),
                   ("geo_v5",V["geo_v5"],anchor,"#55A868"),
                   ("geo_v5na",V["geo_v5na"],a249,"#C0392B")]:
    ys=[rmse(l*p+(1-l)*a,target) for l in lams]
    ax[1].plot(lams,ys,label=name,color=c,lw=2)
    j=int(np.argmin(ys)); ax[1].plot(lams[j],ys[j],"o",color=c,ms=9)
    ax[1].annotate(f"λ*={lams[j]:.2f}\n{ys[j]:.4f}",(lams[j],ys[j]),textcoords="offset points",
                   xytext=(0,-32),ha="center",fontsize=8.5,color=c)
ax[1].axhline(rmse(anchor,target),color="k",ls="--",lw=1.2,label=f"純anchor exp265 {rmse(anchor,target):.4f}")
ax[1].set_xlabel("λ  (λ·ModelB + (1−λ)·anchor)"); ax[1].set_ylabel("773 CV [ft]")
ax[1].set_title("★全variantで λ*<1 = ModelB は動きすぎ\n収縮すればアンカーを下回れる(=信号はある)",fontsize=12)
ax[1].legend(fontsize=8.5); ax[1].grid(alpha=.3)

# (3) 説明
ax[2].axis("off")
txt=("★ なぜ「最悪でも同点」にならないか\n\n"
     "① ModelB は残差学習ではない\n"
     "   target = drift そのもの(anchor を引いていない)。\n"
     "   「anchor をコピー」は既定解でなく、\n"
     "   GBDT がゼロから学習し直す必要がある。\n\n"
     "② 木は連続・線形な関数を再現できない\n"
     "   anchor は滑らかな実数特徴(±数十ft)。\n"
     "   GBDT は階段関数で近似するので\n"
     "   井内に段差ジッタが入る → swing +0.25 悪化。\n"
     "   (level は段差と相性が良く僅かに改善)\n\n"
     "③ 実効 N は 773井(380万行ではない)\n"
     "   行は井内で強相関。~400特徴を 773井で\n"
     "   fit → 高次元ノイズを拾う。\n"
     "   アンカーから RMS 2.8ft も動いてしまう。\n\n"
     "→ 分散の増分 > バイアスの減少。だから悪化する。")
ax[2].text(0.02,0.98,txt,va="top",ha="left",fontsize=10.5,
           bbox=dict(boxstyle="round",fc="#f5f5f5",ec="#ccc"))
plt.suptitle("exp276 追補 — GBDT スタックが線形ブレンドを下回る機序",fontsize=13,y=1.02)
plt.tight_layout(); out=HERE/"exp276_why_worse.png"
plt.savefig(out,dpi=130,bbox_inches="tight"); print(f"saved {out}")
