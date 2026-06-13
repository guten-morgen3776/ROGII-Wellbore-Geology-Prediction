"""
exp053 — false-motion パターンの追加例(5枚)を false_pattern/ に生成。

fig3_false_motion.png と同じ3パネル構図(TVT/Z/GR)で、別の代表
wanderLO_unstable 井(真の移動はわずかなのに PF が大きな架空移動を捏造)を可視化。
多様性: 確信的に誤る型(低seed_std=seed一致だが全部誤り)〜発散型(高seed_std=seed拡散),
最大 z_range, 最小 真移動 など。

使い方: EXP/exp008/.venv/bin/python EXP/exp053/make_false_pattern.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_lowwander import pf_seeds   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "false_pattern")
os.makedirs(OUT, exist_ok=True)

# 代表 wanderLO_unstable 井(真移動小×PF大誤差×gain負)。型に多様性を持たせる。
WELLS = [
    ("b8c49c1a", "最悪(gain-23)・確信的に誤る型(seed一致でも全部架空)"),
    ("f40cd091", "発散型(seed_std大=seedが拡散)・z_range218ft"),
    ("43b06c70", "Z変動最大(z_range246ft)=偽動の注入源が顕著"),
    ("940e709a", "真移動ほぼ0(0.9ft)からPFが架空の山を作る"),
    ("d463e527", "中庸例(真2.1ft→PF20ft)"),
]


def plot_well(wid, note, idx):
    t = pf_seeds(wid)
    d, z, gr = t["dist"], t["z"], t["gr"]
    true, pers, mean, seeds = t["true"], t["pers"], t["mean"], t["preds"][:16]
    anchor = pers[0]
    disp = abs(true[-1] - anchor)
    rmse_pf = float(np.sqrt(np.mean((mean - true) ** 2)))
    rmse_pers = float(np.sqrt(np.mean((pers - true) ** 2)))
    seed_sd = float(np.mean(np.std(t["preds"], axis=0)))

    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.3, 1.3]})
    for k in range(len(seeds)):
        ax[0].plot(d, seeds[k] - anchor, color="gray", lw=0.5, alpha=0.35,
                   label="個々のseed予測" if k == 0 else None)
    ax[0].plot(d, true - anchor, color="k", lw=2.4, label=f"真のTVT(正味移動 {disp:.1f}ft)")
    ax[0].plot(d, pers - anchor, color="#31a354", lw=1.8, ls="--",
               label=f"persistence(≒真, rmse {rmse_pers:.1f})")
    ax[0].plot(d, mean - anchor, color="#de2d26", lw=2.0,
               label=f"PFアンサンブル予測(架空の動き, rmse {rmse_pf:.1f})")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("TVT − anchor [ft]"); ax[0].legend(fontsize=8, loc="best")
    ax[0].set_title(f"false-motion {idx}/5  (井 {wid}) — {note}\n"
                    f"真TVTは平坦(persistenceが正解)だが PF が架空の移動を捏造 "
                    f"[gain {rmse_pers - rmse_pf:+.1f}ft]")
    ax[1].plot(d, z - z[0], color="#3182bd", lw=1.0)
    ax[1].set_ylabel("Z − Z₀ [ft]")
    ax[1].set_title(f"Z(坑跡の縦変動, レンジ {np.ptp(z):.0f}ft): pos=TVT+Z → Z変動が偽の rate を注入", fontsize=9)
    ax[2].plot(d, gr, color="#756bb1", lw=0.6)
    ax[2].set_ylabel("GR [API]"); ax[2].set_xlabel("PSからのMD距離 [ft]")
    ax[2].set_title(f"水平GR(gs={t['gs']:.1f}=不適合大, seed_sd={seed_sd:.1f}): "
                    f"尤度が弱く架空の動きを補正できない", fontsize=9)
    fig.tight_layout()
    out = os.path.join(OUT, f"false_pattern_{idx}_{wid}.png")
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  {out}  (disp {disp:.1f}ft / rmse_pf {rmse_pf:.1f} / rmse_pers {rmse_pers:.1f})")


def main():
    print(f"generating {len(WELLS)} false-motion figures -> {OUT}")
    for i, (wid, note) in enumerate(WELLS, 1):
        try:
            plot_well(wid, note, i)
        except Exception as e:
            print(f"  {wid} FAILED: {e}")
    print("done")


if __name__ == "__main__":
    main()
