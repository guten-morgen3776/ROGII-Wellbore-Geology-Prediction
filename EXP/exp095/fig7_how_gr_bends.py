"""
exp095 追補3 — 「GRがどう軌道を曲げるか」を1ステップ機序+評価ゾーン全体で図示。

左: 1ステップの仕組み(本物の pf_core snap)。
   型井 GR-TVT 曲線・運動モデルが提案した粒子雲・観測GR(縦線)・
   運動提案(粒子の素平均TVT)→ GR重み付き平均TVT(=曲げた後)を重ねる。
右: 評価ゾーン全体(230eaaa3)。真値 / persistence / 運動only(GRなし,ドリフト) / フルPF(GRで追従)。
   運動onlyが離れていくのを GR が真値へ引き戻す=累積の「曲げ」。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp095/fig7_how_gr_bends.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
from matplotlib.patches import FancyArrowPatch

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "viz" / "PF_viz"))
sys.path.insert(0, str(ROOT / "EXP" / "exp095"))
import pf_core as pf  # noqa: E402
from verify_gr_off import run_pf  # noqa: E402

OUT = ROOT / "EXP" / "exp095"
WID = "230eaaa3"

C_TW = "#ff8c1a"; C_PART = "#1f77b4"; C_MOT = "#1f77b4"; C_PRED = "#e2231a"
C_TRUE = "#111111"; C_PERS = "#8a8a8a"; C_OBS = "#2ca02c"; C_EVAL = "#ffedd5"


def main():
    hw, tw = pf.load_well(WID, "train")
    res = pf.instrumented_pf(hw, tw, n_particles=600, seed=0)
    tw_tvt, tw_gr = res["tw_tvt"], res["tw_gr"]

    # --- 曲げが見えやすい snap(非resample, 重みが偏り, |重み平均−素平均|大)を選ぶ
    best = None
    for s in res["snaps"]:
        if s["resampled"]:
            continue
        w = s["weight"]; tp = s["tvt_particles"]
        if w.sum() <= 0:
            continue
        wn = w / w.sum()
        wm = float(np.dot(wn, tp))       # GR重み付き平均(曲げた後)
        um = float(np.mean(tp))          # 運動提案(素平均)
        neff = 1.0 / np.sum(wn ** 2)
        bend = abs(wm - um)
        if neff > 0.15 * len(w) and bend > (best["bend"] if best else 0.0):
            best = dict(snap=s, wm=wm, um=um, bend=bend, neff=neff)
    s = best["snap"]; wm = best["wm"]; um = best["um"]
    tp = s["tvt_particles"]; w = s["weight"]; wn = w / w.sum()
    y_obs = s["gr_obs"]; tvt_true = s["tvt_true"]

    fig, axs = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # ============ 左: 1ステップ機序 ============
    ax = axs[0]
    lo, hi = tp.min() - 12, tp.max() + 12
    msk = (tw_tvt >= lo) & (tw_tvt <= hi)
    ax.plot(tw_gr[msk], tw_tvt[msk], color=C_TW, lw=2.6, label="型井 GR-TVT 曲線 g(TVT)", zorder=2)
    # 粒子(期待GR=g(τ), τ)。重みで濃さ/大きさ
    eg = np.interp(tp, tw_tvt, tw_gr)
    a = 0.12 + 0.88 * (wn / wn.max())
    ax.scatter(eg, tp, s=8 + 120 * (wn / wn.max()), c=C_PART, alpha=a, edgecolors="none",
               label="運動が提案した粒子(濃=高GR尤度)", zorder=3)
    # 観測GR(縦線)
    ax.axvline(y_obs, color=C_OBS, lw=2.0, ls="-", label=f"観測GR y={y_obs:.0f}", zorder=1)
    # 運動提案 / GR補正後 / 真値(水平線)
    ax.axhline(um, color=C_MOT, lw=1.8, ls="--", label=f"運動の提案(素平均)={um:.1f}", zorder=4)
    ax.axhline(wm, color=C_PRED, lw=2.2, label=f"GR重み付き平均(曲げた後)={wm:.1f}", zorder=5)
    if tvt_true is not None:
        ax.axhline(tvt_true, color=C_TRUE, lw=1.6, ls=(0, (1, 1)), label=f"真値={tvt_true:.1f}", zorder=4)
    # 曲げの矢印
    xa = y_obs
    ax.add_patch(FancyArrowPatch((xa, um), (xa, wm), arrowstyle="-|>", mutation_scale=18,
                                 color=C_PRED, lw=2.4, zorder=6))
    ax.text(xa + (tw_gr[msk].max() - tw_gr[msk].min()) * 0.03, (um + wm) / 2,
            f"GRが {wm - um:+.1f}ft\n曲げる", color=C_PRED, fontweight="bold", va="center")
    ax.set_xlabel("GR [API]")
    ax.set_ylabel("TVT [ft]")
    ax.set_ylim(lo, hi)
    ax.set_title(f"GRの1ステップ補正(step {s['step']})\n運動が出した候補を観測GRに合うTVTへ引く", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(alpha=0.25)

    # ============ 右: 評価ゾーン全体 ============
    ax = axs[1]
    MD = hw["MD"].values.astype(float)
    ev = hw["TVT_input"].isna().values
    md_ps = MD[~ev][-1]
    last_tvt = float(hw["TVT_input"].dropna().iloc[-1])
    p_off, true = run_pf(hw, tw, use_gr=False, n_particles=600, seed=0)
    p_on, _ = run_pf(hw, tw, use_gr=True, n_particles=600, seed=0)
    emd = MD[ev]

    ax.axvspan(md_ps, MD.max(), color=C_EVAL, zorder=0, label="評価ゾーン")
    ax.plot(MD[~ev], hw["TVT"].values.astype(float)[~ev], color=C_TRUE, lw=1.8)
    ax.plot(emd, true, color=C_TRUE, lw=2.0, ls=(0, (1, 1)), label="真値TVT")
    ax.plot(emd, np.full_like(true, last_tvt), color=C_PERS, lw=1.8, label="persistence")
    ax.plot(emd, p_off, color=C_MOT, lw=2.0, label="運動only(GRなし)=ドリフト")
    ax.plot(emd, p_on, color=C_PRED, lw=2.2, label="フルPF(GRで追従)")
    # 何点か「曲げ」矢印(運動only→フルPF)
    for frac in [0.25, 0.5, 0.75]:
        j = int(len(emd) * frac)
        ax.add_patch(FancyArrowPatch((emd[j], p_off[j]), (emd[j], p_on[j]), arrowstyle="-|>",
                                     mutation_scale=12, color=C_PRED, lw=1.5, alpha=0.7, zorder=6))
    ax.set_ylim(min(true.min(), p_on.min()) - 20, max(true.max(), p_off.max()) + 20)
    ax.set_xlim(md_ps - 300, MD.max() + 30)
    ax.set_xlabel("MD [ft]")
    ax.set_ylabel("TVT [ft]")
    ax.set_title(f"{WID} 評価ゾーン: GRが運動onlyの線を真値へ引き戻す(累積の曲げ)", fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9, ncol=2)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / "fig7_how_gr_bends.png", dpi=140)
    plt.close(fig)
    print(f"snap step={s['step']} bend={best['bend']:.2f}ft neff={best['neff']:.0f}")
    print(f"right panel RMSE: motion_off={pf.rmse(p_off, true):.2f}  full_on={pf.rmse(p_on, true):.2f}")
    print("saved fig7")


if __name__ == "__main__":
    main()
