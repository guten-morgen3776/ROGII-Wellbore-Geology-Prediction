"""exp128 figure: 価値関数(選択)は参照精度で頭打ち / blend が既に oracle天井近傍。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401

OUT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp128")

# eval_select.py の pooled 値(再掲; eval_select 実行で更新)
POOLED = {
    "PF ensemble\n(現行arm)": 11.085, "closest_med\n(med選択)": 10.180,
    "soft_med": 10.114, "learned\nrank": 10.328, "closest_winner\n(blend選択)": 9.484,
    "soft_winner": 9.715, "ref med\n(uk,hgb)": 9.677, "ref winner\n(blend)": 8.056,
    "best-of-K\n(oracle天井)": 7.802,
}


def main():
    W = pd.read_csv(OUT / "select_well.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))

    # (a) pooled bars
    ax = axes[0]
    ks = list(POOLED); vs = [POOLED[k] for k in ks]
    cols = []
    for k in ks:
        if "oracle" in k: cols.append("#34a853")
        elif "blend" in k and "ref" in k: cols.append("#a142f4")
        elif "ref" in k: cols.append("#9aa0a6")
        elif "ensemble" in k: cols.append("#1a73e8")
        else: cols.append("#4285f4")
    ax.bar(range(len(ks)), vs, color=cols)
    ax.axhline(7.802, color="#34a853", ls=":", lw=1)
    ax.axhline(8.056, color="#a142f4", ls=":", lw=1)
    for i, v in enumerate(vs):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, fontsize=7.5, rotation=0)
    ax.set_ylabel("pooled RMSE [ft] (全773井, 3.78M点)"); ax.set_ylim(7, 11.5)
    ax.set_title("(a) どの実現可能な選択器も参照(灰/紫)に届かず、\n"
                 "blend(紫8.06)≈oracle天井(緑7.80)=path選択の余地は僅か", fontsize=10.5)

    # (b) selection caps at reference: closest_winner vs ref_winner per well
    ax = axes[1]
    ax.scatter(W.ref_win, W.cl_win, s=10, alpha=0.4, color="#a142f4")
    mx = np.percentile(np.r_[W.ref_win, W.cl_win], 99)
    ax.plot([0, mx], [0, mx], "k--", lw=1, label="y=x")
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("参照 blend の井別RMSE [ft]"); ax.set_ylabel("blend選択 PF候補の井別RMSE [ft]")
    ax.set_title("(b) 選択は参照を超えない: 点の大半が対角線の上\n"
                 "(closest_winner ≥ ref_winner)=選択は参照精度で頭打ち", fontsize=10.5)
    ax.legend(fontsize=9)

    # (c) stratified
    ax = axes[2]
    big = W[W.ens > 15]; good = W[W.ens <= 15]
    grp = ["ens", "bestK", "cl_med", "cl_win", "ref_med", "ref_win"]
    labs = ["PF\nens", "best\nofK", "cl\nmed", "cl\nwin", "ref\nmed", "ref\nwin"]
    xb = np.arange(len(grp)); ww = 0.38
    ax.bar(xb - ww/2, [big[g].mean() for g in grp], ww, color="#d93025", label=f"big-miss({len(big)})")
    ax.bar(xb + ww/2, [good[g].mean() for g in grp], ww, color="#1a73e8", label=f"good({len(good)})")
    ax.set_xticks(xb); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("mean per-well RMSE [ft]")
    ax.set_title("(c) big-missでは ref_med(uk,hgb)11.3が最良\n"
                 "(PF候補もbest-of-K14.7で劣る)/goodではPFが良い", fontsize=10.5)
    ax.legend(fontsize=9)

    fig.suptitle("FIG  exp128 — 「後から選ぶ」価値関数: 選択は参照精度で頭打ち、blend が既に天井近傍", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig1_value_function.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig done")


if __name__ == "__main__":
    main()
