"""
exp036b 検証まとめ図: なぜ GR系列(符号修正/テンプレートマッチ)で残差を削れないか。
左 = 一次近似(符号修正の前提)の符号一致率が |e| で崩壊、かつ誤差質量(SSE)はその崩壊帯に集中。
右 = realizable RMSE の梯子(全て honest 773full / leak-free, オラクルのみリーク上限)。
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: F401
import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"


def smooth(x, w):
    if w <= 1 or len(x) < w:
        return x.copy()
    return np.convolve(x, np.ones(w) / w, mode="same")


def main():
    z = np.load(HERE / "exp036b_implied.npz", allow_pickle=True)
    e = z["e"]; lin2 = z["lin2"]
    bounds = [(str(w), int(a), int(b)) for w, a, b in z["bounds"]]

    abs_e = np.abs(e)
    # 一次近似: dy_true = typGR(TVT_true) - typGR(lin2_abs), dy_hat = slope·e。符号一致を |e| 帯で。
    dy_true = np.full(len(e), np.nan)
    dy_hat = np.full(len(e), np.nan)
    for wid, a, b in bounds:
        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv").sort_values("TVT")
        ev = hw["TVT_input"].isna().values
        last_known = float(hw["TVT_input"].values[~ev][-1])
        tw_tvt = tw["TVT"].values.astype(float)
        g = tw["GR"].values.astype(float)
        g = np.where(np.isfinite(g), g, np.nanmean(g))
        slope_curve = np.gradient(smooth(g, 7), tw_tvt)
        lin2_abs = last_known + lin2[a:b]
        tvt_true = lin2_abs + e[a:b]
        dy_true[a:b] = np.interp(tvt_true, tw_tvt, g) - np.interp(lin2_abs, tw_tvt, g)
        dy_hat[a:b] = np.interp(lin2_abs, tw_tvt, slope_curve) * e[a:b]

    bands = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)]
    labels = ["<1", "1-2", "2-4", "4-8", ">8"]
    agree, sse_share, pt_share = [], [], []
    tot_sse = float(np.sum(e ** 2))
    for lo, hi in bands:
        m = (abs_e >= lo) & (abs_e < hi) & np.isfinite(dy_true) & np.isfinite(dy_hat)
        sa = float(np.mean(np.sign(dy_true[m]) == np.sign(dy_hat[m]))) if m.sum() else np.nan
        agree.append(sa * 100)
        mm = (abs_e >= lo) & (abs_e < hi)
        sse_share.append(float(np.sum(e[mm] ** 2)) / tot_sse * 100)
        pt_share.append(float(np.mean(mm)) * 100)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(labels))
    ax[0].bar(x - 0.2, agree, 0.4, color="C0", label="符号一致率(一次近似)")
    ax[0].axhline(50, color="r", ls="--", lw=1, label="コイントス 50%")
    ax2 = ax[0].twinx()
    ax2.bar(x + 0.2, sse_share, 0.4, color="C1", alpha=0.8, label="SSE(誤差質量)シェア")
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels)
    ax[0].set_xlabel("残差の大きさ |e_lin2| (ft)")
    ax[0].set_ylabel("符号一致率 (%)"); ax2.set_ylabel("SSE シェア (%)")
    ax[0].set_ylim(40, 75); ax2.set_ylim(0, 90)
    ax[0].set_title("符号修正が効くのは |e|<2ft のみ=SSEの0.5%\n誤差質量85%は |e|>8ft=コイントス帯")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    for i, (g_, s_) in enumerate(zip(agree, sse_share)):
        ax[0].text(i - 0.2, g_ + 0.5, f"{g_:.0f}", ha="center", fontsize=8)
        ax2.text(i + 0.2, s_ + 1, f"{s_:.0f}%", ha="center", fontsize=8, color="C1")

    # 右: realizable RMSE 梯子
    ladder = [
        ("flat persistence", 15.91, "gray"),
        ("lin2 残差(基準)", 8.5676, "C0"),
        ("exp035 ゲート(−0.20)", 8.42, "k"),
        ("+GR点単位(床)", 8.49, "C2"),
        ("+符号修正", 8.493, "C2"),
        ("+テンプレートマッチ", 8.552, "C3"),
        ("オラクル±40ft(リーク上限)", 8.071, "C4"),
    ]
    names = [n for n, _, _ in ladder][::-1]
    vals = [v for _, v, _ in ladder][::-1]
    cols = [c for _, _, c in ladder][::-1]
    yy = np.arange(len(names))
    ax[1].barh(yy, vals, color=cols, alpha=0.85)
    ax[1].set_yticks(yy); ax[1].set_yticklabels(names, fontsize=9)
    ax[1].axvline(8.5676, color="C0", ls=":", lw=1)
    ax[1].set_xlim(7.5, 16)
    ax[1].set_xlabel("pooled 残差 RMSE (低いほど良い)")
    ax[1].set_title("realizable RMSE 梯子(全 honest 773full)\nGR系の leak-free 上積みは床 8.49 止まり")
    for i, v in enumerate(vals):
        ax[1].text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig_F_why_nogo.png", dpi=120)
    print("[saved] fig_F_why_nogo.png")
    print("sign-agree by |e|:", [f"{l}:{a:.0f}%" for l, a in zip(labels, agree)])
    print("SSE share by |e|:", [f"{l}:{s:.0f}%" for l, s in zip(labels, sse_share)])
    print("pt share by |e|:", [f"{l}:{p:.0f}%" for l, p in zip(labels, pt_share)])


if __name__ == "__main__":
    main()
