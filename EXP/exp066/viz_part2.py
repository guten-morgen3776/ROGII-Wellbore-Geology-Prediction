"""
exp066 / Part2 可視化 — WHICH チャネル分解の図。

part2_channels.py を optimistic(全近傍)と conservative(同 typewell-group 除外)で2回回し、
npz を読んで「WHICH を各チャネルがどれだけ説明するか」を可視化する。

出力: fig_c1_which_explained.png / fig_c2_decomposition.png / metrics_which_summary.csv
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part2_channels as P2
from loader import load_cached

HERE = os.path.dirname(os.path.abspath(__file__))


def channel_stats(out):
    true = out["true"]; pers = out["pers"]; dt = true - pers; sd = np.std(dt)
    btw = out["between_w"]; wth = dt - btw
    rows = {}
    for ch in ["A", "B", "C", "D"]:
        dc = out[ch] - pers
        c = np.corrcoef(dc, dt)[0, 1]
        beta = np.cov(dc, dt)[0, 1] / (np.var(dc) + 1e-12)
        opt_rmse = float(np.sqrt(np.mean((dt - beta * dc) ** 2)))
        rows[ch] = dict(corr=c, R2=c * c, opt_rmse=opt_rmse,
                        corr_between=np.corrcoef(dc, btw)[0, 1],
                        corr_within=np.corrcoef(dc, wth)[0, 1])
    return rows, sd, np.std(btw), np.std(wth), float(np.sqrt(np.mean(dt ** 2)))


def main():
    wells = load_cached()
    print("running optimistic (all neighbors) ...")
    opt = P2.run(wells, KW=24)
    print("running conservative (exclude same typewell-group) ...")
    con = P2.run(wells, KW=24, exclude_group=True)
    so, sd, sb, sw, persr = channel_stats(opt)
    sc, *_ = channel_stats(con)

    labels = {"A": "幾何\n(近傍井 構造面)", "B": "typewell GR\n(近傍なし)",
              "C": "近傍 GR-TVT 関係\n(ユーザー仮説)", "D": "幾何+近傍GR"}
    order = ["A", "C", "B", "D"]

    # ── Fig C1: WHICH 説明率(R²)棒 + 最適RMSE ──
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(len(order)); wbar = 0.38
    r2o = [100 * so[c]["R2"] for c in order]; r2c = [100 * sc[c]["R2"] for c in order]
    ax[0].bar(x - wbar/2, r2o, wbar, color="#1f77b4", label="optimistic(全近傍=同フィールド可)")
    ax[0].bar(x + wbar/2, r2c, wbar, color="#9ecae1", label="conservative(同typewell-group除外)")
    for xi, v in zip(x - wbar/2, r2o):
        ax[0].text(xi, v + 0.4, f"{v:.0f}%", ha="center", fontsize=9)
    for xi, v in zip(x + wbar/2, r2c):
        ax[0].text(xi, v + 0.4, f"{v:.0f}%", ha="center", fontsize=9, color="#3182bd")
    ax[0].set_xticks(x); ax[0].set_xticklabels([labels[c] for c in order], fontsize=9)
    ax[0].set_ylabel("WHICH(ΔTVT)分散の説明率 R² [%]")
    ax[0].set_title("各チャネルが WHICH をどれだけ説明するか\n(相関ベース=較正非依存の上限)", fontsize=12)
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3, axis="y")

    rmo = [so[c]["opt_rmse"] for c in order]
    ax[1].axhline(persr, color="k", ls="--", lw=1.3, label=f"persistence {persr:.2f}")
    ax[1].bar(x, rmo, 0.5, color=["#2ca02c", "#d62728", "#d62728", "#2ca02c"])
    for xi, v in zip(x, rmo):
        ax[1].text(xi, v + 0.1, f"{v:.2f}", ha="center", fontsize=9)
    ax[1].set_xticks(x); ax[1].set_xticklabels([labels[c] for c in order], fontsize=9)
    ax[1].set_ylabel("最適縮小後の pooled RMSE [ft]")
    ax[1].set_ylim(12, 16.5)
    ax[1].set_title("最良に使った場合の RMSE(optimistic)\n幾何のみ persistence を破る / GR は破れない", fontsize=12)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, axis="y")
    fig.suptitle("Part2 核心: 近傍井は WHICH を『幾何(構造面)』で説明する。GR-TVT 関係の寄与は ≈0(エイリアス)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_c1_which_explained.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[C1] -> {p}")

    # ── Fig C2: between/within 分解 + 幾何の散布 + 距離依存 ──
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    # (a) between/within への寄与 corr
    comp = ["corr_between", "corr_within"]; xc = np.arange(2)
    for k, c in enumerate(["A", "C", "B"]):
        vals = [so[c][cc] for cc in comp]
        ax[0].bar(xc + (k - 1) * 0.25, vals, 0.25,
                  label=labels[c].replace("\n", " "),
                  color=["#2ca02c", "#d62728", "#ff7f0e"][k])
    ax[0].set_xticks(xc); ax[0].set_xticklabels([f"between-well\nレベル(分散{100*sb**2/sd**2:.0f}%)",
                                                 f"within-well\nドリフト(分散{100*sw**2/sd**2:.0f}%)"], fontsize=9)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("チャネルドリフトと各成分の相関")
    ax[0].set_title("(a) WHICH の2成分への寄与\n幾何=両方に効く / GR=どちらも≈0", fontsize=11)
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, axis="y")

    # (b) 幾何ドリフト vs 真ΔTVT(hexbin)
    from matplotlib.colors import LogNorm
    dt = opt["true"] - opt["pers"]; dgA = opt["A"] - opt["pers"]
    m = np.isfinite(dgA) & np.isfinite(dt)
    s = np.random.RandomState(0).choice(np.where(m)[0], min(60000, m.sum()), replace=False)
    ax[1].hexbin(dgA[s], dt[s], gridsize=60, cmap="viridis", norm=LogNorm(), mincnt=1)
    lim = 40
    ax[1].plot([-lim, lim], [-lim, lim], "w--", lw=1)
    ax[1].set_xlim(-lim, lim); ax[1].set_ylim(-lim, lim)
    ax[1].set_xlabel("幾何チャネルの予測ドリフト [ft]"); ax[1].set_ylabel("真の ΔTVT(WHICH)[ft]")
    ax[1].set_title(f"(b) 幾何ドリフト ↔ 真WHICH  r={so['A']['corr']:.2f}\n=構造面内挿が WHICH を捉える", fontsize=11)

    # (c) 幾何の説明力 vs 近傍距離(近いほど効く=optimistic/conservative の差の正体)
    nbr_d = opt["nbr_d"]; bins = [(0, 300), (300, 700), (700, 1500), (1500, 3000), (3000, 1e9)]
    bx, bcorr = [], []
    for lo, hi in bins:
        sel = (nbr_d >= lo) & (nbr_d < hi) & m
        if sel.sum() < 2000:
            bx.append(np.nan); bcorr.append(np.nan); continue
        bx.append(np.median(nbr_d[sel])); bcorr.append(np.corrcoef(dgA[sel], dt[sel])[0, 1])
    ax[2].plot(bx, bcorr, "o-", color="#1f77b4")
    ax[2].set_xlabel("最近傍井点までの距離 [ft]"); ax[2].set_ylabel("幾何ドリフトと真WHICHの相関")
    ax[2].set_title("(c) 近傍が近いほど幾何が効く\n=同フィールド近傍が無いと急減(LB≫CV の正体)", fontsize=11)
    ax[2].grid(alpha=0.3)
    fig.suptitle("Part2 補足: WHICH の内訳と幾何チャネルの振る舞い(近傍密度依存)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(HERE, "fig_c2_decomposition.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[C2] -> {p}")

    # metrics csv
    rows = []
    for c in ["A", "B", "C", "D"]:
        rows.append(dict(channel=c, label=labels[c].replace("\n", " "),
                         R2_opt=so[c]["R2"], R2_cons=sc[c]["R2"],
                         corr_opt=so[c]["corr"], opt_rmse=so[c]["opt_rmse"],
                         corr_between=so[c]["corr_between"], corr_within=so[c]["corr_within"]))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "metrics_which_summary.csv"), index=False)
    print("persistence RMSE=%.3f  WHICH std=%.2f (between %.2f / within %.2f)" % (persr, sd, sb, sw))
    print("geometry R²: optimistic %.1f%% / conservative %.1f%%  | neighbor-GR R²: %.1f%%" % (
        100 * so["A"]["R2"], 100 * sc["A"]["R2"], 100 * so["C"]["R2"]))


if __name__ == "__main__":
    main()
