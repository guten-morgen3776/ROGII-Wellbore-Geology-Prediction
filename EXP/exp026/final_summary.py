"""
exp026 step5: 仕上げ — 距離の突合、group_outlier のエッジ検出能、図の生成。

(a) memory「同型井 中央値14000ft 散在」と本実験の突合(座標定義の差を確認)
(b) group_outlier(近傍多数決群と不一致) は エッジ/孤立井 を捉えるか
(c) 図: テッセレーション地図 / P(same group|距離) / GR-RMSE variogram(同group内外)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
for f in ["Hiragino Sans", "YuGothic", "Arial Unicode MS", "AppleGothic"]:
    try:
        plt.rcParams["font.family"] = f; break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent


def main():
    df = pd.read_csv(OUT / "utility_table.csv")
    sa = np.load(OUT / "spatial_analysis.npz")
    n = len(df)
    cx = df["cx"].to_numpy(); cy = df["cy"].to_numpy(); grp = df["typewell_group"].to_numpy()
    D = np.sqrt((cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2)
    np.fill_diagonal(D, np.inf)
    same = grp[:, None] == grp[None, :]

    # (a) 各井 -> 最も近い同group井 の距離
    Dsg = np.where(same, D, np.inf)
    nn_same_dist = Dsg.min(1)
    nn_same_dist = nn_same_dist[np.isfinite(nn_same_dist)]
    print("=" * 64)
    print("(a) memory「同型井 中央値14000ft」との突合")
    print("=" * 64)
    print(f"各井→最近同group井 距離: median={np.median(nn_same_dist):.0f}ft  "
          f"p25={np.percentile(nn_same_dist,25):.0f}  p75={np.percentile(nn_same_dist,75):.0f}")
    iu = np.triu_indices(n, 1)
    sg = same[iu]; dd = D[iu]
    print(f"全 同group ペア 距離: median={np.median(dd[sg]):.0f}ft (本実験は cx,cy=評価ゾーン平均)")
    print("→ memory の 14000ft は単井→最近傍ではなく別定義/別座標と思われる。")
    print("  いずれにせよ <1000ft で 92% 同group の強クラスタは揺るがない。")

    # (b) group_outlier のエッジ検出能
    print("\n" + "=" * 64)
    print("(b) group_outlier は エッジ/孤立井 を捉えるか")
    print("=" * 64)
    o0 = df[df.group_outlier == 0]; o1 = df[df.group_outlier == 1]
    for col, lab in [("nbr_dist_meanK", "オフセット井平均距離(孤立度)"),
                     ("nn_dist", "空間最近傍距離"),
                     ("eval_n", "評価ゾーン長"),
                     ("true_drift_max", "真ドリフト最大")]:
        if col in df:
            print(f"  {lab:24s}: 整合 median={o0[col].median():8.1f}  "
                  f"不一致 median={o1[col].median():8.1f}")
    # 孤立井(nbr_dist 上位25%) のうち group_outlier 率 vs 全体
    thr = df["nbr_dist_meanK"].quantile(0.75)
    iso = df[df.nbr_dist_meanK >= thr]
    print(f"\n  孤立井(オフセット距離 上位25%, n={len(iso)}): group_outlier率={iso.group_outlier.mean():.2f} "
          f"(全体 {df.group_outlier.mean():.2f})")
    from scipy.stats import spearmanr
    print(f"  spearman(group_outlier, nbr_dist_meanK) = "
          f"{spearmanr(df.group_outlier, df.nbr_dist_meanK).statistic:+.3f}")

    # ---- 図 ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    # 1: テッセレーション地図(色=group, x=outlier)
    sc = ax[0].scatter(cx, cy, c=grp % 20, cmap="tab20", s=14, alpha=.85)
    ax[0].scatter(df[df.group_outlier == 1].cx, df[df.group_outlier == 1].cy,
                  facecolors="none", edgecolors="k", s=55, linewidths=1.1,
                  label="group_outlier(縁)")
    ax[0].set_title("typewell_group の空間分布\n(色=群, 黒丸=近傍と群が不一致)")
    ax[0].set_xlabel("X (ft)"); ax[0].set_ylabel("Y (ft)"); ax[0].legend(loc="upper right", fontsize=8)

    # 2: P(same group | 距離)
    edges = np.array([0, 1000, 2000, 4000, 8000, 16000, 32000, 1e9])
    cen, p = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dd >= lo) & (dd < hi)
        if m.sum():
            cen.append((lo + min(hi, dd[m].max())) / 2); p.append(sg[m].mean())
    ax[1].semilogx(cen, p, "o-", color="#d62728")
    ax[1].axhline(0.036, ls="--", color="gray", label="偶然期待 0.036")
    ax[1].set_title("P(同 typewell_group | 空間距離)\n近いほど同群=テッセレーション")
    ax[1].set_xlabel("ペア空間距離 (ft)"); ax[1].set_ylabel("P(same group)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)

    # 3: GR-RMSE variogram(同group内/外)
    gd, gr, gsg = sa["gr_d"], sa["gr_r"], sa["gr_sg"]
    for mask, lab, col in [(np.ones(len(gd), bool), "全ペア", "#1f77b4"),
                           (~gsg.astype(bool), "異group のみ", "#ff7f0e")]:
        cc, rr = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = mask & (gd >= lo) & (gd < hi)
            if m.sum() >= 20:
                cc.append((lo + min(hi, gd[m].max())) / 2); rr.append(gr[m].mean())
        ax[2].semilogx(cc, rr, "o-", label=lab, color=col)
    ax[2].set_title("typewell GR 形状距離 (best-align RMSE)\n全体は近いほど似る=群が媒介 / 異群は平坦")
    ax[2].set_xlabel("ペア空間距離 (ft)"); ax[2].set_ylabel("GR best-align RMSE")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig_summary.png", dpi=130)
    print("\nsaved fig_summary.png")


if __name__ == "__main__":
    main()
