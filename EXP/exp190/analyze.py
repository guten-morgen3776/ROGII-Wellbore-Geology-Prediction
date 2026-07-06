"""exp190 集計・図化: 平行度は近傍選択の軸として距離を超えるか(答: 超えない=距離の言い換え)。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp189"))


def main():
    par = pd.read_csv(HERE / "exp190_parallelism.csv")
    sel = pd.read_csv(HERE / "exp190_selection.csv")

    def pooled(c):
        m = sel[c].notna()
        return float(np.sqrt((sel.loc[m, c] ** 2 * sel.loc[m, "n_ev"]).sum()
                             / sel.loc[m, "n_ev"].sum()))

    g = par.groupby("well")
    sig_asc = {"dist": 1, "kn_lat": 1, "par3d": -1, "parxy": -1,
               "dipdiff": 1, "par_loc": -1}
    rho = {}
    for s, sign in sig_asc.items():
        rho[s] = g.apply(lambda x: spearmanr(sign * x[s], x.arm_rmse).statistic
                         if x[s].notna().sum() >= 4 else np.nan).median()
    # par3d の距離除去後の残差 vs arm品質(独立成分は効くか)
    rho_resid = g.apply(lambda x: _resid_rho(x)).median()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # panel 1: ρ 比較
    ax = axes[0]
    order = ["par3d", "dist", "parxy", "kn_lat", "par_loc", "dipdiff"]
    labs = {"par3d": "平行度3D", "dist": "距離", "parxy": "平行度方位",
            "kn_lat": "knerr", "par_loc": "平行度局所", "dipdiff": "dip差"}
    vals = [rho[k] for k in order]
    cols = ["#2ca02c" if k.startswith("par") or k == "dipdiff" else "#1f77b4"
            for k in order]
    ax.barh([labs[k] for k in order][::-1], vals[::-1], color=cols[::-1])
    ax.axvline(rho["dist"], color="k", ls="--", lw=1, label=f"距離 {rho['dist']:.3f}")
    ax.bar(0, 0, color="#d62728", label=f"par3d残差 {rho_resid:.3f}")
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("per-well ρ(信号 → 真のarm品質) median")
    ax.set_title("平行度の信号力 vs 距離\n(緑=平行度系, 青=既存)")
    ax.legend(fontsize=8, loc="lower right")

    # panel 2: par3d vs dist(冗長性)
    ax = axes[1]
    ss = par.dropna(subset=["par3d"]).sample(min(4000, len(par)), random_state=0)
    ax.scatter(ss.dist, ss.par3d, s=5, alpha=0.25, c="#2ca02c")
    rho_pd = g.apply(lambda x: spearmanr(x.par3d, x.dist).statistic
                     if x.par3d.notna().sum() >= 4 else np.nan).median()
    ax.set_xlabel("候補井までの距離 (ft)")
    ax.set_ylabel("平行度 par3d (|cos|, 1=平行)")
    ax.set_title(f"平行度 vs 距離: 近い井ほど平行\nper-well ρ(par3d,dist) median={rho_pd:.2f}"
                 "\n= par3d は距離を言い換えているだけ")

    # panel 3: 選択 ladder
    ax = axes[2]
    base = pooled("dist_top4")
    items = [("oracle井選択(exp188)", 6.75, "#d62728"),
             ("base=距離top4", base, "#888888"),
             ("dist4+par追加", pooled("dist4_augpar"), "#2ca02c"),
             ("dist×par 混合", pooled("distpar_prod"), "#2ca02c"),
             ("par重みUK", pooled("wpar_a1.0"), "#2ca02c"),
             ("par top4", pooled("par_top4"), "#2ca02c"),
             ("par残差 top4", pooled("parresid_top4"), "#d62728")]
    ax.barh([i[0] for i in items][::-1], [i[1] for i in items][::-1],
            color=[i[2] for i in items][::-1])
    ax.axvline(base, color="k", ls="--", lw=1)
    for i, it in enumerate(items[::-1]):
        ax.text(it[1] + 0.05, i, f"{it[1]:.2f}", va="center", fontsize=8)
    ax.set_xlabel("pooled RMSE (ft, 全773)")
    ax.set_title("平行度ベース選択の精度\n(全て base 以上=改善せず)")
    ax.set_xlim(6, max(i[1] for i in items) + 0.6)

    plt.suptitle("exp190: ターゲット水平区間との平行度による近傍選択 — 距離を超えない", y=1.02)
    plt.tight_layout()
    plt.savefig(HERE / "fig_parallelism.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"ρ: {rho}\nρ_resid={rho_resid:.3f}  ρ(par3d,dist)={rho_pd:.3f}")
    print(f"base={base:.4f} par_top4={pooled('par_top4'):.4f} "
          f"dist4_augpar={pooled('dist4_augpar'):.4f}")
    print("[saved] fig_parallelism.png")


def _resid_rho(x):
    m = x.par3d.notna() & x.dist.notna()
    if m.sum() < 4:
        return np.nan
    A = np.c_[x.dist[m], np.ones(m.sum())]
    coef, *_ = np.linalg.lstsq(A, x.par3d[m], rcond=None)
    resid = x.par3d[m] - A @ coef
    return spearmanr(-resid, x.arm_rmse[m]).statistic


if __name__ == "__main__":
    main()
