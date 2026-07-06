"""exp190 Q2 図化: 参照井「全体」vs「平行区間切り出し」。切るものが無い(みんな平行)ので中立。"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    d = pd.read_csv(HERE / "exp190_partial.csv")

    def pooled(c):
        m = d[c].notna()
        return float(np.sqrt((d.loc[m, c] ** 2 * d.loc[m, "n_ev"]).sum()
                             / d.loc[m, "n_ev"].sum()))

    base = pooled("dist4_full")
    thr = [0.7, 0.8, 0.9, 0.95, 0.99]
    dist_v = [pooled(f"dist4_par{t}") for t in thr]
    par_v = [pooled(f"par4_par{t}") for t in thr]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.plot(thr, dist_v, "o-", color="#1f77b4", label="距離top4を平行区間に切る")
    ax.plot(thr, par_v, "s-", color="#2ca02c", label="平行度top4を平行区間に切る")
    ax.axhline(base, color="k", ls="--", lw=1.2, label=f"base=全体参照 {base:.3f}")
    ax.set_xlabel("平行区間の閾値 thr(|接線·評価ゾーン方向|>thr の点のみ採用)")
    ax.set_ylabel("pooled RMSE (ft, 全773)")
    ax.set_title("参照井「全体」vs「平行区間切り出し」\n距離選択の切り出しは base とほぼ同じ(中立)")
    ax.legend(fontsize=8)

    ax = axes[1]
    kept = d["kept_frac_thr0.9"]
    ax.hist(kept, bins=40, color="#ff7f0e")
    ax.axvline(kept.mean(), color="k", ls="--", lw=1.2,
               label=f"平均採用率 {kept.mean():.1%}")
    ax.set_xlabel("thr=0.9 で採用される点の割合(参照井 dist4 平均)")
    ax.set_ylabel("井数")
    ax.set_title("平行区間で「切られる」量\n採用率≈97%=ラテラルは全長ほぼ平行→切るものが無い")
    ax.legend(fontsize=8)

    plt.suptitle("exp190 Q2: 平行度の使い方(全体 vs 一部切り出し) — 切る区間が無く中立", y=1.02)
    plt.tight_layout()
    plt.savefig(HERE / "fig_partial.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"base={base:.4f}")
    print(f"best partial dist4_par0.7={pooled('dist4_par0.7'):.4f}")
    print(f"kept_frac mean={kept.mean():.3f}")
    print("[saved] fig_partial.png")


if __name__ == "__main__":
    main()
