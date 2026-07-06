"""exp192 図化: 正しい土台=exp117 に対する GATE1 の改善(独立・相加)。"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DIST_K4 = 10.6414   # exp188 素の距離top4(参考)


def main():
    d = pd.read_csv(HERE / "exp192_e117.csv")

    def pooled(c):
        m = d[c].notna()
        return float(np.sqrt((d.loc[m, c] ** 2 * d.loc[m, "n_ev"]).sum()
                             / d.loc[m, "n_ev"].sum()))

    e117 = pooled("e117_base")
    orc = pooled_col = np.sqrt(
        (d[["e117_base", "e117_rad2000", "e117_rad4000", "e117_rad8000"]].min(axis=1) ** 2
         * d.n_ev).sum() / d.n_ev.sum())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # panel1: ladder(dist基準で並べる)
    ax = axes[0]
    items = [
        ("素の距離top4\n(exp188の誤base)", DIST_K4, "#cccccc"),
        ("★exp117 base\n(距離top4+group aug)", e117, "#888888"),
        ("exp117+rad4000\n(全井一律)", pooled("e117_rad4000"), "#aec7e8"),
        ("★exp117+GATE1\n(backtest-gated rad4000)", pooled("e117_gate1"), "#2ca02c"),
        ("exp117 menu oracle\n(rad完璧判定)", float(orc), "#d62728"),
    ]
    ax.barh([i[0] for i in items][::-1], [i[1] for i in items][::-1],
            color=[i[2] for i in items][::-1])
    ax.axvline(e117, color="k", ls="--", lw=1.2, label="exp117 base 10.6217")
    ax.axvline(DIST_K4, color="0.6", ls=":", lw=1)
    for i, it in enumerate(items[::-1]):
        ax.text(it[1] + 0.012, i, f"{it[1]:.4f}", va="center", fontsize=8)
    ax.set_xlim(10.28, 10.70)
    ax.set_xlabel("pooled RMSE (ft, 全773)")
    ax.set_title("正しい土台=exp117 に対する GATE1\n"
                 "GATE1 は exp117 を −0.056 で有意に破る(group augと相加)")
    ax.legend(fontsize=8, loc="lower left")

    # panel2: gate1 の per-well 効果(切替井)
    ax = axes[1]
    d["dgate"] = d.e117_gate1 - d.e117_base   # <0 = 改善
    sw = d[d.gate1_switch == 1]
    ax.scatter(sw.e117_base, sw.e117_gate1, s=8, alpha=0.35, c="#2ca02c",
               label=f"rad4000へ切替 {len(sw)}井")
    ns = d[d.gate1_switch == 0]
    ax.scatter(ns.e117_base, ns.e117_gate1, s=8, alpha=0.5, c="#888888",
               label=f"exp117据置 {len(ns)}井")
    lim = [0, np.percentile(d.e117_base, 99)]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("exp117 base RMSE (ft)")
    ax.set_ylabel("exp117+GATE1 RMSE (ft)")
    ax.set_title(f"GATE1 の per-well 効果\nbacktest で 690井を rad4000 に切替")
    ax.legend(fontsize=8)

    plt.suptitle("exp192【土台訂正】exp117 を正しい base に GATE1 を積む — exp117比 −0.056 有意", y=1.02)
    plt.tight_layout()
    plt.savefig(HERE / "fig_e117_gate1.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"dist_k4={DIST_K4} exp117={e117:.4f} +rad4000={pooled('e117_rad4000'):.4f} "
          f"+GATE1={pooled('e117_gate1'):.4f} oracle={orc:.4f}")
    print(f"dist_k4基準: exp117={e117-DIST_K4:+.4f}, exp117+GATE1={pooled('e117_gate1')-DIST_K4:+.4f}")
    print("[saved] fig_e117_gate1.png")


if __name__ == "__main__":
    main()
