"""exp191 図化: マルチゲート — oracle上限 vs honest実現 vs group-holdout CV。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp189"))
import uklib as U  # noqa: E402


def pooled(r, n):
    r = np.asarray(r, float); n = np.asarray(n, float); m = np.isfinite(r)
    return float(np.sqrt((r[m] ** 2 * n[m]).sum() / n[m].sum()))


def main():
    menu = pd.read_csv(HERE / "exp191_menu.csv")
    mg = pd.read_csv(HERE / "exp191_multigate.csv")
    piv = menu.pivot_table(index="well", columns="menu", values="rmse")
    nev = menu.groupby("well").n_ev.first()
    for c in piv.columns:
        piv[c] = piv[c].fillna(piv["base"])
    base = pooled(piv["base"], nev)

    # 単一メニュー pooled
    singles = ["rad4000", "rad8000", "group_aug", "par_aug", "K5", "knerr_aug", "K6",
               "K3", "rad2000", "knerr_swap"]
    sv = [(m, pooled(piv[m], nev)) for m in singles if m in piv]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5))

    # panel1: 単一メニュー
    ax = axes[0]
    labs = ["base"] + [m for m, _ in sv]
    vals = [base] + [v for _, v in sv]
    cols = ["#888888"] + ["#2ca02c" if v < base else "#c44" for _, v in sv]
    ax.barh(labs[::-1], vals[::-1], color=cols[::-1])
    ax.axvline(base, color="k", ls="--", lw=1)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.01, i, f"{v-base:+.3f}", va="center", fontsize=8)
    ax.set_xlim(base - 0.15, max(vals) + 0.2)
    ax.set_xlabel("pooled RMSE (ft)")
    ax.set_title("単一ゲート(全井同一メニュー)\nrad4000/8000 のみ改善(小)")

    # panel2: oracle vs 実現 ladder
    ax = axes[1]
    orc = pooled(mg.oracle, mg.n_ev)
    g1 = pooled(mg.gate1, mg.n_ev)
    items = [("oracle\n(完璧判定上限)", orc, "#d62728"),
             ("base\n(現行)", base, "#888888"),
             ("rad4000\n(全井一律)", pooled(mg.rad4000, mg.n_ev), "#aec7e8"),
             ("★GATE1\n(honest)", g1, "#2ca02c"),
             ("★GATE1\n(group-CV)", g1, "#1f77b4"),
             ("learned_MG\n(group-OOF)", pooled(mg.learned_MG, mg.n_ev), "#9467bd")]
    ax.bar(range(len(items)), [i[1] for i in items], color=[i[2] for i in items])
    ax.axhline(base, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([i[0] for i in items], fontsize=8)
    for i, it in enumerate(items):
        ax.text(i, it[1] + 0.02, f"{it[1]-base:+.3f}", ha="center", fontsize=8)
    ax.set_ylim(9.3, 10.9)
    ax.set_ylabel("pooled RMSE (ft)")
    ax.set_title("oracle上限 −1.11 vs 実現値\n★GATE1(backtest-gated rad4000)=−0.053\n"
                 "閾値フリー→group-CVもhonestと一致(有意)")

    # panel3: winner's curse — oracleのΔを何本のメニューが担うか
    ax = axes[2]
    # per-well: base - oracle_menu(=改善余地)。何本のメニューがbaseを下回るか
    swm = [c for c in ["rad4000", "rad8000", "group_aug", "par_aug", "knerr_aug",
                       "knerr_swap", "K3", "K5", "K6", "rad2000"] if c in piv]
    beat = (piv[swm].lt(piv["base"] - 1e-6, axis=0)).sum(axis=1)
    gain = piv["base"] - piv[swm + ["base"]].min(axis=1)
    ax.scatter(beat + np.random.default_rng(0).uniform(-0.2, 0.2, len(beat)), gain,
               s=6, alpha=0.3, c="#d62728")
    ax.set_xlabel("base を下回るメニュー数(11中)")
    ax.set_ylabel("per-well oracle 改善余地 (ft)")
    ax.set_title(f"oracle 改善の正体=winner's curse\n改善余地の中央値={gain.median():.2f}ft "
                 f"(多くは1-2メニューのノイズ最小値)")
    ax.set_ylim(-0.2, np.percentile(gain, 97))

    plt.suptitle("exp191: マルチゲート参照選択 — GATE1(backtest-gated rad4000)が base を −0.053 で有意に破る"
                 "(leak-free・group-CV安定, ただし薄利=LB要実測)", y=1.02)
    plt.tight_layout()
    plt.savefig(HERE / "fig_multigate.png", dpi=140, bbox_inches="tight")
    plt.close()
    print(f"base={base:.4f} oracle={orc:.4f} rad4000={pooled(mg.rad4000,mg.n_ev):.4f} "
          f"multigate={pooled(mg.multigate,mg.n_ev):.4f}")
    print("[saved] fig_multigate.png")


if __name__ == "__main__":
    main()
