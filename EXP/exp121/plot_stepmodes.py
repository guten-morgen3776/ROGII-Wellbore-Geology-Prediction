"""
exp121 — 例井で「PFの逐次予測 × 二峰性」を可視化。

各井 2段:
  上: TVT vs MD。真値/PF予測/モード平均/persistence と、各stepの検出モード(質量で色・サイズ)を散布。
      → PFが真値からどう剥離し、その時モードがどう割れているか。
  下: モード数(棒)と oracle likratio(=真より良く合う競合の強さ)を MD で。

実行: /Users/aokitenju/.pyenv/versions/3.13.0/bin/python EXP/exp121/plot_stepmodes.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa

ROOT = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")
sys.path.insert(0, str(ROOT / "EXP/exp121"))
import pf_modes as pm  # noqa
OUT = ROOT / "EXP/exp121"

CASES = [
    ("0390d174", "良好井(追従)"),
    ("113011eb", "過剰移動井(平らな真値を運動dipで超過)"),
    ("00e12e8b", "尤度加重が誤クラスタへ commit(平均なら救える)"),
    ("91b301ce", "発散井(seedが別モードへ割れる)"),
]


def rmse(a, b):
    m = np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def main():
    fig, axes = plt.subplots(len(CASES), 2, figsize=(17, 4.0 * len(CASES)),
                             gridspec_kw={"width_ratios": [3, 1.1]})
    for r, (wid, title) in enumerate(CASES):
        S = pm.load_setup(wid, "train")
        res = pm.run_ensemble_traced(S, n_particles=300, n_seeds=16, W=18.0, sigma_band=8.0)
        md = res["md"]; true = res["true"]; pred = res["pred"]
        mavg = res["mode_avg"]; persist = np.full_like(true, res["last_tvt"])
        nm = res["n_modes"]; locs = res["locs"]; mass = res["mass"]; lr = res["or_likratio"]

        ax = axes[r, 0]
        # モード散布(質量で size/alpha)
        for k in range(locs.shape[1]):
            mk = np.isfinite(locs[:, k])
            if mk.any():
                ax.scatter(md[mk], locs[mk, k], s=4 + 36 * np.nan_to_num(mass[mk, k]),
                           c="#9ecae1", alpha=0.30, edgecolors="none", zorder=1)
        ax.plot(md, true, color="#111", lw=2.0, label="真TVT", zorder=5)
        ax.plot(md, pred, color="#c0504d", lw=1.4, label=f"PF予測 (rmse {rmse(pred,true):.1f})", zorder=4)
        ax.plot(md, mavg, color="#2ca02c", lw=1.1, ls="--",
                label=f"モード平均 (rmse {rmse(mavg,true):.1f})", zorder=3)
        ax.axhline(res["last_tvt"], color="#888", lw=1, ls=":",
                   label=f"persistence (rmse {rmse(persist,true):.1f})")
        ax.set_ylabel("TVT [ft]"); ax.set_title(f"{wid} — {title}", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.2)

        ax2 = axes[r, 1]
        ax2.plot(md, nm, color="#6a51a3", lw=0.8, alpha=0.8)
        ax2.set_ylabel("モード数", color="#6a51a3"); ax2.set_ylim(0.5, 4.5)
        ax2.tick_params(axis="y", labelcolor="#6a51a3")
        a3 = ax2.twinx()
        a3.plot(md, np.clip(lr, 0, 3), color="#ff7f0e", lw=0.7, alpha=0.6)
        a3.axhline(1.0, color="#ff7f0e", ls=":", lw=1)
        a3.set_ylabel("oracle likratio", color="#ff7f0e"); a3.set_ylim(0, 3)
        a3.tick_params(axis="y", labelcolor="#ff7f0e")
        ax2.set_title(f"二峰率 {np.mean(nm>=2):.2f} / 罠率 {np.mean(lr>=1):.2f}", fontsize=9)
        for a in (ax, ax2):
            a.set_xlabel("MD [ft]")
    fig.suptitle("exp121 — PFの逐次予測を二峰性で分解(モード平均は剥離後の救済にならない)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(OUT / "fig1_stepmodes_cases.png", dpi=130)
    print("saved fig1_stepmodes_cases.png")


if __name__ == "__main__":
    main()
