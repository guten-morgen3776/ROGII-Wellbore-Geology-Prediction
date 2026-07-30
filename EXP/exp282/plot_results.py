#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 — 64セル要因計画の結果を可視化。collect.py から呼ばれる(単体実行も可)。"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for fp in ["/Users/aokitenju/.cache/uv/archive-v0/F4ZrSKl4KJ-l4H2g/japanize_matplotlib/fonts/ipaexg.ttf",
           "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
GLABEL = {
    "dup": "dup\n完全一致14",
    "spread": "spread\n候補ばらつき17",
    "membpath": "membpath\nmemb平滑度5",
    "smallclus": "smallclus\n小クラスタ23",
    "warporig": "warporig\nWARP原点41",
    "unused": "unused\n未使用39",
}


def main(argv=None) -> int:
    df = pd.read_csv(HERE / "results_full.csv")
    eff = json.loads((HERE / "effects.json").read_text())
    order = json.loads((HERE / "groups.json").read_text())["group_order_for_disjointness"]
    base = eff["baseline_rmse"]
    m = df[~df["is_repeat"]].copy()

    fig = plt.figure(figsize=(19, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.32, wspace=0.26)

    # ---- (1) 列数 vs CV
    ax = fig.add_subplot(gs[0, :2])
    sc = ax.scatter(m["n_features"], m["rmse"], c=m["n_drop_groups"], cmap="viridis",
                    s=70, alpha=.9, edgecolor="k", linewidth=.4, zorder=3)
    ax.axhline(base, color="#C0392B", ls="--", lw=1.4, zorder=2,
               label=f"baseline 411列 = {base:.4f}")
    nf = eff.get("noise_floor")
    cf = eff.get("colsample_noise_floor")
    if cf:
        ax.axhspan(base - cf["max"], base + cf["max"], color="#7F8C8D", alpha=.13, zorder=1,
                   label=f"colsample ノイズ床 ±{cf['max']:.4f}(情報ゼロの列を落としたときの Δ)")
    if nf and nf.get("spread"):
        ax.axhspan(min(nf["rmse"]), max(nf["rmse"]), color="#C0392B", alpha=.16, zorder=1,
                   label=f"seed 抽選のノイズ床(seed 42/43/44, spread={nf['spread']:.4f})")
    best = m.loc[m["rmse"].idxmin()]
    ax.annotate(f"最良 {best['rmse']:.4f}\n{best['groups']}", (best["n_features"], best["rmse"]),
                textcoords="offset points", xytext=(10, -26), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=.9))
    ax.set_xlabel("特徴量数"); ax.set_ylabel("773井 honest geo CV (pooled RMSE, ft)")
    ax.set_title(f"exp282 冗長剪定 完全要因計画 — {len(m)}/64 セル", fontsize=13, weight="bold")
    ax.legend(fontsize=9, loc="best"); ax.grid(alpha=.25)
    plt.colorbar(sc, ax=ax, label="落としたグループ数", pad=.01)

    # ---- (2) 主効果
    ax = fig.add_subplot(gs[0, 2])
    gs_ = [g for g in order if g in eff["main"]]
    vals = [eff["main"][g]["mean_delta"] for g in gs_]
    errs = [eff["main"][g]["sd"] or 0.0 for g in gs_]
    o = np.argsort(vals)
    gs_ = [gs_[i] for i in o]; vals = [vals[i] for i in o]; errs = [errs[i] for i in o]
    cols = ["#2E86C1" if v < 0 else "#C0392B" for v in vals]
    ax.barh([GLABEL.get(g, g) for g in gs_], vals, xerr=errs, color=cols, alpha=.85,
            error_kw=dict(lw=1, capsize=3))
    ax.axvline(0, color="k", lw=1)
    if cf:
        ax.axvspan(-cf["max"], cf["max"], color="gray", alpha=.18, label="colsample ノイズ床")
        ax.legend(fontsize=8)
    for i, (v, g) in enumerate(zip(vals, gs_)):
        e = eff["main"][g]
        ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.4f} ({e['n_improved']}/{e['n_pairs']})",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_xlabel("Δ CV (負=改善)")
    ax.set_title("主効果 — 対応ペア平均\n(他5グループの状態で層別)", fontsize=11)
    ax.grid(axis="x", alpha=.25)

    # ---- (3) セル一覧(rmse 昇順 上位/下位)
    ax = fig.add_subplot(gs[1, :2])
    s = m.sort_values("rmse")
    k = min(24, len(s))
    top = pd.concat([s.head(k // 2), s.tail(k - k // 2)]) if len(s) > k else s
    y = np.arange(len(top))
    cl = ["#2E86C1" if d < 0 else "#C0392B" for d in top["delta"]]
    ax.barh(y, top["delta"], color=cl, alpha=.85)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['groups'][:46]}  [{r['n_features']}]" for _, r in top.iterrows()],
                       fontsize=7.5)
    ax.invert_yaxis(); ax.axvline(0, color="k", lw=1)
    if cf:
        ax.axvspan(-cf["max"], cf["max"], color="gray", alpha=.18)
    ax.set_xlabel("Δ CV vs baseline (負=改善)")
    ax.set_title("セル別 Δ(良い順/悪い順 抜粋。[]内は特徴量数)", fontsize=11)
    ax.grid(axis="x", alpha=.25)

    # ---- (4) 2次交互作用ヒートマップ
    ax = fig.add_subplot(gs[1, 2])
    n = len(order)
    M = np.full((n, n), np.nan)
    for i, j in itertools.combinations(range(n), 2):
        key = f"{order[i]}×{order[j]}"
        if key in eff.get("interaction", {}):
            M[i, j] = M[j, i] = eff["interaction"][key]["mean"]
    vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 0.01
    im = ax.imshow(M, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(n)); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(order, fontsize=8)
    for i, j in itertools.combinations(range(n), 2):
        if np.isfinite(M[i, j]):
            ax.text(j, i, f"{M[i,j]:+.3f}", ha="center", va="center", fontsize=7)
            ax.text(i, j, f"{M[i,j]:+.3f}", ha="center", va="center", fontsize=7)
    ax.set_title("2次交互作用\n(正=同時に落とすと余計に悪化)", fontsize=11)
    plt.colorbar(im, ax=ax, fraction=.046, pad=.04)

    out = HERE / "exp282_sweep.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"[plot] {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
