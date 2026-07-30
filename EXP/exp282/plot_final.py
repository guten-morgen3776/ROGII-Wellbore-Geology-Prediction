#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 — 確定解析の図(analyze_final.py の出力を可視化)。"""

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


def main(argv=None) -> int:
    R = json.loads((HERE / "final_analysis.json").read_text())
    order = json.loads((HERE / "groups.json").read_text())["group_order_for_disjointness"]
    gm = json.loads((HERE / "groups.json").read_text())["groups"]
    df = pd.read_csv(HERE / "results_full.csv")
    m = df[~df["is_repeat"]].copy()
    base = R["baseline_rmse"]
    sig = R["sigma_run"]["rmse"]["sigma_run"]

    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.28)

    # (1) 列数 vs CV
    ax = fig.add_subplot(gs[0, :2])
    ax.scatter(m["n_features"], m["rmse"], c=m["n_drop_groups"], cmap="viridis",
               s=75, alpha=.9, edgecolor="k", linewidth=.4, zorder=3)
    ax.axhline(base, color="#C0392B", ls="--", lw=1.4, zorder=2, label=f"baseline 411列 = {base:.4f}")
    ax.axhspan(base - 2 * sig, base + 2 * sig, color="#7F8C8D", alpha=.15, zorder=1,
               label=f"±2σ_run (σ={sig:.4f}, 31df, 学習抽選ノイズ)")
    for s_ in (sig,):
        ax.axhspan(base - s_, base + s_, color="#7F8C8D", alpha=.15, zorder=1)
    b = m.loc[m["rmse"].idxmin()]
    ax.annotate(f"最良 {b['rmse']:.4f}\n(選択バイアスの期待値ちょうど, P={R['selection_bias']['quantile']:.2f})",
                (b["n_features"], b["rmse"]), textcoords="offset points", xytext=(12, -34),
                fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=.9))
    ax.set_xlabel("特徴量数"); ax.set_ylabel("773井 honest geo CV (pooled RMSE, ft)")
    ax.set_title("exp282 冗長剪定 完全要因計画 64/64セル — 列数と CV は無関係", fontsize=13, weight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=.25)

    # (2) 選択バイアス
    ax = fig.add_subplot(gs[0, 2])
    d63 = (m[m["mask"] != "000000"]["rmse"] - base).to_numpy()
    ax.hist(d63, bins=18, color="#4C72B0", alpha=.75, edgecolor="w")
    ax.axvline(0, color="#C0392B", ls="--", lw=1.4, label="baseline")
    ax.axvline(d63.min(), color="#27AE60", lw=1.8, label=f"観測最良 {d63.min():+.4f}")
    ax.axvline(R["selection_bias"]["null_min_expected"], color="#8E44AD", ls=":", lw=1.8,
               label=f"帰無の min 期待値 {R['selection_bias']['null_min_expected']:+.4f}")
    ax.set_xlabel("Δ CV vs baseline"); ax.set_ylabel("セル数")
    ax.set_title(f"63セルの Δ 分布\n観測最良は帰無 min の {R['selection_bias']['quantile']*100:.0f} パーセンタイル",
                 fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=.2)

    # (3)(4)(5) 終点別の効果 + Lenth
    for k, ep in enumerate(("rmse", "level", "swing")):
        ax = fig.add_subplot(gs[1, k])
        E = R["effects"][ep]
        L = E["lenth"]
        vals = [E["main"][g]["effect_2beta"] for g in order]
        ps = [E["main"][g]["perm_p"] for g in order]
        o = np.argsort(vals)
        gg = [order[i] for i in o]; vv = [vals[i] for i in o]; pp = [ps[i] for i in o]
        cols = ["#2E86C1" if v < 0 else "#C0392B" for v in vv]
        ax.barh([f"{g}\n({gm[g]['n']}列)" for g in gg], vv, color=cols, alpha=.85)
        ax.axvline(0, color="k", lw=1)
        for s_, lb, c in ((L["ME"], "Lenth ME", "#E67E22"), (L["SME"], "Lenth SME", "#8E44AD")):
            ax.axvline(s_, color=c, ls="--", lw=1.1, label=lb)
            ax.axvline(-s_, color=c, ls="--", lw=1.1)
        for i, (v, p_) in enumerate(zip(vv, pp)):
            mark = " *" if abs(v) > L["ME"] else ""
            ax.text(v + (0.0004 if v >= 0 else -0.0004), i, f"{v:+.4f} (p={p_:.3f}){mark}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
        ax.set_xlabel("Yates effect 2β (ft, 負=改善)")
        ttl = {"rmse": "終点 RMSE — 6因子すべて ME 未満",
               "level": "終点 level(井別オフセット)",
               "swing": "終点 swing(形状)— dup/warporig が ME 超"}[ep]
        ax.set_title(ttl, fontsize=10.5)
        ax.legend(fontsize=7.5, loc="lower right"); ax.grid(axis="x", alpha=.25)
        ax.set_xlim(-0.019, 0.019)

    out = HERE / "exp282_final.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"[plot] {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
