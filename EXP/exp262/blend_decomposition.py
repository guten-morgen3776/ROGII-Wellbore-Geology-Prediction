#!/usr/bin/env python3
"""honest アームでの 2-arm / 3-arm ブレンド分解.

目的
----
設計書 §2 の前提「HMM ≡ WARP、両者は相互脱相関(0.259)なので両建てすべき」を
**honest OOF だけで**検証する。yiyu の raw_warp は ensemble-replay で下駄を履いて
いるため（テクレポ自身が quarantined と明記）、混合率の議論に使えない。

出力
----
  artifacts/blend/blend_decomposition.json
  artifacts/blend/blend_decomposition.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import gate_lab as G
from common import rmse, setup_japanese_font

OUT = Path(__file__).resolve().parent / "artifacts" / "blend"
WGRID = np.round(np.arange(0.0, 0.55, 0.025), 4)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_japanese_font()
    pk = G.Pack()
    arms = G.load_our_arms(pk)
    y = pk.y
    f = pk.oof["full249"]
    W = arms["warp_honest"]          # exp207 raw, honest 5-fold OOF
    H = arms["hmm"]                  # exp224/exp223, honest
    Wl = pk.oof["raw_warp"]          # yiyu, ensemble-replay(非厳密)

    single = {"full249": rmse(f, y), "WARP_honest": rmse(W, y),
              "HMM": rmse(H, y), "raw_warp_leaky": rmse(Wl, y)}

    curves = {}
    for name, v in [("+WARP(honest)", W), ("+HMM", H), ("+raw_warp(leaky)", Wl)]:
        curves[name] = [float(rmse((1 - w) * f + w * v, y)) for w in WGRID]

    three = {}
    for a, b, c, lab in [
        (0.60, 0.20, 0.20, "exp249 現行 0.60/0.20/0.20"),
        (0.60, 0.00, 0.40, "WARP抜き 0.60/0.00/0.40"),
        (0.60, 0.40, 0.00, "HMM抜き 0.60/0.40/0.00"),
        (0.50, 0.25, 0.25, "0.50/0.25/0.25"),
        (0.45, 0.275, 0.275, "0.45/0.275/0.275"),
    ]:
        three[lab] = float(rmse(a * f + b * W + c * H, y))

    E = np.vstack([f - y, W - y, H - y]).T
    r = minimize(lambda w: float(np.sqrt(np.mean((E @ w) ** 2))), [0.6, 0.2, 0.2],
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                 bounds=[(0, 1)] * 3)
    opt = {"w_full249": float(r.x[0]), "w_warp": float(r.x[1]),
           "w_hmm": float(r.x[2]), "rmse": float(r.fun)}

    res = {"single_rmse": single, "w_grid": WGRID.tolist(), "two_arm_curves": curves,
           "three_arm": three, "cv_optimal_honest": opt,
           "note": "全て honest OOF(773井 pooled)。raw_warp のみ yiyu の非厳密 OOF で参考値。"}
    (OUT / "blend_decomposition.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for name, ys in curves.items():
        style = "--" if "leaky" in name else "-"
        ax[0].plot(WGRID, ys, style, marker="o", ms=3, label=name)
    ax[0].axhline(single["full249"], color="gray", lw=1, ls=":", label="full249 単体")
    ax[0].set_xlabel("混合重み w"); ax[0].set_ylabel("773井 pooled RMSE")
    ax[0].set_title("2-arm: full249 に何を混ぜるか")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    labs = list(three); vals = [three[k] for k in labs]
    colors = ["#2563eb" if "現行" in k else ("#dc2626" if "抜き" in k else "#94a3b8") for k in labs]
    ax[1].barh(range(len(labs)), vals, color=colors)
    ax[1].set_yticks(range(len(labs))); ax[1].set_yticklabels(labs, fontsize=9)
    ax[1].axvline(opt["rmse"], color="green", ls="--", lw=1,
                  label=f"CV最適 {opt['rmse']:.4f}\n({opt['w_full249']:.2f}/{opt['w_warp']:.2f}/{opt['w_hmm']:.2f})")
    ax[1].set_xlim(7.3, 8.15); ax[1].invert_yaxis()
    ax[1].set_xlabel("773井 pooled RMSE"); ax[1].set_title("3-arm: 片方を抜くと大きく悪化")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, axis="x")
    for i, v in enumerate(vals):
        ax[1].text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=8)
    fig.suptitle("exp262: honest アームでのブレンド分解（WARP と HMM は両方必要）", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "blend_decomposition.png", dpi=140)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\n[saved] {OUT}/blend_decomposition.{{json,png}}")


if __name__ == "__main__":
    main()
