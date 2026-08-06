#!/usr/bin/env python3
"""exp292 §16 — バギング A/B の結果を作図する(standalone は改善、blend は不動)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401,E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

E = Path(__file__).resolve().parent
ART = E / "artifacts"
ROWS = [("元\nw512/e10", "arm_tabm421_s42.json", "#a0aec0"),
        ("① 高速\nw256/e5 bag0", "arm_tabm421_fast_s42.json", "#2b6cb0"),
        ("② 高速\nw256/e5 bag4", "arm_tabm421_fast_bag4_s42.json", "#38a169")]


def main() -> int:
    D = [(n, json.loads((ART / f).read_text()), c) for n, f, c in ROWS]
    names = [n for n, _, _ in D]
    cols = [c for _, _, c in D]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))

    for i, (key, lab, fmt, better) in enumerate([
            ("standalone", "standalone RMSE (ft)", "{:.4f}", "低いほど良い"),
            ("blend5_delta", "blend Δ (ft)", "{:+.4f}", "負が良い"),
            (("rho_level", "modelb"), "ρ_level (vs ModelB)", "{:.3f}", "低いほど良い"),
            ("weight_new", "凸重み", "{:.3f}", "—")]):
        v = [d[key] if isinstance(key, str) else d[key[0]][key[1]] for _, d, _ in D]
        ax[i].bar(names, v, color=cols)
        for j, x in enumerate(v):
            ax[i].text(j, x + (max(v) - min(v)) * 0.03 * (1 if x >= 0 else -1),
                       fmt.format(x), ha="center", fontsize=9)
        ax[i].set_ylabel(lab)
        ax[i].set_title(f"{lab}\n({better})", fontsize=10)
        ax[i].grid(alpha=.3, axis="y")
        ax[i].tick_params(axis="x", labelsize=8)
        lo, hi = min(v), max(v)
        pad = (hi - lo) * 0.25 + 1e-6
        ax[i].set_ylim(lo - pad, hi + pad)

    a, b = D[1][1], D[2][1]
    fig.suptitle(
        "exp292 §16 — TabM の井グループ bagging(k=4):  "
        f"standalone {b['standalone']-a['standalone']:+.4f}(改善)なのに "
        f"blend Δ {b['blend5_delta']-a['blend5_delta']:+.4f}(不動)。"
        f"機序 = ρ_level が {a['rho_level']['modelb']:.3f}→{b['rho_level']['modelb']:.3f} と上がって相殺",
        fontsize=12)
    fig.tight_layout()
    out = E / "exp292_bagtest.png"
    fig.savefig(out, dpi=130)
    print(f"[plot] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
