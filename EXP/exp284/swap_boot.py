"""exp284 / STEP 4 — 主要スワップの井 out-of-bag bootstrap。

blend の重みは各リサンプルで**再最適化**する(重み固定だと選択バイアスが乗る)。
  Q1: 4arm の SDF アームを exp264(v3.1 argmin) → exp284(2版平均 argmin_sg) に差し替えると良くなるか
  Q2: v3.51 単独への差し替え(= far-FP loss のみ)は良くなるか
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(REPO / "EXP" / "exp242"))
sys.path.insert(0, str(REPO / "EXP" / "exp264"))

from blend_value import BASE3, build_exp284_arms, solve_simplex  # noqa: E402
from corr_arms import build_exp264_arm, extra_warp_arms  # noqa: E402
from correlate import load_arms  # noqa: E402

NBOOT = 400


def main() -> int:
    well, target, arms = load_arms()
    a264 = build_exp264_arm(well, target); a264.pop("_true_abs", None)
    arms.update(a264); arms.update(extra_warp_arms(well, target))
    a284 = build_exp284_arms(well, target); a284.pop("_true_abs", None)
    arms.update(a284)

    uniq, inv = np.unique(well, return_inverse=True)
    idx_by_well = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(2026)
    picks = [rng.integers(0, len(uniq), len(uniq)) for _ in range(NBOOT)]

    def compare(a: str, b: str) -> dict:
        Pa = np.stack([arms[k] for k in BASE3 + [a]], 1)
        Pb = np.stack([arms[k] for k in BASE3 + [b]], 1)
        _, ra = solve_simplex(Pa, target)
        _, rb = solve_simplex(Pb, target)
        ds = []
        for p in picks:
            rows = np.concatenate([idx_by_well[i] for i in p])
            t = target[rows]
            ds.append(solve_simplex(Pb[rows], t)[1] - solve_simplex(Pa[rows], t)[1])
        ds = np.array(ds)
        out = {"from": a, "to": b, "rmse_from": ra, "rmse_to": rb, "delta": rb - ra,
               "ci_lo": float(np.percentile(ds, 2.5)), "ci_hi": float(np.percentile(ds, 97.5)),
               "p_improve": float((ds < 0).mean()), "n_boot": NBOOT}
        print(f"  {a:22s} → {b:22s} {ra:.4f}→{rb:.4f} Δ={rb-ra:+.4f} "
              f"[{out['ci_lo']:+.3f},{out['ci_hi']:+.3f}] P(改善)={out['p_improve']:.3f}")
        return out

    print(f"4arm swap bootstrap (井 out-of-bag, 重み再最適化, n={NBOOT})")
    res = [
        compare("exp264_argmin", "e284_avg_argmin_sg"),   # Q1
        compare("exp264_argmin", "e284_v351_argmin"),     # Q2: far-FP loss のみ
        compare("e284_avg_argmin_sg", "e284_avg_fused"),  # 参考: fused にする価値
    ]
    (EXP / "artifacts" / "swap_boot.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nwrote {EXP/'artifacts'/'swap_boot.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
