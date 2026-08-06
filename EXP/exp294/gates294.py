#!/usr/bin/env python3
"""exp294 STEP0 — ゲート G1/G2/G2b/G3(README §8).

G1  flat persistence = 15.9099
G2  アーム standalone(行順ゲート)
G2b X421 の行順が arms_base と一致(メタ特徴を別ファイルから引くので必須)
G3  base 再現 = 6.3134
G3b 自作 run_blend_nested(stack なし)が exp287 run_blend と bit 一致

出力: artifacts/gates294.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
from common294 import (ARM_NAMES, ART, E292, EXPECT_BASE, EXPECT_FLAT,  # noqa: E402
                       EXPECT_STANDALONE, level_swing, load_arms, rmse, run_blend_nested)

sys.path.insert(0, str(E.parents[1] / "EXP" / "exp287"))
from blend import run_blend  # noqa: E402


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    arms, t, fold, wells, code = load_arms()
    nw = int(code.max()) + 1
    out = {"gates": {}, "standalone": {}}

    # ---- G1
    flat = rmse(np.zeros_like(t), t)
    out["gates"]["G1_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G1 失敗: {flat}"
    print(f"[G1] flat={flat:.4f} OK", flush=True)

    # ---- G2
    for k in ARM_NAMES:
        out["standalone"][k] = rmse(arms[k], t)
    for k, exp in EXPECT_STANDALONE.items():
        assert abs(out["standalone"][k] - exp) < 5e-4, f"G2 失敗 {k}: {out['standalone'][k]}"
    print("[G2] " + " / ".join(f"{k}={v:.4f}" for k, v in out["standalone"].items()) + " OK",
          flush=True)

    # ---- G2b 行順
    y421 = np.load(E292 / "artifacts" / "y421.npy")
    w421 = np.load(E292 / "artifacts" / "well421.npy").astype(str)
    f421 = np.load(E292 / "artifacts" / "fold421.npy")
    chk = {"n_equal": bool(len(y421) == len(t)),
           "y_max_absdiff": float(np.max(np.abs(y421.astype(np.float64) - t))),
           "well_equal": bool((w421 == wells).all()),
           "fold_equal": bool((f421.astype(np.int8) == fold).all())}
    out["gates"]["G2b_roworder"] = chk
    assert chk["n_equal"] and chk["y_max_absdiff"] == 0.0 and chk["well_equal"] and chk["fold_equal"], \
        f"G2b 失敗: {chk}"
    print(f"[G2b] X421 行順一致 OK (y max|Δ|={chk['y_max_absdiff']})", flush=True)

    # ---- G3 / G3b
    cols = [arms[k] for k in ARM_NAMES]
    r_ref, p_ref = run_blend(cols, t, fold, winsor=True, cubic=True)
    r_new, p_new = run_blend_nested(cols, None, t, fold)
    d = float(np.max(np.abs(p_ref - p_new)))
    out["gates"]["G3_base_cv"] = r_ref["cv"]
    out["gates"]["G3b_nested_driver_maxdiff"] = d
    out["base"] = {"cv": r_ref["cv"], "fold_rmse": r_ref["fold_rmse"],
                   "weights": dict(zip(ARM_NAMES, np.round(np.mean(r_ref["held_weights"], 0), 4).tolist())),
                   **level_swing(p_ref, t, code, nw)}
    assert abs(r_ref["cv"] - EXPECT_BASE) < 2e-3, f"G3 失敗: {r_ref['cv']}"
    assert d < 1e-12, f"G3b 失敗(自作ドライバが不一致): {d}"
    print(f"[G3] base CV={r_ref['cv']:.4f} OK / [G3b] 自作ドライバ max|Δ|={d:.2e} OK", flush=True)
    print(f"[base] level_mse={out['base']['level_mse']:.4f} swing_mse={out['base']['swing_mse']:.4f} "
          f"w={out['base']['weights']}", flush=True)

    np.save(ART / "oof_base_v5.npy", p_ref.astype(np.float64))
    (ART / "gates294.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART/'gates294.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
