#!/usr/bin/env python3
"""exp294 — 負のコントロール G6(README §8)。配管のリーク検出.

G6-perm : L2 の**学習目的変数だけ**を全行シャッフルした y に差し替える(L3 は本物の y)。
          スタッカ列は無情報のはず → F-A の Δ ≈ 0 / 重み ≈ 0。
G6-noise: メタ特徴を同形状の iid ガウスに差し替える(y は本物)。
          → 汎化する情報はゼロ。C(cheap)なら in-fold 過適合が重みを取りうる = 楽観の検出器。

判定: **N(nested)は必ず Δ ≥ −MDE(−0.0132)**。これを割ったら nested crossfit がリークしている。

出力: artifacts/nullctl294.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
from common294 import (ARM_NAMES, ART, EXPECT_BASE, N_FOLD, cheap_stack,  # noqa: E402
                       col_subset, level_swing, load_arms, load_meta, nested_stack,
                       rmse, run_blend_nested)
from stack294 import make_lgbm  # noqa: E402

MDE = 0.0132


def main() -> int:
    arms, t, fold, wells, code = load_arms()
    n, nw = len(t), int(code.max()) + 1
    M, cols, groups = load_meta()
    sub = col_subset(cols, groups, "x3")
    X = np.ascontiguousarray(np.asarray(M)[:, sub])
    A = np.vstack([arms[k] for k in ARM_NAMES]).astype(np.float64)
    arm_cols = [arms[k] for k in ARM_NAMES]
    rng = np.random.default_rng(0)
    out = {}

    cases = {
        "G6perm": ("y を全行シャッフル(L2 の目的変数のみ)", X, t[rng.permutation(n)]),
        "G6noise": ("メタ特徴を iid ガウスに差替", None, t),
    }
    for name, (desc, Xc, yc) in cases.items():
        if Xc is None:
            Xc = rng.standard_normal((n, X.shape[1])).astype(np.float32)
        for mode in ("C", "N"):
            log = {}
            fp = make_lgbm(Xc, yc, code, 42, False, A, log)
            t0 = time.time()
            print(f"[{name}|{mode}] {desc} 開始", flush=True)
            if mode == "C":
                col = cheap_stack(fp, fold, n, tag=name, verbose=False)
                sbf = [col] * N_FOLD
            else:
                sbf, _ = nested_stack(fp, fold, code, n, tag=name, verbose=False)
            r, p = run_blend_nested(arm_cols, sbf, t, fold)
            held = np.empty(n)
            for k in range(N_FOLD):
                held[fold == k] = sbf[k][fold == k]
            out[f"{name}|{mode}"] = {
                "desc": desc, "cv": r["cv"], "delta_base": r["cv"] - EXPECT_BASE,
                "w_stack": float(np.mean(r["held_weights"], axis=0)[-1]),
                "stack_standalone": rmse(held, t),
                "best_iter": log.get("best_iter", []), "sec": round(time.time() - t0, 1),
                **level_swing(p, t, code, nw)}
            v = out[f"{name}|{mode}"]
            print(f"[{name}|{mode}] CV={v['cv']:.4f} (Δ{v['delta_base']:+.4f}) "
                  f"w_stack={v['w_stack']:.4f} 単体={v['stack_standalone']:.3f} "
                  f"best_iter={v['best_iter'][:5]} ({v['sec']}s)", flush=True)
        del Xc

    ok = all(out[f"{k}|N"]["delta_base"] >= -MDE for k in cases)
    out["G6_verdict"] = {"nested_no_leak": bool(ok), "mde": MDE}
    (ART / "nullctl294.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[G6] nested にリーク無し = {ok}\n[ok] {ART/'nullctl294.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
