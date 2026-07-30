#!/usr/bin/env python3
"""exp283 再現ゲート — exp283 の train_modelb.py(exp276 からの additive fork)が、
既存経路 v5na を **bit 一致**で再現することを確認する。

これが通れば「v6* との差は M2 を足したことだけに由来する」と言える。
(exp282 で cell00 が exp276 geo_v5na と bit 一致した実績と同型の検算。)

  python3 check_repro_gate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REF = E.parent / "exp276" / "artifacts" / "modelb" / "geo_v5na"
GOT = E / "artifacts" / "modelb" / "v5na_s42"
REF_RMSE = 6.773527056297426


def main() -> int:
    for p in (REF / "oof.npy", GOT / "oof.npy"):
        if not p.exists():
            print(f"★ まだ無い: {p}")
            return 1
    a = np.load(REF / "oof.npy")
    b = np.load(GOT / "oof.npy")
    print(f"[shape] ref={a.shape} got={b.shape}")
    assert a.shape == b.shape, "行数不一致"
    dmax = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    bit = bool(np.array_equal(a, b))

    ra = json.loads((REF / "summary.json").read_text())
    rb = json.loads((GOT / "summary.json").read_text())
    fa = [r["best_iteration"] for r in ra["folds"] if r["fold"]]
    fb = [r["best_iteration"] for r in rb["folds"] if r["fold"]]
    feat_a = json.loads((REF / "features.json").read_text())
    feat_b = json.loads((GOT / "features.json").read_text())

    print(f"[rmse ] ref={ra['rmse']:.12f}")
    print(f"        got={rb['rmse']:.12f}   delta={rb['rmse']-ra['rmse']:+.3e}")
    print(f"[oof  ] max|Δ|={dmax:.3e}   bit一致={bit}")
    print(f"[iter ] ref={fa}")
    print(f"        got={fb}   一致={fa == fb}")
    print(f"[feats] 列数 ref={len(feat_a)} got={len(feat_b)}  順序込み一致={feat_a == feat_b}")
    if feat_a != feat_b:
        sa, sb = set(feat_a), set(feat_b)
        print(f"        ref のみ: {sorted(sa - sb)[:10]}")
        print(f"        got のみ: {sorted(sb - sa)[:10]}")

    ok = bit and fa == fb and feat_a == feat_b and abs(rb["rmse"] - REF_RMSE) < 1e-9
    print(f"\n★再現ゲート: {'PASS (完全 bit 一致)' if ok else '⚠ FAIL/WARN'}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
