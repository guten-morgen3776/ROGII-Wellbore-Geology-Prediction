#!/usr/bin/env python3
"""exp293 — STEP2 のラダー(F5/F6/G5/G6)を OOF から再生成する.

[blend_m2.py](blend_m2.py) が V5/M6 系を回すのに対し、こちらは **ModelB を差し替えた**系:

  V5  = ModelB 421(exp289 UPF10)      + WARP + HMM + SDF + TabM          … base 6.3134
  M6  = V5 + M2(線形第6アーム)                                            … 6.0990
  F5  = ModelB **441**(v6arm+UPF10)   + WARP + HMM + SDF + TabM          … 6.1839
  F6  = F5 + M2                        ★最良 CV                            … 6.0744
  G5  = ModelB **材料版**(mat_upf)    + WARP + HMM + SDF + TabM          … 6.2840
  G6  = G5 + M2                                                           … 6.1208

線形層は [exp287/blend.py](../exp287/blend.py) の `run_blend` を import して使う(fork しない)。
すべて held-fold crossfit(held fold k の重み・3次係数は他4 fold のみで fit)= strict meta-OOF。

出力: artifacts/blend_f56.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
E292 = REPO / "EXP" / "exp292"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend  # noqa: E402

EXPECT = {"V5": 6.3134, "M6": 6.0990, "F5": 6.1839, "F6": 6.0744, "G5": 6.2840, "G6": 6.1208}
MODELB_COLS = {"modelb": 421, "modelb441": 441, "modelb_mat": 426}


def load_arms():
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    A = {
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        "sdf": base["sdf"].astype(np.float64),
        "modelb": np.load(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy").astype(np.float64),
        "modelb441": np.load(ART / "modelb/arm_upf_s42/oof.npy").astype(np.float64),
        "modelb_mat": np.load(ART / "modelb/mat_upf_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
    }
    return A, t, fold


LADDER = {
    "V5": ["modelb", "warp", "hmm", "sdf", "tabm"],
    "M6": ["modelb", "warp", "hmm", "sdf", "tabm", "m2"],
    "F5": ["modelb441", "warp", "hmm", "sdf", "tabm"],
    "F6": ["modelb441", "warp", "hmm", "sdf", "tabm", "m2"],
    "G5": ["modelb_mat", "warp", "hmm", "sdf", "tabm"],
    "G6": ["modelb_mat", "warp", "hmm", "sdf", "tabm", "m2"],
}


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    A, t, fold = load_arms()
    flat = float(np.sqrt(np.mean(t ** 2)))
    assert abs(flat - 15.9099) < 5e-3, f"行順ゲート失敗: flat={flat}"
    print(f"[gate] flat persistence = {flat:.4f} OK", flush=True)

    out = {}
    for key, names in LADDER.items():
        r, _ = run_blend([A[n] for n in names], t, fold, winsor=True, cubic=True)
        w = np.mean(r["held_weights"], axis=0)
        mb = [n for n in names if n.startswith("modelb")][0]
        out[key] = {"cv": r["cv"], "weights": dict(zip(names, np.round(w, 4).tolist())),
                    "fullfit_weights": r["fullfit_weights"], "fullfit_cubic": r["fullfit_cubic"],
                    "modelb_cols": MODELB_COLS[mb]}
        d = r["cv"] - EXPECT[key]
        print(f"[{key}] CV={r['cv']:.4f} (記録 {EXPECT[key]:.4f} / Δ{d:+.4f})  "
              f"w={dict(zip(names, np.round(w, 3)))}", flush=True)
        assert abs(d) < 1e-3, f"{key} が記録値と不一致: {r['cv']} vs {EXPECT[key]}"

    (ART / "blend_f56.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART / 'blend_f56.json'}")
    print(f"[best] F6 = {out['F6']['cv']:.4f}  (V5 から {out['F6']['cv'] - out['V5']['cv']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
