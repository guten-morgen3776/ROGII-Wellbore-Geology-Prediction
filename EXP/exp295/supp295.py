"""exp295 / STEP 4 — 補足解析。

問い:
  Q1 なぜ **avg2b(v3.1 を捨てた2本)** が **avg3** より blend で強いのか
     → 仮説: [exp289](../exp289/README.md) ModelB は `--features v5na` で作られており、
       411列の SDF 43列の源は [exp285](../exp285/README.md) の記述どおり `exp264_argmin` = **v3.1**。
       つまり **v3.1 は既に ModelB の中に入っている** → 線形アームで v3.1 を混ぜるほど二重計上になる。
       検証: ρ_level(ModelB, v31) > ρ_level(ModelB, v351) > ρ_level(ModelB, v37) が成り立つか。
  Q2 avg2b と avg3 の差は統計的に本物か(井単位 paired bootstrap の直接対決)。
  Q3 「3版化の効果」と「どの draw を選ぶかの効果」はどちらが大きいか。

出力: artifacts/supp295.json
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
E293 = REPO / "EXP" / "exp293"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, well_bootstrap  # noqa: E402

LADDER = {
    "V5": ["modelb", "warp", "hmm", "sdf", "tabm"],
    "F6": ["modelb441", "warp", "hmm", "sdf", "tabm", "m2"],
}
CAND = {"avg2": "e295_avg2_argmin", "avg3": "e295_avg3_argmin",
        "avg2b": "e295_avg2b_argmin", "avg2c": "e295_avg2c_argmin",
        "v31": "e295_v31_argmin", "v351": "e295_v351_argmin", "v37": "e295_v37_argmin"}


def well_level(res, codes, nw):
    s = np.bincount(codes, weights=res, minlength=nw)
    c = np.maximum(np.bincount(codes, minlength=nw).astype(np.float64), 1)
    return s / c


def main() -> int:
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    A = {
        "warp": base["warp"].astype(np.float64), "hmm": base["hmm"].astype(np.float64),
        "modelb": np.load(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy").astype(np.float64),
        "modelb441": np.load(E293 / "artifacts/modelb/arm_upf_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
    }
    z = np.load(ART / "arm295_canonical.npz")
    S = {k: z[v].astype(np.float64) for k, v in CAND.items()}
    uw, codes = np.unique(wells, return_inverse=True)
    nw = len(uw)
    out = {}

    # ---- Q1: 単独版 × 既存アームの ρ_level(v3.1 が一番相関しているか)
    peers = ["modelb", "modelb441", "tabm", "warp", "hmm", "m2"]
    lp = {p: well_level(A[p] - t, codes, nw) for p in peers}
    q1 = {}
    for v in ("v31", "v351", "v37"):
        lv = well_level(S[v] - t, codes, nw)
        q1[v] = {p: float(np.corrcoef(lv, lp[p])[0, 1]) for p in peers}
    out["Q1_rho_level_singles"] = q1
    print("=== Q1: 単独版 × 既存アーム ρ_level(★v3.1 が最も相関しているか) ===")
    print(f"  {'ver':6s} " + " ".join(f"{p:>10s}" for p in peers))
    for v in ("v31", "v351", "v37"):
        print(f"  {v:6s} " + " ".join(f"{q1[v][p]:10.4f}" for p in peers))
    ok = q1["v31"]["modelb"] > q1["v351"]["modelb"] > q1["v37"]["modelb"]
    out["Q1_hypothesis_v31_most_correlated"] = bool(ok)
    print(f"  ★仮説「v31 > v351 > v37」(vs modelb): {'成立' if ok else '不成立'}")

    # ---- Q2/Q3: ブレンド head-to-head
    preds, cvs = {}, {}
    for lad, names in LADDER.items():
        for k, sv in S.items():
            r, p = run_blend([sv if n == "sdf" else A[n] for n in names], t, fold, True, True)
            preds[f"{lad}|{k}"] = p
            cvs[f"{lad}|{k}"] = r["cv"]
    out["cv"] = cvs

    print("\n=== Q2: avg2b vs avg3 の直接対決(井単位 paired bootstrap、負なら avg2b が良い) ===")
    q2 = {}
    for lad in LADDER:
        b = well_bootstrap(preds[f"{lad}|avg2b"], preds[f"{lad}|avg3"], t, wells, 2000, 0)
        q2[lad] = b
        print(f"  [{lad}] avg2b({cvs[f'{lad}|avg2b']:.4f}) − avg3({cvs[f'{lad}|avg3']:.4f}) = "
              f"{cvs[f'{lad}|avg2b']-cvs[f'{lad}|avg3']:+.4f}  "
              f"p05/p50/p95={b['delta_p05']:+.4f}/{b['delta_p50']:+.4f}/{b['delta_p95']:+.4f}  "
              f"P(avg2b 勝ち)={b['p_improve']:.3f}")
    out["Q2_avg2b_vs_avg3"] = q2

    print("\n=== Q3: 「3版化」と「draw 選択」の効果の大きさ比較 ===")
    q3 = {}
    for lad in LADDER:
        c = {k: cvs[f"{lad}|{k}"] for k in S}
        eff_3ver = c["avg3"] - c["avg2"]                      # 3版化の効果
        eff_pick = max(c["avg2"], c["avg2b"], c["avg2c"]) - min(c["avg2"], c["avg2b"], c["avg2c"])
        q3[lad] = {"effect_3version": eff_3ver, "spread_2version_choice": eff_pick,
                   "cv_2ver": {k: c[k] for k in ("avg2", "avg2b", "avg2c")},
                   "cv_avg3": c["avg3"],
                   "ratio": abs(eff_pick / eff_3ver) if eff_3ver else None}
        print(f"  [{lad}] 3版化 Δ = {eff_3ver:+.4f}   |   2本組の選び方の振れ幅 = {eff_pick:.4f}"
              f"  ({abs(eff_pick/eff_3ver):.1f} 倍)")
        print(f"        avg2={c['avg2']:.4f} avg2b={c['avg2b']:.4f} avg2c={c['avg2c']:.4f} "
              f"avg3={c['avg3']:.4f}")
    out["Q3"] = q3

    (ART / "supp295.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART/'supp295.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
