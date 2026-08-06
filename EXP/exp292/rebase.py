#!/usr/bin/env python3
"""exp292 STEP0b — base を取り直す(4アーム avg_argmin P3 = 6.4808 の再現).

exp287 の提出値は 6.4932(SDF = avg_argmin_sg)だが、exp287 §6-6 の追試で
savgol を外した `avg_argmin` が 6.4808 と上回ることが判明している。
新規アームの利得を古い base に対して測ると 0.012 過大評価になるので、
本 exp の base は 6.4808 に取り直す。

同時に検証ゲート G1/G2/G6 を通す。線形層は exp287/blend.py を **import して使う**
(fork しない = 交絡防止。exp282 が exp276 train_modelb.py を呼んだのと同じ作法)。

出力: artifacts/base.json, artifacts/arms_base.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend  # noqa: E402

CANON = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729" / "frozen_oof" / "canonical_compact.npz"

# 検証ゲートの期待値(exp287 EXPECT_STANDALONE / EXPECT_FLAT を流用)
EXPECT_STANDALONE = {"modelb": 6.7735, "warp": 11.0542, "hmm": 11.0444}
EXPECT_FLAT = 15.9099
EXPECT_BASE = 6.4808          # exp287 §6-6 の追試値
BASE_TOL = 0.002              # G6


def load_arms():
    """exp287/blend.py::main() と同一の読み込み手順(行順ずれを持ち込まない)."""
    can = np.load(CANON)
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)
    wells = can["wells"].astype(str)

    modelb = np.load(REPO / "EXP/exp276/artifacts/modelb/geo_v5na/oof.npy").astype(np.float64)
    wo = np.load(REPO / "EXP/exp271/oof_raw_geo.npz")
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(REPO / "EXP/exp223/cv773_hmm.npz")
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    sdf = np.load(REPO / "EXP/exp284/artifacts/arm284_canonical.npz")["e284_avg_argmin"].astype(np.float64)
    return t, fold, wells, {"modelb": modelb, "warp": warp, "hmm": hmm, "sdf": sdf}


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    t, fold, wells, arms = load_arms()
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731

    out = {"gates": {}, "standalone": {}, "base": {}}

    # ---- G1 行順(flat persistence)
    flat = rmse(np.zeros_like(t))
    out["gates"]["G1_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G1 失敗: flat={flat:.4f} != {EXPECT_FLAT}"
    print(f"[G1] flat persistence = {flat:.4f}  OK", flush=True)

    # ---- G2 既存アーム standalone
    for k, v in arms.items():
        out["standalone"][k] = rmse(v)
    for k, exp in EXPECT_STANDALONE.items():
        got = out["standalone"][k]
        assert abs(got - exp) < 5e-4, f"G2 失敗 {k}: {got:.4f} != {exp}"
    print("[G2] standalone " + " / ".join(f"{k}={v:.4f}" for k, v in out["standalone"].items()) + "  OK", flush=True)

    # ---- G9 fold 同一性
    nw = len(set(wells.tolist()))
    sizes = {int(f): int((fold == f).sum()) for f in range(5)}
    out["gates"]["G9_wells"] = nw
    out["gates"]["G9_fold_sizes"] = sizes
    assert nw == 773, f"G9 失敗: wells={nw}"
    print(f"[G9] wells=773 fold_sizes={sizes}  OK", flush=True)

    # ---- G6 base 再現(4アーム P3 = winsor + 奇3次)
    order = ["modelb", "warp", "hmm", "sdf"]
    r, pred = run_blend([arms[k] for k in order], t, fold, winsor=True, cubic=True)
    out["base"] = {"arm_order": order, "cv": r["cv"], "fold_rmse": r["fold_rmse"],
                   "held_weights": r["held_weights"], "fullfit_weights": r["fullfit_weights"],
                   "fullfit_cubic": r["fullfit_cubic"]}
    w = np.mean(r["held_weights"], axis=0)
    print(f"[G6] base(avg_argmin, P3) CV = {r['cv']:.4f}  (期待 {EXPECT_BASE})", flush=True)
    print("     w(mean) = " + " / ".join(f"{k}={x:.4f}" for k, x in zip(order, w)), flush=True)
    print(f"     fold = {np.round(r['fold_rmse'], 4).tolist()}", flush=True)
    ok = abs(r["cv"] - EXPECT_BASE) < BASE_TOL
    out["gates"]["G6_base_ok"] = bool(ok)
    out["gates"]["G6_base_delta"] = r["cv"] - EXPECT_BASE

    np.savez_compressed(ART / "arms_base.npz", truth=t, folds=fold, wells=wells,
                        base_pred=pred, **arms)
    (ART / "base.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART/'base.json'} / {ART/'arms_base.npz'}")
    if not ok:
        print(f"★G6 不一致: Δ={r['cv']-EXPECT_BASE:+.4f}(tol {BASE_TOL})", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
