"""exp297 — **exp293 F6(6アーム)** の最終層線形ブレンドに **C354** を第7アームとして加える。

線形層は [exp287/blend.py](../exp287/blend.py) の `run_blend` を **import して使う**(fork しない)。
C354 以外のアーム・後処理(row-wise winsor κ=1.25 → 非負和1 凸重み → 奇3次)・fold は 1 バイトも変えない。

  F6 = modelb441 + warp + hmm + sdf + tabm + m2       … base 6.0744(exp293 = 過去最良 CV)
  B1 = F6 + **C354**                                  … ★主処置(7アーム)
  B2 = F6 − modelb441 + **C354**                      … 副次(置換型 6アーム)

C354 = yiyu チーム `FG2_NUPF_A2_M2`(354特徴 LightGBM, 単体 773CV 6.9715)。
  出所: yiyu_/ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729/frozen_oof/d_strict_oof.npy
  sha256 ce3828f963f3ec322e0f7733287531d576d47ad6814c137c9357a79fc0fe61ee

★ exp296 との差は base のみ(V5→F6)。ハーネス・ゲート・乱数種以外は同一構造。
出力: artifacts/blend297.json / artifacts/rho297.csv
"""
from __future__ import annotations

import hashlib
import json
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
E292 = REPO / "EXP" / "exp292"
E293 = REPO / "EXP" / "exp293"
YIYU = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, solve_convex, well_bootstrap  # noqa: E402

C354_NPY = YIYU / "frozen_oof" / "d_strict_oof.npy"
C354_SHA = "ce3828f963f3ec322e0f7733287531d576d47ad6814c137c9357a79fc0fe61ee"
CANON_YIYU = YIYU / "frozen_oof" / "canonical_compact.npz"

EXPECT_FLAT = 15.9099
EXPECT_STANDALONE = {"warp": 11.0542, "hmm": 11.0444, "modelb441": 6.4906,
                     "sdf": 7.5081, "tabm": 6.7058, "m2": 9.3354, "c354": 6.9715}
EXPECT_BASE = {"F6": 6.0744}
GRID_STEP = 0.05
N_ROWS = 3_783_989

LADDER = {
    "F6": ["modelb441", "warp", "hmm", "sdf", "tabm", "m2"],
    "B1": ["modelb441", "warp", "hmm", "sdf", "tabm", "m2", "c354"],
    "B2": ["warp", "hmm", "sdf", "tabm", "m2", "c354"],
}
MAIN, BASE = "B1", "F6"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_arms():
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    A = {
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        "sdf": base["sdf"].astype(np.float64),
        "modelb441": np.load(E293 / "artifacts/modelb/arm_upf_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
        "c354": np.load(C354_NPY).astype(np.float64).ravel(),
    }
    return A, t, fold, wells


def well_level(res: np.ndarray, codes: np.ndarray, nw: int) -> np.ndarray:
    s = np.bincount(codes, weights=res, minlength=nw)
    c = np.maximum(np.bincount(codes, minlength=nw).astype(np.float64), 1.0)
    return s / c


def grid_vs_slsqp(arms, t, step=GRID_STEP):
    """凸(奇3次なし)目的で グリッド全列挙 と SLSQP を突合する.

    ★[[simplex-grid-must-be-cross-checked-with-slsqp]]: 判定は座標でなく**目的関数値**
    (6-7 アームでは平坦方向があり座標一致は成立しない — exp292 §15-4 / exp293 G4)。
    """
    A = np.vstack(arms).astype(np.float64)
    r = A - t[None, :]
    C = (r @ r.T) / A.shape[1]
    w_slsqp = solve_convex(C)
    k, n = A.shape[0], int(round(1.0 / step))
    W = np.array([[c.count(i) for i in range(k)]
                  for c in combinations_with_replacement(range(k), n)], dtype=np.float64) * step
    obj = np.einsum("ij,jk,ik->i", W, C, W)
    j = int(np.argmin(obj))
    return {"step": step, "n_grid": int(len(W)),
            "slsqp_w": w_slsqp.tolist(), "grid_w": W[j].tolist(),
            "mse_slsqp": float(w_slsqp @ C @ w_slsqp), "mse_grid": float(obj[j]),
            "obj_gap": float(w_slsqp @ C @ w_slsqp - obj[j])}


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    A, t, fold, wells = load_arms()
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731
    out: dict = {"gates": {}, "standalone": {}, "blend": {}, "bootstrap": {}, "grid": {}}

    # ------------------------------------------------ G1-G4 ゲート
    flat = rmse(np.zeros_like(t))
    out["gates"]["G1_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G1 失敗: flat={flat}"

    got_sha = sha256(C354_NPY)
    out["gates"]["G2_c354_sha256"] = got_sha
    assert got_sha == C354_SHA, f"G2 失敗: C354 sha {got_sha}"
    assert A["c354"].shape == (N_ROWS,), f"G2 失敗: C354 shape {A['c354'].shape}"
    assert np.isfinite(A["c354"]).all(), "G2 失敗: C354 に非有限値"

    zy = np.load(CANON_YIYU)
    same_t = bool(np.allclose(zy["truth"].astype(np.float64), t, atol=1e-6))
    same_f = bool((zy["folds"].astype(np.int8) == fold).all())
    out["gates"]["G3_canonical_truth_match"] = same_t
    out["gates"]["G3_canonical_fold_match"] = same_f
    assert same_t and same_f, "G3 失敗: yiyu canonical と truth/fold が不一致"

    for k, exp in EXPECT_STANDALONE.items():
        got = rmse(A[k])
        out["standalone"][k] = got
        assert abs(got - exp) < 5e-4, f"G4 失敗 {k}: {got:.4f} != {exp}"
    print(f"[G1] flat={flat:.4f}  [G2] C354 sha/shape OK  [G3] canonical 一致  [G4] standalone OK", flush=True)
    print("\n=== standalone (773 honest CV, geo fold) ===")
    for k, v in out["standalone"].items():
        print(f"  {k:10s} {v:8.4f}")

    # ------------------------------------------------ ρ / ρ_level
    uw, codes = np.unique(wells, return_inverse=True)
    nw = len(uw)
    names = ["modelb441", "warp", "hmm", "sdf", "tabm", "m2", "c354"]
    res = {k: A[k] - t for k in names}
    wl = {k: well_level(res[k], codes, nw) for k in names}
    rho = pd.DataFrame([[float(np.corrcoef(res[a], res[b])[0, 1]) for b in names] for a in names],
                       index=names, columns=names)
    rho_l = pd.DataFrame([[float(np.corrcoef(wl[a], wl[b])[0, 1]) for b in names] for a in names],
                         index=names, columns=names)
    rho.round(4).to_csv(ART / "rho297.csv")
    rho_l.round(4).to_csv(ART / "rho_level297.csv")
    out["rho_row"] = {a: {b: round(float(rho.loc[a, b]), 4) for b in names} for a in names}
    out["rho_level"] = {a: {b: round(float(rho_l.loc[a, b]), 4) for b in names} for a in names}
    print("\n=== 残差相関(行単位) C354 vs 既存アーム ===")
    for b in names[:-1]:
        print(f"  c354 - {b:10s} row={rho.loc['c354', b]:6.3f}  level={rho_l.loc['c354', b]:6.3f}")

    # ------------------------------------------------ ブレンド
    preds = {}
    print("\n=== ブレンド(winsor κ=1.25 → 凸重み → 奇3次, held-fold crossfit) ===")
    for tag, keys in LADDER.items():
        r, p = run_blend([A[k] for k in keys], t, fold, winsor=True, cubic=True)
        preds[tag] = p
        w = np.mean(np.array(r["held_weights"]), axis=0)
        assert abs(float(w.sum()) - 1.0) < 1e-9 and (w >= -1e-12).all(), f"G5 失敗 {tag}: Σw={w.sum()}"
        out["blend"][tag] = {
            "arms": keys, "cv": r["cv"], "fold_rmse": r["fold_rmse"],
            "held_weights_mean": {k: round(float(x), 4) for k, x in zip(keys, w)},
            "held_weights": r["held_weights"], "held_cubic": r["held_cubic"],
            "fullfit_weights": {k: round(float(x), 6) for k, x in zip(keys, r["fullfit_weights"])},
            "fullfit_cubic": r["fullfit_cubic"],
        }
        print(f"  {tag:3s} CV={r['cv']:8.4f}  w=" + str({k: round(float(x), 3) for k, x in zip(keys, w)}))
    for tag, exp in EXPECT_BASE.items():
        got = out["blend"][tag]["cv"]
        assert abs(got - exp) < 2e-3, f"G6 失敗 {tag}: {got:.4f} != {exp}"
    print(f"[G6] base 再現 OK (F6={out['blend']['F6']['cv']:.4f})", flush=True)

    # ------------------------------------------------ grid × SLSQP
    for tag in (BASE, MAIN):
        out["grid"][tag] = grid_vs_slsqp([A[k] for k in LADDER[tag]], t)
        g = out["grid"][tag]
        print(f"[G7] {tag} grid(step {g['step']}, {g['n_grid']} pts) mse={g['mse_grid']:.6f} "
              f"vs SLSQP {g['mse_slsqp']:.6f}  gap={g['obj_gap']:+.2e}")
        assert g["obj_gap"] < 1e-4, f"G7 失敗 {tag}: SLSQP がグリッドに負けた"

    # ------------------------------------------------ 井単位 paired bootstrap
    for tag in LADDER:
        if tag == BASE:
            continue
        b = well_bootstrap(preds[tag], preds[BASE], t, wells, n_boot=2000, seed=297)
        b["delta_point"] = out["blend"][tag]["cv"] - out["blend"][BASE]["cv"]
        out["bootstrap"][f"{tag}_vs_{BASE}"] = b
        print(f"\n=== 井単位 paired bootstrap {tag} vs {BASE} (2000回) ===")
        print(f"  Δ点推定 {b['delta_point']:+.4f} / CI90 [{b['delta_p05']:+.4f}, {b['delta_p95']:+.4f}] "
              f"/ P(改善)={b['p_improve']:.4f}")

    # ------------------------------------------------ LB 感度(gap モデル)
    w_eff = out["blend"][MAIN]["held_weights_mean"]["c354"]
    gap_old = -0.117   # exp293 の実測 LB−CV
    out["lb_sensitivity"] = {
        "w_eff_c354": w_eff, "gap_old_exp293": gap_old,
        "delta_cv": out["blend"][MAIN]["cv"] - out["blend"][BASE]["cv"],
        "table": [{"gap_c354": g,
                   "gap_new": (1 - w_eff) * gap_old + w_eff * g,
                   "lb_pred": out["blend"][MAIN]["cv"] + (1 - w_eff) * gap_old + w_eff * g}
                  for g in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0)]}
    print("\n=== LB 感度(gap_c354 は未知 = 未提出) ===")
    print(f"  w_eff(C354)={w_eff:.4f} / ΔCV={out['lb_sensitivity']['delta_cv']:+.4f}")
    for r in out["lb_sensitivity"]["table"]:
        print(f"    gap_C354={r['gap_c354']:+.2f} → gap_new={r['gap_new']:+.3f} / LB予測 {r['lb_pred']:.3f}")

    (ART / "blend297.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    np.save(ART / "oof_B1.npy", preds[MAIN].astype(np.float32))
    print(f"\n★ 主処置 {MAIN}: {out['blend'][BASE]['cv']:.4f} → {out['blend'][MAIN]['cv']:.4f} "
          f"({out['lb_sensitivity']['delta_cv']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
