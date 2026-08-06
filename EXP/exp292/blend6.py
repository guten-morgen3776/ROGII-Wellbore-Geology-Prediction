#!/usr/bin/env python3
"""exp292 STEP4 — 6アーム線形ブレンド(§12 のラダー).

アーム = ModelB / WARP / HMM / CNN-SDF(既存4)+ **TabM** + **Ridge**(新2)。
線形層は [exp287/blend.py](../exp287/blend.py) を **import して使う**(fork しない = 交絡防止)。
後処理 = row-wise winsor(κ=1.25)→ 非負・和1 の凸重み → 奇3次。すべて held-fold crossfit。

ラダー(§12):
  V0   4アーム                         = base 6.4808
  A1   V0 + Ridge(421)
  A2   V0 + Ridge(407 = dup除去)        ← §5 の対照
  B1   V0 + TabM(s42)
  B1m  V0 + TabM(seed42/43 平均)        ← multi-seed
  C1   V0 + TabM(平均) + Ridge(421)     ★本命の6アーム
  C1a  V0 + TabM(s42)   + Ridge(421)    ← seed 平均の寄与を切り分ける対照

検証(§9):
  G1 flat=15.9099 / G2 既存アーム standalone / G6 base=6.4808
  G7 グリッド x SLSQP 突合(★6アームなので step は 0.02。exp287 の 0.005 は 6次元だと 2.7e9 点で不可)
  G8 重み和 = 1 かつ全 w >= 0
  + 井単位 paired bootstrap(2000回)と seed σ

出力: artifacts/blend6.json / exp292_blend6.png
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, solve_weights  # noqa: E402

BASE_ARMS = ["modelb", "warp", "hmm", "sdf"]
EXPECT_STANDALONE = {"modelb": 6.7735, "warp": 11.0542, "hmm": 11.0444}
EXPECT_FLAT = 15.9099
EXPECT_BASE = 6.4808


# ------------------------------------------------------------------ ゲート


def simplex_grid(n_arms: int, step: float):
    """和1・非負の格子点を全列挙(stars and bars)."""
    m = int(round(1.0 / step))
    for cut in combinations(range(m + n_arms - 1), n_arms - 1):
        prev, w = -1, []
        for c in cut:
            w.append(c - prev - 1)
            prev = c
        w.append(m + n_arms - 2 - prev)
        yield np.asarray(w, np.float64) / m


def grid_vs_slsqp(arms, t, step=0.02):
    """★[[simplex-grid-must-be-cross-checked-with-slsqp]](重み和 0.99 バグ)の検出用."""
    A = np.vstack(arms).astype(np.float64)
    res = A - t[None, :]
    C = (res @ res.T) / A.shape[1]
    n = C.shape[0]
    r = minimize(lambda w: float(w @ C @ w), np.full(n, 1.0 / n), jac=lambda w: 2.0 * C @ w,
                 method="SLSQP", bounds=[(0.0, 1.0)] * n,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                              "jac": lambda w: np.ones(n)}, options={"maxiter": 1000, "ftol": 1e-14})
    W = np.array(list(simplex_grid(n, step)))
    mse = np.einsum("ij,jk,ik->i", W, C, W)
    i = int(np.argmin(mse))
    return {"n_grid": int(len(W)), "step": step, "slsqp": r.x.tolist(),
            "grid": W[i].tolist(), "mse_slsqp": float(r.fun), "mse_grid": float(mse[i]),
            "absdiff": float(np.max(np.abs(r.x - W[i]))), "coord_tol": step / 2 + 1e-9,
            "rel_mse_gap": float(abs(r.fun - mse[i]) / mse[i])}


def well_bootstrap(pred, ref, t, wells, n_boot=2000, seed=0):
    uw, code = np.unique(wells, return_inverse=True)
    nw = len(uw)
    se_p = np.bincount(code, weights=(pred - t) ** 2, minlength=nw)
    se_r = np.bincount(code, weights=(ref - t) ** 2, minlength=nw)
    cnt = np.bincount(code, minlength=nw).astype(np.float64)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, nw, nw)
        d[b] = np.sqrt(se_p[s].sum() / cnt[s].sum()) - np.sqrt(se_r[s].sum() / cnt[s].sum())
    return {"delta_p05": float(np.percentile(d, 5)), "delta_p50": float(np.percentile(d, 50)),
            "delta_p95": float(np.percentile(d, 95)), "p_improve": float((d < 0).mean())}


# ------------------------------------------------------------------ main


def main() -> int:
    base = np.load(ART / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    arms = {k: base[k].astype(np.float64) for k in BASE_ARMS}
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731

    ridge421 = np.load(ART / "oof_ridge421.npy").astype(np.float64)
    ridge407 = np.load(ART / "oof_ridge397.npy").astype(np.float64)   # tag は 397 だが実 p=407
    tabm42 = np.load(ART / "oof_tabm421_s42.npy").astype(np.float64)
    tabm43 = np.load(ART / "oof_tabm421_s43.npy").astype(np.float64)
    tabm_m = 0.5 * (tabm42 + tabm43)

    out = {"gates": {}, "standalone": {}, "ladder": {}, "checks": {}}

    # ---- G1 / G2
    flat = rmse(np.zeros_like(t))
    out["gates"]["G1_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G1 失敗: {flat}"
    for k, v in arms.items():
        out["standalone"][k] = rmse(v)
    for k, exp in EXPECT_STANDALONE.items():
        assert abs(out["standalone"][k] - exp) < 5e-4, f"G2 失敗 {k}: {out['standalone'][k]}"
    for nm, v in [("ridge421", ridge421), ("ridge407", ridge407), ("tabm_s42", tabm42),
                  ("tabm_s43", tabm43), ("tabm_mean", tabm_m)]:
        out["standalone"][nm] = rmse(v)
    print("[G1] flat=%.4f OK" % flat, flush=True)
    print("[G2] " + " / ".join(f"{k}={v:.4f}" for k, v in out["standalone"].items()), flush=True)

    # ---- ラダー
    B = [arms[k] for k in BASE_ARMS]
    LADDER = {
        "V0":  (B, BASE_ARMS),
        "A1":  (B + [ridge421], BASE_ARMS + ["ridge421"]),
        "A2":  (B + [ridge407], BASE_ARMS + ["ridge407"]),
        "B1":  (B + [tabm42], BASE_ARMS + ["tabm_s42"]),
        "B1m": (B + [tabm_m], BASE_ARMS + ["tabm_mean"]),
        "C1a": (B + [tabm42, ridge421], BASE_ARMS + ["tabm_s42", "ridge421"]),
        "C1":  (B + [tabm_m, ridge421], BASE_ARMS + ["tabm_mean", "ridge421"]),
        "C2":  (B + [tabm_m, ridge407], BASE_ARMS + ["tabm_mean", "ridge407"]),
    }
    preds = {}
    for key, (aa, names) in LADDER.items():
        r, p = run_blend(aa, t, fold, winsor=True, cubic=True)
        w = np.mean(r["held_weights"], axis=0)
        preds[key] = p
        out["ladder"][key] = {"n_arms": len(aa), "arms": names, "cv": r["cv"],
                              "delta_base": r["cv"] - EXPECT_BASE,
                              "fold_rmse": r["fold_rmse"],
                              "weights": dict(zip(names, np.round(w, 4).tolist())),
                              "fullfit_weights": r["fullfit_weights"],
                              "fullfit_cubic": r["fullfit_cubic"]}
        print(f"[{key:4s}] {len(aa)}arm CV={r['cv']:.4f} (Δ{r['cv']-EXPECT_BASE:+.4f})  "
              f"w={dict(zip(names, np.round(w,3)))}", flush=True)

    # ---- G6 base 再現
    ok6 = abs(out["ladder"]["V0"]["cv"] - EXPECT_BASE) < 2e-3
    out["gates"]["G6_base_ok"] = bool(ok6)
    assert ok6, f"G6 失敗: V0={out['ladder']['V0']['cv']}"

    # ---- G7 グリッド x SLSQP(本命 C1)/ G8 重み和
    gc = grid_vs_slsqp(LADDER["C1"][0], t, step=0.02)
    out["checks"]["G7_grid_vs_slsqp"] = gc
    print(f"[G7] grid({gc['n_grid']:,}点, step={gc['step']}) vs SLSQP: "
          f"mse {gc['mse_slsqp']:.6f} / {gc['mse_grid']:.6f}(相対差 {gc['rel_mse_gap']:.2e})  "
          f"座標 |Δ|={gc['absdiff']:.4f}(参考, tol {gc['coord_tol']:.3f})", flush=True)
    # ★判定は**目的関数**で行う。座標一致は判定に使わない。
    #   このゲートの目的は [[simplex-grid-must-be-cross-checked-with-slsqp]](重み和 0.99 バグ)の検出。
    #   6アームでは Ridge の重みが ~0 に潰れて目的関数が平坦方向を持つため、
    #   MSE が同値でも argmin 座標は step より大きく離れうる(実測 |Δ|=0.0153 > step/2=0.010)。
    #   exp287 の 4アームでは平坦方向が無く座標基準が通っていたが、6アームでは成立しない。
    assert gc["mse_slsqp"] <= gc["mse_grid"] + 1e-9, f"G7 失敗(SLSQP が grid に負けた): {gc}"
    assert gc["rel_mse_gap"] < 1e-3, f"G7 失敗(目的関数が乖離): {gc}"
    if gc["absdiff"] > gc["coord_tol"]:
        print(f"  ⚠座標は step/2 を超えるが目的関数は一致(相対差 {gc['rel_mse_gap']:.2e})"
              f" = 平坦方向の存在。重み解釈時は注意", flush=True)
    for key, v in out["ladder"].items():
        w = np.array(v["fullfit_weights"])
        assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all(), f"G8 失敗 {key}: {w}"
    out["gates"]["G8_weights_ok"] = True
    print("[G8] 全ラダーで Σw=1・w>=0 OK", flush=True)

    # ---- 井単位 paired bootstrap(C1 vs V0、および C1 vs B1m)
    for nm, ref in [("C1_vs_V0", "V0"), ("C1_vs_B1m", "B1m"), ("B1m_vs_V0", "V0"),
                    ("A1_vs_V0", "V0")]:
        tgt = nm.split("_vs_")[0]
        out["checks"][f"boot_{nm}"] = well_bootstrap(preds[tgt], preds[ref], t, wells)
        b = out["checks"][f"boot_{nm}"]
        print(f"[boot] {nm:12s} Δ p05/p50/p95 = {b['delta_p05']:+.4f}/{b['delta_p50']:+.4f}/"
              f"{b['delta_p95']:+.4f}  P(改善)={b['p_improve']:.3f}", flush=True)

    # ---- seed σ(TabM を s42 / s43 で入れ替えた C1)
    cvs = []
    for tv in (tabm42, tabm43):
        r, _ = run_blend(B + [tv, ridge421], t, fold, winsor=True, cubic=True)
        cvs.append(r["cv"])
    out["checks"]["seed_sigma_C1a"] = {"cvs": cvs, "range": float(abs(cvs[0] - cvs[1]))}
    print(f"[seed] C1(TabM を s42/s43 で差替)= {np.round(cvs,4).tolist()}  "
          f"幅={abs(cvs[0]-cvs[1]):.4f}", flush=True)

    (ART / "blend6.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    np.save(ART / "oof_blend6_C1.npy", preds["C1"].astype(np.float32))
    best = min(out["ladder"].items(), key=lambda kv: kv[1]["cv"])
    print(f"\n[ok] {ART/'blend6.json'}\n[best] {best[0]} = {best[1]['cv']:.4f} "
          f"(base {EXPECT_BASE} から {best[1]['delta_base']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
