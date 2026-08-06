#!/usr/bin/env python3
"""exp299 STEP2 — `cb441`(ModelB441 と同一特徴の CatBoost)を第7アームとして
exp295 F6×avg2b(773 CV 6.0263)へ足し、773 honest CV を測る.

線形層は [exp287/blend.py](../exp287/blend.py) の `run_blend` を **import して使う**(fork しない)。
後処理 P3 = row-wise winsor(κ=1.25) → 非負・和1 の凸重み → 奇3次、すべて held-fold crossfit。

ラダー:
  F6      = modelb441 + warp + hmm + sdf(avg2b) + tabm + m2       … base 6.0263(exp295 §7-4)
  F7 ★    = F6 + **cb441**
  F6swap  = F6 の modelb441 を cb441 に**置換**(対照)
  F7null  = F6 + 無情報アーム(gauss / perm)  … ★exp294 §13-5 の「無情報アーム基準」

★採否は「base との Δ」ではなく「無情報アーム基準との Δ」で判定する(README §4-3 R2)。

出力: artifacts/blend299.json, artifacts/rho299.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
E292 = REPO / "EXP" / "exp292"
E293 = REPO / "EXP" / "exp293"
E295 = REPO / "EXP" / "exp295"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, solve_convex, well_bootstrap  # noqa: E402

CB_OOF = ART / "modelb_cb" / "cb441_s42" / "oof.npy"

EXPECT_FLAT = 15.9099
EXPECT_STANDALONE = {"warp": 11.0542, "hmm": 11.0444, "modelb441": 6.4906}
EXPECT_BASE = 6.0263          # exp295 §7-4  F6 × avg2b
MDE = 0.0132                  # exp282
NULL_ARM_COST_E294 = 0.0245   # exp294 §13-5(V5 5→6アームでの実測。符号・オーダーの参照値)

BASE_ARMS = ["modelb441", "warp", "hmm", "sdf", "tabm", "m2"]
LADDERS = {
    "F6(base)":       BASE_ARMS,
    "F7(+cb441)★":    BASE_ARMS + ["cb441"],
    "F6swap(cb→mb)":  ["cb441", "warp", "hmm", "sdf", "tabm", "m2"],
    "F7null_gauss":   BASE_ARMS + ["null_gauss"],
    "F7null_perm":    BASE_ARMS + ["null_perm"],
}


def rmse_of(a, t):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))


def well_level(res, codes, nw):
    s = np.bincount(codes, weights=res, minlength=nw)
    c = np.maximum(np.bincount(codes, minlength=nw).astype(np.float64), 1)
    return s / c


def level_swing(pred, t, codes, nw):
    """[[exp282-rmse-hides-level-swing-cancellation]]: RMSE だけで終わらせない."""
    r = pred - t
    lv = well_level(r, codes, nw)
    return {"level_resid": float(np.sqrt(np.mean(lv[codes] ** 2))),
            "swing_resid": float(np.sqrt(np.mean((r - lv[codes]) ** 2)))}


def simplex_grid_best(C, step):
    """単体上のグリッド全列挙で w'Cw を最小化(次元によらず動く再帰版)."""
    n = int(round(1.0 / step))
    k = C.shape[0]
    best = [None, None]

    def rec(i, left, acc):
        if i == k - 1:
            w = np.array(acc + [left], np.float64) * step
            m = float(w @ C @ w)
            if best[0] is None or m < best[0]:
                best[0], best[1] = m, w
            return
        for v in range(left + 1):
            rec(i + 1, left - v, acc + [v])

    rec(0, n, [])
    return best[1], best[0]


def load_arms():
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    z = np.load(E295 / "artifacts" / "arm295_canonical.npz")
    A = {
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        # ★exp295 §8 の採用構成 avg2b = mean(v3.51, v3.7) の map 平均 → argmin
        "sdf": z["e295_avg2b_argmin"].astype(np.float64),
        "modelb441": np.load(E293 / "artifacts/modelb/arm_upf_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
        "cb441": np.load(CB_OOF).astype(np.float64),
    }
    for k, v in A.items():
        assert v.shape == t.shape, f"{k} の行数が違う: {v.shape} vs {t.shape}"
    return A, t, fold, wells


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    assert CB_OOF.exists(), f"CatBoost OOF が無い: {CB_OOF}  先に train_modelb_cb.py を回す"
    A, t, fold, wells = load_arms()
    uw, codes = np.unique(wells, return_inverse=True)
    nw = len(uw)
    out = {"gates": {}, "standalone": {}, "blend": {}, "bootstrap": {}, "rho": {}, "verdict": {}}

    # ---------------- ゲート G3 / G4 / G6 ----------------
    flat = rmse_of(np.zeros_like(t), t)
    out["gates"]["G3_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G3 失敗: flat={flat}"
    for k, exp in EXPECT_STANDALONE.items():
        got = rmse_of(A[k], t)
        ok = abs(got - exp) < 5e-4
        out["gates"][f"G4_{k}"] = {"got": got, "expect": exp, "ok": bool(ok)}
        assert ok, f"G4 行順ゲート失敗 {k}: {got:.4f} != {exp}"
    assert np.isfinite(A["cb441"]).all(), "G6 失敗: cb441 OOF に非有限"
    out["gates"]["G6_cb_finite"] = True
    print(f"[G3] flat={flat:.4f}  [G4] 既存アーム standalone OK  [G6] cb441 OOF 全行有限", flush=True)

    # ---------------- 無情報アーム(★exp294 §13-5) ----------------
    rng = np.random.default_rng(0)
    A["null_gauss"] = rng.standard_normal(len(t)) * float(np.std(A["cb441"]))
    A["null_perm"] = A["cb441"][rng.permutation(len(t))]

    # ---------------- standalone + level/swing ----------------
    for k in BASE_ARMS + ["cb441", "null_gauss", "null_perm"]:
        out["standalone"][k] = {"rmse": rmse_of(A[k], t), **level_swing(A[k], t, codes, nw)}
    print("\n=== アーム standalone (773 honest OOF) ===")
    for k, v in out["standalone"].items():
        print(f"  {k:12s} rmse={v['rmse']:8.4f}  level={v['level_resid']:7.4f}  "
              f"swing={v['swing_resid']:7.4f}")

    # ---------------- ρ_level(★本 exp の主変数) ----------------
    lvl = {k: well_level(A[k] - t, codes, nw) for k in BASE_ARMS + ["cb441"]}
    peers = BASE_ARMS
    rows = []
    for k in ["cb441"] + BASE_ARMS:
        r = {"arm": k}
        r.update({p: float(np.corrcoef(lvl[k], lvl[p])[0, 1]) for p in peers})
        rows.append(r)
    rho_df = pd.DataFrame(rows).set_index("arm")
    rho_df.to_csv(ART / "rho299.csv")
    out["rho"] = rho_df.to_dict()
    print("\n=== ρ_level(井単位 level 残差の相関。低いほど blend 価値大) ===")
    print(rho_df.round(4).to_string())
    # 行レベルの生相関も併記(level だけで見ると swing 側の重複を見落とす)
    out["rho_row"] = {p: float(np.corrcoef(A["cb441"] - t, A[p] - t)[0, 1]) for p in peers}
    print("  ρ_row(cb441 vs 各アームの生残差): "
          + "  ".join(f"{p}={v:.4f}" for p, v in out["rho_row"].items()))

    # ---------------- ブレンド ----------------
    print("\n=== ブレンド (P3 = winsor κ=1.25 → 凸重み → 奇3次、held-fold crossfit) ===")
    preds = {}
    for lad, names in LADDERS.items():
        r, pred = run_blend([A[n] for n in names], t, fold, winsor=True, cubic=True)
        w = np.mean(r["held_weights"], axis=0)
        out["blend"][lad] = {
            "arms": names, "cv": r["cv"], "delta_base": r["cv"] - EXPECT_BASE,
            "fold_rmse": r["fold_rmse"],
            "weights": dict(zip(names, np.round(w, 4).tolist())),
            "fullfit_weights": dict(zip(names, r["fullfit_weights"])),
            "fullfit_cubic": r["fullfit_cubic"],
            **level_swing(pred, t, codes, nw)}
        preds[lad] = pred
        wnew = f"  w_new={w[-1]:.4f}" if len(names) == 7 else ""
        print(f"  {lad:16s} CV={r['cv']:.4f}  Δ(base {EXPECT_BASE:.4f})="
              f"{r['cv']-EXPECT_BASE:+.4f}{wnew}", flush=True)

    # G5: base 再現
    got = out["blend"]["F6(base)"]["cv"]
    ok = abs(got - EXPECT_BASE) < 1e-3
    out["gates"]["G5_base"] = {"got": got, "expect": EXPECT_BASE, "ok": bool(ok)}
    print(f"  [G5] base 再現 {got:.4f} vs exp295 記録 {EXPECT_BASE:.4f} -> {'OK' if ok else '✗ FAIL'}")
    assert ok, "G5 失敗: ブレンド土台が exp295 と違う"

    # G9: 無情報アーム基準
    null_cv = float(np.mean([out["blend"]["F7null_gauss"]["cv"], out["blend"]["F7null_perm"]["cv"]]))
    null_cost = null_cv - EXPECT_BASE
    g9_ok = 0.005 < null_cost < 0.06
    out["gates"]["G9_null_arm"] = {"null_cv_mean": null_cv, "cost_vs_base": null_cost,
                                   "exp294_reference": NULL_ARM_COST_E294, "ok": bool(g9_ok)}
    print(f"  [G9] ★無情報アーム基準 = {null_cv:.4f}(base +{null_cost:.4f}; "
          f"exp294 の参照値 +{NULL_ARM_COST_E294}) -> {'OK' if g9_ok else '⚠ 想定外'}")

    # ---------------- 井単位 paired bootstrap ----------------
    print("\n=== 井単位 paired bootstrap(Δ = RMSE(A) − RMSE(B)、負なら A の勝ち) ===")
    pairs = [("F7(+cb441)★", "F6(base)"),
             ("F7(+cb441)★", "F7null_gauss"),
             ("F7(+cb441)★", "F7null_perm"),
             ("F6swap(cb→mb)", "F6(base)")]
    for a, b in pairs:
        r = well_bootstrap(preds[a], preds[b], t, wells, n_boot=2000, seed=0)
        out["bootstrap"][f"{a} vs {b}"] = r
        print(f"  {a:16s} vs {b:16s} Δ p05/p50/p95 = {r['delta_p05']:+.4f}/"
              f"{r['delta_p50']:+.4f}/{r['delta_p95']:+.4f}  P(A勝ち)={r['p_improve']:.3f}")

    # ---------------- G7: グリッド × SLSQP(F7 の凸解) ----------------
    names = LADDERS["F7(+cb441)★"]
    Amat = np.vstack([A[n] for n in names])
    res = Amat - t[None, :]
    C = (res @ res.T) / Amat.shape[1]
    slsqp = solve_convex(C)
    step = 0.05          # 7次元: C(26,6) = 230k 点
    bw, bm = simplex_grid_best(C, step)
    # ★許容差は step/2 ではなく **step**。
    #   [exp287/blend.py](../exp287/blend.py) `grid_check` は 4アームで tol=step/2 を使っているが、
    #   これは **和=1 の格子では成り立たない**。各座標を独立に最も近い格子点へ丸めると和が 1 から
    #   ずれるため、単体格子上の最近点までの L∞ 距離は最悪 step·(k−1)/k(k=7 なら 0.857·step)まで開く。
    #   さらにグリッドが返すのは「最近点」ではなく「MSE 最小の格子点」なので、平坦な谷では
    #   もう少し離れうる。→ 本 exp では tol=step とし、**主たる証拠は MSE の大小**に置く。
    #   [supp299.py](supp299.py) S1 で (a) C が正定値 = 単体上の狭義凸QP(解は一意)、
    #   (b) 多点スタート SLSQP 307本が 5e-12 で一致、(c) step を細かくすると grid の MSE が
    #   SLSQP の MSE へ単調に近づく、を実測して裏を取っている。
    g7 = {"arms": names, "slsqp": slsqp.tolist(), "grid": bw.tolist(), "step": step,
          "absdiff": float(np.max(np.abs(slsqp - bw))), "tol": step + 1e-9,
          "tol_note": "単体格子では step/2 でなく step(理論上限 step·(k-1)/k)。詳細は supp299 S1",
          "mse_slsqp": float(slsqp @ C @ slsqp), "mse_grid": bm}
    g7["slsqp_no_worse_than_grid"] = bool(g7["mse_slsqp"] <= bm + 1e-9)
    g7["ok"] = bool(g7["absdiff"] <= g7["tol"] and g7["slsqp_no_worse_than_grid"])
    out["gates"]["G7_grid_vs_slsqp"] = g7
    print(f"\n[G7] grid(step {step}) vs SLSQP |Δ|={g7['absdiff']:.4f} (tol {g7['tol']:.4f} = step)\n"
          f"     MSE slsqp={g7['mse_slsqp']:.6f} <= grid={bm:.6f} -> "
          f"{g7['slsqp_no_worse_than_grid']}\n"
          f"     slsqp={np.round(slsqp,3)}\n     grid ={np.round(bw,3)} -> "
          f"{'OK' if g7['ok'] else '✗ FAIL'}")

    # ---------------- 判定(★R2/R3) ----------------
    f7 = out["blend"]["F7(+cb441)★"]["cv"]
    d_base, d_null = f7 - EXPECT_BASE, f7 - null_cv
    out["verdict"] = {
        "F7_cv": f7, "delta_vs_base": d_base, "delta_vs_null_arm": d_null,
        "null_arm_baseline": null_cv, "mde": MDE,
        "R2_has_information": bool(d_null < -MDE),
        "R3_significant_vs_base": bool(abs(d_base) >= MDE),
        "adopt": bool(d_base < -MDE and d_null < -MDE),
        # ★注意: R2(無情報アーム基準との比較)は **良いアームに対しては公平な基準でない**。
        #   row-wise winsor は全アームを見て取り直されるので、入場料そのものが
        #   「足したアームの質」に依存する(無情報アームは winsor を壊すので罰が大きい)。
        #   決定的な対照は winsor を切って入場料を 0 にした比較 = supp299.py S2。
        "R2_caveat": "無情報アーム基準は良アームに対して甘い。決定的対照は supp299 S2(winsor off)",
    }
    print("\n=== 判定 ===")
    print(f"  F7 CV = {f7:.4f}")
    print(f"  vs base(6.0263)      Δ = {d_base:+.4f}  "
          f"({'有意' if abs(d_base) >= MDE else f'測定不能 |Δ|<MDE {MDE}'})")
    print(f"  vs 無情報アーム基準   Δ = {d_null:+.4f}  ← ★情報量の判定はこちら")
    print(f"  R2(情報がある)={out['verdict']['R2_has_information']}  "
          f"採用={out['verdict']['adopt']}")

    (ART / "blend299.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART/'blend299.json'} / {ART/'rho299.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
