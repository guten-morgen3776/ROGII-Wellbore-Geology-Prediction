#!/usr/bin/env python3
"""exp299 STEP3 — 補足解析.

S1 … ★G7(グリッド×SLSQP)の再検証。7次元 step0.05 では tol を 0.0008 超過したが、
      これは**共線な平坦谷でのグリッド解像度の問題**か、SLSQP が偽解かを切り分ける。
S2 … ★入場料の機序. winsor を切ると「無情報アームを足す罰」は消えるか
      ([[exp298-information-exists-but-cannot-be-adopted]] の +0.021〜0.030 を本ラダーで検証)
S3 … 入場料はアーム本数とともに増えるか(exp294 の +0.0245 は 5→6 本、本 exp は 6→7 本)
S4 … ★入場料を払わずに CatBoost を使う道 = **modelb441 と cb441 を1アームに合成**する
      ([[exp294-final-stage-stacking-is-closed]]「2本合成はアーム化より 0.044 悪い」の再検証でもある)
S5 … level / swing 分解([[exp282-rmse-hides-level-swing-cancellation]])

出力: artifacts/supp299.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

E = Path(__file__).resolve().parent
REPO = E.parents[1]
ART = E / "artifacts"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
sys.path.insert(0, str(E))
from blend import run_blend, solve_convex, well_bootstrap  # noqa: E402
from blend299 import BASE_ARMS, EXPECT_BASE, MDE, level_swing, load_arms, rmse_of  # noqa: E402


def simplex_neighborhood_grid(C, w0, step, half_width):
    """w0 の近傍だけを細かいグリッドで全列挙する(全空間 32M 点を避ける)."""
    k = C.shape[0]
    n = int(round(1.0 / step))
    lo = [max(0, int(np.floor((w0[i] - half_width) / step))) for i in range(k)]
    hi = [min(n, int(np.ceil((w0[i] + half_width) / step))) for i in range(k)]
    best = [None, None]

    def rec(i, left, acc):
        if i == k - 1:
            if lo[i] <= left <= hi[i]:
                w = np.array(acc + [left], np.float64) * step
                m = float(w @ C @ w)
                if best[0] is None or m < best[0]:
                    best[0], best[1] = m, w
            return
        rem_lo = sum(lo[i + 1:])
        rem_hi = sum(hi[i + 1:])
        for v in range(lo[i], min(hi[i], left - rem_lo) + 1):
            if left - v <= rem_hi:
                rec(i + 1, left - v, acc + [v])

    rec(0, n, [])
    return best[1], best[0]


def main() -> int:
    A, t, fold, wells = load_arms()
    uw, codes = np.unique(wells, return_inverse=True)
    nw = len(uw)
    # 無情報アーム(blend299 main と同一の作り方・同一 seed)
    _rng = np.random.default_rng(0)
    A["null_gauss"] = _rng.standard_normal(len(t)) * float(np.std(A["cb441"]))
    out = {}
    names7 = BASE_ARMS + ["cb441"]

    # ================= S1: G7 の再検証 =================
    Amat = np.vstack([A[n] for n in names7])
    res = Amat - t[None, :]
    C = (res @ res.T) / Amat.shape[1]
    ev = np.linalg.eigvalsh(C)
    slsqp = solve_convex(C)
    m_slsqp = float(slsqp @ C @ slsqp)

    # (a) C は PSD か = 単体上の凸QP か(凸なら局所最適 = 大域最適)
    psd = bool(ev.min() > -1e-6 * ev.max())
    # (b) 多点スタート SLSQP(頂点 7 + Dirichlet 300)が同じ目的値に収束するか
    rng = np.random.default_rng(0)
    starts = [np.eye(len(names7))[i] for i in range(len(names7))]
    starts += [w / w.sum() for w in rng.gamma(1.0, size=(300, len(names7)))]
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bnds = [(0, 1)] * len(names7)
    ms = []
    for w0 in starts:
        r = minimize(lambda w: w @ C @ w, w0, jac=lambda w: 2 * C @ w,
                     bounds=bnds, constraints=cons, method="SLSQP",
                     options={"maxiter": 500, "ftol": 1e-14})
        ms.append(float(r.fun))
    ms = np.array(ms)
    # (c) グリッドを細かくすると SLSQP に寄るか(近傍限定で step を 2 段細かく)
    ref = {}
    for step in (0.025, 0.0125):
        bw, bm = simplex_neighborhood_grid(C, slsqp, step, half_width=0.10)
        ref[str(step)] = {"grid": bw.tolist(), "absdiff": float(np.max(np.abs(slsqp - bw))),
                          "tol": step / 2 + 1e-9, "mse_grid": bm,
                          "ok": bool(np.max(np.abs(slsqp - bw)) <= step / 2 + 1e-9)}
    out["S1_g7_recheck"] = {
        "eig_min": float(ev.min()), "eig_max": float(ev.max()), "is_psd_convex_qp": psd,
        "mse_slsqp": m_slsqp,
        "multistart_n": len(starts), "multistart_max_minus_min": float(ms.max() - ms.min()),
        "multistart_all_equal": bool(ms.max() - ms.min() < 1e-8),
        "refined_grid": ref,
        # 平坦さの証拠: 最適解での目的値の Hessian 固有値(=2C)のうち最小/最大の比
        "condition_number": float(ev.max() / max(ev.min(), 1e-300)),
    }
    print("=== S1: G7 再検証 ===")
    print(f"  C は PSD(単体上の凸QP)= {psd}   eig=[{ev.min():.3e}, {ev.max():.3e}]  "
          f"条件数={out['S1_g7_recheck']['condition_number']:.3e}")
    print(f"  多点スタート SLSQP {len(starts)} 本の目的値の幅 = "
          f"{ms.max()-ms.min():.3e} -> {'全て同一 = 大域最適' if ms.max()-ms.min()<1e-8 else '⚠ 収束先が割れる'}")
    for k, v in ref.items():
        print(f"  近傍グリッド step={k}: |Δ|={v['absdiff']:.4f} (tol {v['tol']:.4f}) -> "
              f"{'OK' if v['ok'] else '✗'}   mse={v['mse_grid']:.6f} (slsqp {m_slsqp:.6f})")

    # ================= S2: 入場料は winsor 由来か =================
    print("\n=== S2: 入場料の機序(winsor on/off) ===")
    out["S2_winsor"] = {}
    for wz in (True, False):
        tag = "winsor" if wz else "no_winsor"
        cv = {}
        for lab, nm in (("F6", BASE_ARMS), ("F7", names7),
                        ("F7null", BASE_ARMS + ["null_gauss"])):
            r, _ = run_blend([A[n] for n in nm], t, fold, winsor=wz, cubic=True)
            cv[lab] = r["cv"]
        cv["fee(null-F6)"] = cv["F7null"] - cv["F6"]
        cv["net(F7-F6)"] = cv["F7"] - cv["F6"]
        cv["info(F7-null)"] = cv["F7"] - cv["F7null"]
        out["S2_winsor"][tag] = cv
        print(f"  [{tag:9s}] F6={cv['F6']:.4f}  F7={cv['F7']:.4f}  F7null={cv['F7null']:.4f}  "
              f"入場料={cv['fee(null-F6)']:+.4f}  正味={cv['net(F7-F6)']:+.4f}  "
              f"情報={cv['info(F7-null)']:+.4f}")

    # ================= S3: 入場料 vs アーム本数 =================
    print("\n=== S3: 入場料はアーム本数とともに増えるか ===")
    out["S3_fee_vs_narms"] = {}
    for k in range(2, len(BASE_ARMS) + 1):
        sub = BASE_ARMS[:k]
        r0, _ = run_blend([A[n] for n in sub], t, fold, winsor=True, cubic=True)
        r1, _ = run_blend([A[n] for n in sub + ["null_gauss"]], t, fold, winsor=True, cubic=True)
        fee = r1["cv"] - r0["cv"]
        out["S3_fee_vs_narms"][f"{k}->{k+1}"] = {"cv_k": r0["cv"], "cv_k_plus_null": r1["cv"],
                                                 "fee": fee, "arms": sub}
        print(f"  {k}本 -> {k+1}本: CV {r0['cv']:.4f} -> {r1['cv']:.4f}  入場料 {fee:+.4f}")

    # ================= S4: 入場料を払わない道 = 1アームに合成 =================
    print("\n=== S4: modelb441 と cb441 を **1アームに合成**(アーム本数を増やさない) ===")
    out["S4_merge"] = {}
    preds4 = {}
    r_base, p_base = run_blend([A[n] for n in BASE_ARMS], t, fold, winsor=True, cubic=True)
    preds4["F6(base)"] = p_base
    for alpha in (0.3, 0.4, 0.5, 0.6, 0.7):
        merged = (1 - alpha) * A["modelb441"] + alpha * A["cb441"]
        arms = [merged] + [A[n] for n in BASE_ARMS[1:]]
        r, p = run_blend(arms, t, fold, winsor=True, cubic=True)
        key = f"merge α_cb={alpha:.1f}"
        preds4[key] = p
        out["S4_merge"][key] = {
            "alpha_cb": alpha, "merged_standalone": rmse_of(merged, t),
            "cv": r["cv"], "delta_base": r["cv"] - EXPECT_BASE,
            "weights": dict(zip(["mb+cb"] + BASE_ARMS[1:],
                                np.round(np.mean(r["held_weights"], axis=0), 4).tolist())),
            "fullfit_weights": dict(zip(["mb+cb"] + BASE_ARMS[1:], r["fullfit_weights"])),
            "fullfit_cubic": r["fullfit_cubic"],
            **level_swing(p, t, codes, nw)}
        v = out["S4_merge"][key]
        print(f"  {key}: 合成単体={v['merged_standalone']:.4f}  CV={r['cv']:.4f}  "
              f"Δ(base)={v['delta_base']:+.4f}")
    best_key = min(out["S4_merge"], key=lambda k: out["S4_merge"][k]["cv"])
    b = well_bootstrap(preds4[best_key], preds4["F6(base)"], t, wells, n_boot=2000, seed=0)
    out["S4_merge"][best_key]["bootstrap_vs_base"] = b
    out["S4_best"] = {"key": best_key, "cv": out["S4_merge"][best_key]["cv"],
                      "delta_base": out["S4_merge"][best_key]["delta_base"],
                      "significant": bool(abs(out["S4_merge"][best_key]["delta_base"]) >= MDE),
                      **b}
    print(f"  ★最良 {best_key}: CV={out['S4_best']['cv']:.4f} "
          f"Δ={out['S4_best']['delta_base']:+.4f}  P(base に勝ち)={b['p_improve']:.3f}  "
          f"({'有意' if out['S4_best']['significant'] else f'|Δ|<MDE {MDE} = 測定不能'})")

    # ================= S5: level / swing =================
    print("\n=== S5: level / swing 分解 ===")
    out["S5_level_swing"] = {}
    for lab, nm in (("F6(base)", BASE_ARMS), ("F7(+cb441)", names7)):
        r, p = run_blend([A[n] for n in nm], t, fold, winsor=True, cubic=True)
        out["S5_level_swing"][lab] = {"cv": r["cv"], **level_swing(p, t, codes, nw)}
    out["S5_level_swing"][f"S4 {best_key}"] = {
        "cv": out["S4_merge"][best_key]["cv"],
        "level_resid": out["S4_merge"][best_key]["level_resid"],
        "swing_resid": out["S4_merge"][best_key]["swing_resid"]}
    for k, v in out["S5_level_swing"].items():
        print(f"  {k:18s} CV={v['cv']:.4f}  level={v['level_resid']:.4f}  "
              f"swing={v['swing_resid']:.4f}")

    (ART / "supp299.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART/'supp299.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
