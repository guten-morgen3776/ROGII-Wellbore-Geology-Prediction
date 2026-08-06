"""exp295 / STEP 3 — SDF アームを差し替えて **exp292 V5** と **exp293 F6** の 773 CV を測る。

線形層は [exp287/blend.py](../exp287/blend.py) の `run_blend` を **import して使う**(fork しない)。
`sdf` 以外のアーム・後処理(winsor κ=1.25 → 凸重み → 奇3次)・fold は 1 バイトも変えない。

  V5 = modelb421 + warp + hmm + **sdf** + tabm                 … base 6.3134(public LB 5.789)
  F6 = modelb441 + warp + hmm + **sdf** + tabm + m2            … base 6.0744(過去最良 CV)

sdf 候補:
  avg2  (現行 base)/ avg3 (★本命)/ v37 単独 / avg2b / avg2c(draw 非対称の対照)/ v351 単独

出力: artifacts/blend295.json, artifacts/rho.csv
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
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend, well_bootstrap, solve_convex  # noqa: E402

EXPECT = {"V5": 6.3134, "F6": 6.0744}
EXPECT_FLAT = 15.9099
EXPECT_STANDALONE = {"warp": 11.0542, "hmm": 11.0444, "modelb": 6.6913}

# SDF 候補: 表示名 -> arm295_canonical.npz のキー(None は arms_base.npz の現行 sdf)
SDF_CANDIDATES = {
    "avg2(現行base)": None,
    "avg3★": "e295_avg3_argmin",
    "v37単独": "e295_v37_argmin",
    "avg2b(v351+v37)": "e295_avg2b_argmin",
    "avg2c(v31+v37)": "e295_avg2c_argmin",
    "v351単独": "e295_v351_argmin",
    "avg3_sg": "e295_avg3_argmin_sg",
    "avg3_fused": "e295_avg3_fused",
}
LADDER = {
    "V5": ["modelb", "warp", "hmm", "sdf", "tabm"],
    "F6": ["modelb441", "warp", "hmm", "sdf", "tabm", "m2"],
}


def load_arms():
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    A = {
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        "sdf": base["sdf"].astype(np.float64),          # = exp284 avg_argmin
        "modelb": np.load(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy").astype(np.float64),
        "modelb441": np.load(E293 / "artifacts/modelb/arm_upf_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
    }
    return A, t, fold, wells


def well_level(res, codes, nw):
    s = np.bincount(codes, weights=res, minlength=nw)
    c = np.maximum(np.bincount(codes, minlength=nw).astype(np.float64), 1)
    return s / c


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    A, t, fold, wells = load_arms()
    z = np.load(ART / "arm295_canonical.npz")
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731
    out = {"gates": {}, "standalone": {}, "theory": {}, "blend": {}, "bootstrap": {}, "rho": {}}

    # ---------------- ゲート ----------------
    flat = rmse(np.zeros_like(t))
    out["gates"]["G6_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G6 失敗: flat={flat}"
    for k, exp in EXPECT_STANDALONE.items():
        got = rmse(A[k])
        assert abs(got - exp) < 5e-4, f"行順ゲート失敗 {k}: {got:.4f} != {exp}"
    print(f"[G6] flat={flat:.4f} / 既存アーム standalone OK", flush=True)

    # ---------------- SDF 候補の standalone ----------------
    sdfs = {}
    for name, key in SDF_CANDIDATES.items():
        sdfs[name] = A["sdf"] if key is None else z[key].astype(np.float64)
        out["standalone"][name] = rmse(sdfs[name])
    # G5 の二重確認: canonical 経由の avg2 が arms_base の sdf と一致するか
    d_avg2 = float(np.abs(z["e295_avg2_argmin"].astype(np.float64) - A["sdf"]).max())
    out["gates"]["G5b_avg2_vs_arms_base_maxdiff"] = d_avg2
    print(f"[G5b] canonical avg2 vs arms_base['sdf'] max|Δ| = {d_avg2:.3e}", flush=True)

    print("\n=== SDF 候補 standalone (773 CV) ===")
    for k, v in out["standalone"].items():
        print(f"  {k:18s} {v:7.4f}")

    # ---------------- 理論 (n 版平均の分散低減) ----------------
    err = {v: z[f"e295_{v}_argmin"].astype(np.float64) - t for v in ("v31", "v351", "v37")}
    rho = {f"{a}-{b}": float(np.corrcoef(err[a], err[b])[0, 1])
           for a, b in (("v31", "v351"), ("v31", "v37"), ("v351", "v37"))}
    sig = {v: float(np.sqrt(np.mean(e ** 2))) for v, e in err.items()}
    sbar = float(np.mean(list(sig.values())))
    pred2 = sbar * np.sqrt((1 + rho["v31-v351"]) / 2)
    pred3 = sbar * np.sqrt((3 + 2 * sum(rho.values())) / 9)
    rho_new = 0.5 * (rho["v31-v37"] + rho["v351-v37"])
    breakeven = (9 * (1 + rho["v31-v351"]) / 2 - 3 - 2 * rho["v31-v351"]) / 4
    out["theory"] = {"rho": rho, "sigma": sig, "sigma_mean": sbar,
                     "pred_avg2": pred2, "actual_avg2": out["standalone"]["avg2(現行base)"],
                     "pred_avg3": pred3, "actual_avg3": out["standalone"]["avg3★"],
                     "rho_new_mean": rho_new, "breakeven_rho_new": float(breakeven)}
    print("\n=== 理論 vs 実測 (n 版平均の分散低減) ===")
    for k, v in rho.items():
        print(f"  ρ({k}) = {v:.4f}")
    print(f"  σ(v31/v351/v37) = " + " / ".join(f"{sig[v]:.4f}" for v in ("v31", "v351", "v37")))
    print(f"  avg2: 理論 {pred2:.4f} vs 実測 {out['standalone']['avg2(現行base)']:.4f} "
          f"(Δ {pred2-out['standalone']['avg2(現行base)']:+.4f})")
    print(f"  avg3: 理論 {pred3:.4f} vs 実測 {out['standalone']['avg3★']:.4f} "
          f"(Δ {pred3-out['standalone']['avg3★']:+.4f})")
    print(f"  ★ρ_new(平均) = {rho_new:.4f}   損益分岐 ρ_new = {breakeven:.4f}  "
          f"-> {'GO' if rho_new < breakeven else '★R1 打ち切り条件に該当'}")

    # ---------------- ρ_level vs 既存アーム ----------------
    uw, codes = np.unique(wells, return_inverse=True)
    nw = len(uw)
    peers = ["modelb", "modelb441", "tabm", "warp", "hmm", "m2"]
    lvl_peer = {p: well_level(A[p] - t, codes, nw) for p in peers}
    rows = []
    for name, v in sdfs.items():
        lv = well_level(v - t, codes, nw)
        r = {"sdf": name, "standalone": out["standalone"][name]}
        r.update({p: float(np.corrcoef(lv, lvl_peer[p])[0, 1]) for p in peers})
        rows.append(r)
    rho_df = pd.DataFrame(rows).set_index("sdf")
    rho_df.to_csv(ART / "rho.csv")
    out["rho"] = rho_df.to_dict()
    print("\n=== ρ_level (SDF 候補 × 既存アーム。低いほど blend 価値大) ===")
    print(rho_df.round(4).to_string())

    # ---------------- ブレンド ----------------
    print("\n=== ブレンド (P3 = winsor + 凸重み + 奇3次、held-fold crossfit) ===")
    preds = {}
    for lad, names in LADDER.items():
        out["blend"][lad] = {}
        for sname, sv in sdfs.items():
            arms = [sv if n == "sdf" else A[n] for n in names]
            r, pred = run_blend(arms, t, fold, winsor=True, cubic=True)
            w = np.mean(r["held_weights"], axis=0)
            out["blend"][lad][sname] = {
                "cv": r["cv"], "fold_rmse": r["fold_rmse"],
                "weights": dict(zip(names, np.round(w, 4).tolist())),
                "fullfit_weights": r["fullfit_weights"], "fullfit_cubic": r["fullfit_cubic"]}
            preds[f"{lad}|{sname}"] = pred
            base = EXPECT[lad]
            print(f"  [{lad}] {sname:18s} CV={r['cv']:.4f}  Δ(base {base:.4f})={r['cv']-base:+.4f}  "
                  f"w_sdf={w[names.index('sdf')]:.3f}", flush=True)

        # base 再現ゲート G7
        got = out["blend"][lad]["avg2(現行base)"]["cv"]
        ok = abs(got - EXPECT[lad]) < 1e-3
        out["gates"][f"G7_{lad}_base"] = {"got": got, "expect": EXPECT[lad], "ok": bool(ok)}
        print(f"  [G7] {lad} base 再現 {got:.4f} vs 記録 {EXPECT[lad]:.4f} -> "
              f"{'OK' if ok else '✗ FAIL'}", flush=True)
        assert ok, f"G7 失敗 {lad}"

    # ---------------- 井単位 paired bootstrap ----------------
    print("\n=== 井単位 paired bootstrap (avg2 base に対する Δ。負なら改善) ===")
    for lad in LADDER:
        out["bootstrap"][lad] = {}
        for sname in sdfs:
            if sname == "avg2(現行base)":
                continue
            b = well_bootstrap(preds[f"{lad}|{sname}"], preds[f"{lad}|avg2(現行base)"],
                               t, wells, n_boot=2000, seed=0)
            out["bootstrap"][lad][sname] = b
            print(f"  [{lad}] {sname:18s} Δ p05/p50/p95 = {b['delta_p05']:+.4f}/"
                  f"{b['delta_p50']:+.4f}/{b['delta_p95']:+.4f}  P(改善)={b['p_improve']:.3f}")

    # ---------------- G8: グリッド × SLSQP(V5 の凸解のみ) ----------------
    names = LADDER["V5"]
    Amat = np.vstack([sdfs["avg3★"] if n == "sdf" else A[n] for n in names])
    res = Amat - t[None, :]
    C = (res @ res.T) / Amat.shape[1]
    slsqp = solve_convex(C)
    step, n5 = 0.02, 50
    best, bw = None, None
    for a in range(n5 + 1):
        for b_ in range(n5 + 1 - a):
            for c in range(n5 + 1 - a - b_):
                for d in range(n5 + 1 - a - b_ - c):
                    e_ = n5 - a - b_ - c - d
                    w = np.array([a, b_, c, d, e_], np.float64) * step
                    m = float(w @ C @ w)
                    if best is None or m < best:
                        best, bw = m, w
    g8 = {"slsqp": slsqp.tolist(), "grid": bw.tolist(), "step": step,
          "absdiff": float(np.max(np.abs(slsqp - bw))), "tol": step / 2 + 1e-9,
          "mse_slsqp": float(slsqp @ C @ slsqp), "mse_grid": best}
    out["gates"]["G8_grid_vs_slsqp"] = g8
    print(f"\n[G8] grid vs SLSQP |Δ|={g8['absdiff']:.4f} (tol {g8['tol']:.4f})  "
          f"slsqp={np.round(slsqp,3)} grid={np.round(bw,3)} -> "
          f"{'OK' if g8['absdiff'] <= g8['tol'] and g8['mse_slsqp'] <= best + 1e-9 else '✗ FAIL'}")

    (ART / "blend295.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n[ok] {ART/'blend295.json'} / {ART/'rho.csv'}")
    for lad in LADDER:
        cvs = {k: v["cv"] for k, v in out["blend"][lad].items()}
        bk = min(cvs, key=cvs.get)
        print(f"[best] {lad}: {bk} = {cvs[bk]:.4f} (base {EXPECT[lad]:.4f}, "
              f"Δ {cvs[bk]-EXPECT[lad]:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
