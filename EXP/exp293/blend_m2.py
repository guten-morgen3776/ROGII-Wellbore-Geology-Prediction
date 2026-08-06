#!/usr/bin/env python3
"""exp293 — M2 を最終層の線形アームとして組み込む(§2 のラダー).

土台 = [exp292 §17](../exp292/README.md) の5アーム(base 6.3134)。
線形層は [exp287/blend.py](../exp287/blend.py) を **import して使う**(fork しない = 交絡防止)。

出力: artifacts/blend_m2.json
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
E292 = REPO / "EXP" / "exp292"
sys.path.insert(0, str(REPO / "EXP" / "exp287"))
from blend import run_blend  # noqa: E402

EXPECT_FLAT = 15.9099
EXPECT_STANDALONE = {"modelb411": 6.7735, "warp": 11.0542, "hmm": 11.0444}
EXPECT_BASE = 6.3134          # exp292 §17 の5アーム(ModelB=exp289 421列 s42)
EXPECT_M2 = 9.3354


def simplex_grid(n, step):
    m = int(round(1.0 / step))
    for cut in combinations(range(m + n - 1), n - 1):
        prev, w = -1, []
        for c in cut:
            w.append(c - prev - 1)
            prev = c
        w.append(m + n - 2 - prev)
        yield np.asarray(w, np.float64) / m


def grid_vs_slsqp(arms, t, step=0.02):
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
    return {"n_grid": int(len(W)), "step": step, "slsqp": r.x.tolist(), "grid": W[i].tolist(),
            "mse_slsqp": float(r.fun), "mse_grid": float(mse[i]),
            "rel_mse_gap": float(abs(r.fun - mse[i]) / mse[i]),
            "absdiff": float(np.max(np.abs(r.x - W[i])))}


def well_bootstrap(pred, ref, t, wells, n_boot=2000, seed=0):
    uw, code = np.unique(wells, return_inverse=True)
    nw = len(uw)
    sp = np.bincount(code, weights=(pred - t) ** 2, minlength=nw)
    sr = np.bincount(code, weights=(ref - t) ** 2, minlength=nw)
    cnt = np.bincount(code, minlength=nw).astype(np.float64)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, nw, nw)
        d[b] = np.sqrt(sp[s].sum() / cnt[s].sum()) - np.sqrt(sr[s].sum() / cnt[s].sum())
    return {"delta_p05": float(np.percentile(d, 5)), "delta_p50": float(np.percentile(d, 50)),
            "delta_p95": float(np.percentile(d, 95)), "p_improve": float((d < 0).mean())}


def main() -> int:
    ART.mkdir(parents=True, exist_ok=True)
    base = np.load(E292 / "artifacts" / "arms_base.npz", allow_pickle=True)
    t = base["truth"].astype(np.float64)
    fold = base["folds"].astype(np.int8)
    wells = base["wells"].astype(str)
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731

    A = {
        "modelb411": base["modelb"].astype(np.float64),
        "warp": base["warp"].astype(np.float64),
        "hmm": base["hmm"].astype(np.float64),
        "sdf": base["sdf"].astype(np.float64),
        "modelb": np.load(REPO / "EXP/exp289/artifacts/modelb/upf10_s42/oof.npy").astype(np.float64),
        "tabm": 0.5 * (np.load(E292 / "artifacts" / "oof_tabm421_s42.npy").astype(np.float64)
                       + np.load(E292 / "artifacts" / "oof_tabm421_s43.npy").astype(np.float64)),
        "m2": np.load(REPO / "EXP/exp283/artifacts/m2_oof.npy").astype(np.float64),
    }
    out = {"gates": {}, "standalone": {k: rmse(v) for k, v in A.items()}, "ladder": {},
           "rho_level": {}, "checks": {}}

    # ---- G1/G2/G6
    flat = rmse(np.zeros_like(t))
    out["gates"]["G1_flat"] = flat
    assert abs(flat - EXPECT_FLAT) < 5e-3, f"G1 失敗: {flat}"
    for k, exp in EXPECT_STANDALONE.items():
        assert abs(out["standalone"][k] - exp) < 5e-4, f"G2 失敗 {k}: {out['standalone'][k]}"
    assert len(A["m2"]) == len(t), "G6 失敗: M2 の行数"
    assert abs(out["standalone"]["m2"] - EXPECT_M2) < 5e-4, f"G6 失敗: M2={out['standalone']['m2']}"
    print("[G1] flat=%.4f OK" % flat, flush=True)
    print("[G2/G6] " + " / ".join(f"{k}={v:.4f}" for k, v in out["standalone"].items()), flush=True)

    # ---- ρ_level(M2 vs 各アーム)
    uw, code = np.unique(wells, return_inverse=True)
    nw = len(uw)
    cnt = np.bincount(code, minlength=nw).astype(np.float64)
    lev = {k: np.bincount(code, weights=v - t, minlength=nw) / cnt for k, v in A.items()}
    out["rho_level"] = {k: float(np.corrcoef(lev["m2"], lev[k])[0, 1])
                        for k in A if k != "m2"}
    print("[ρ_level] M2 vs " + " / ".join(f"{k}={v:+.3f}" for k, v in out["rho_level"].items()),
          flush=True)

    # ---- ラダー
    LADDER = {
        "V5":  ["modelb", "warp", "hmm", "sdf", "tabm"],
        "M6":  ["modelb", "warp", "hmm", "sdf", "tabm", "m2"],
        "M6a": ["modelb411", "warp", "hmm", "sdf", "tabm", "m2"],
        "M5t": ["modelb", "warp", "hmm", "sdf", "m2"],
        "M5b": ["warp", "hmm", "sdf", "tabm", "m2"],
    }
    preds = {}
    for key, names in LADDER.items():
        r, p = run_blend([A[n] for n in names], t, fold, winsor=True, cubic=True)
        w = np.mean(r["held_weights"], axis=0)
        preds[key] = p
        out["ladder"][key] = {"arms": names, "cv": r["cv"], "delta_base": r["cv"] - EXPECT_BASE,
                              "fold_rmse": r["fold_rmse"],
                              "weights": dict(zip(names, np.round(w, 4).tolist())),
                              "fullfit_weights": r["fullfit_weights"],
                              "fullfit_cubic": r["fullfit_cubic"]}
        print(f"[{key:4s}] {len(names)}arm CV={r['cv']:.4f} (Δ{r['cv']-EXPECT_BASE:+.4f})  "
              f"w={dict(zip(names, np.round(w,3)))}", flush=True)

    # ---- G3 base 再現
    ok = abs(out["ladder"]["V5"]["cv"] - EXPECT_BASE) < 2e-3
    out["gates"]["G3_base_ok"] = bool(ok)
    assert ok, f"G3 失敗: V5={out['ladder']['V5']['cv']}"

    # ---- G4 グリッド × SLSQP(★判定は目的関数。exp292 §15-4 参照)
    gc = grid_vs_slsqp([A[n] for n in LADDER["M6"]], t, step=0.02)
    out["checks"]["G4_grid_vs_slsqp"] = gc
    print(f"[G4] grid({gc['n_grid']:,}点) vs SLSQP: mse {gc['mse_slsqp']:.6f}/{gc['mse_grid']:.6f} "
          f"(相対差 {gc['rel_mse_gap']:.2e})  座標|Δ|={gc['absdiff']:.4f}(参考)", flush=True)
    assert gc["mse_slsqp"] <= gc["mse_grid"] + 1e-9, f"G4 失敗(SLSQP が grid に負けた): {gc}"
    assert gc["rel_mse_gap"] < 1e-3, f"G4 失敗(目的関数が乖離): {gc}"

    # ---- G5 重み和
    for key, v in out["ladder"].items():
        w = np.array(v["fullfit_weights"])
        assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all(), f"G5 失敗 {key}: {w}"
    out["gates"]["G5_weights_ok"] = True
    print("[G5] 全ラダーで Σw=1・w>=0 OK", flush=True)

    # ---- bootstrap
    for nm, a, b in [("M6_vs_V5", "M6", "V5"), ("M5t_vs_M6", "M5t", "M6"),
                     ("M5b_vs_M6", "M5b", "M6")]:
        out["checks"][f"boot_{nm}"] = well_bootstrap(preds[a], preds[b], t, wells)
        bb = out["checks"][f"boot_{nm}"]
        print(f"[boot] {nm:10s} Δ p05/p50/p95 = {bb['delta_p05']:+.4f}/{bb['delta_p50']:+.4f}/"
              f"{bb['delta_p95']:+.4f}  P(改善)={bb['p_improve']:.3f}", flush=True)

    (ART / "blend_m2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    best = min(out["ladder"].items(), key=lambda kv: kv[1]["cv"])
    print(f"\n[ok] {ART/'blend_m2.json'}\n[best] {best[0]} = {best[1]['cv']:.4f} "
          f"(base {EXPECT_BASE} から {best[1]['delta_base']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
