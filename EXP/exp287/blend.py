#!/usr/bin/env python3
"""exp287 — exp276 geo_v5na を1アームとして HMM / WARP / CNN-SDF と線形ブレンドする.

軸:
  SDF 変種 3   x   後処理ラダー P0/P1/P2/P3
  + ModelB seed 3本(s42/43/44)で σ_run
  + 井単位 paired bootstrap
  + グリッド(step 0.005 全列挙) x SLSQP 突合

すべて held-fold crossfit(held fold k の重み・3次係数は他4 fold のみで fit)= strict meta-OOF。
full-fit 重みは提出用パラメータとして別途出力する(CV ではない)。

出力: artifacts/results.json
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
CANON = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729" / "frozen_oof" / "canonical_compact.npz"
KAPPA = 1.25
ARM_NAMES = ["modelb", "warp", "hmm", "sdf"]

# 既存記録(行順ゲート用)
EXPECT_STANDALONE = {"modelb": 6.7735, "warp": 11.0542, "hmm": 11.0444}
EXPECT_FLAT = 15.9099


# ------------------------------------------------------------------ 後処理


def basis(v):
    return np.column_stack([v, v * np.abs(v), v ** 3])


def fit_cubic(v, y):
    d = basis(v)
    s = np.maximum(np.sqrt(np.mean(d * d, axis=0)), 1e-12)
    c, *_ = np.linalg.lstsq(d / s, y, rcond=None)
    return c / s


def winsorize(A):
    med = np.median(A, axis=0)
    sd = np.std(A, axis=0)
    return np.clip(A, med - KAPPA * sd, med + KAPPA * sd)


def solve_convex(C):
    n = C.shape[0]
    r = minimize(lambda w: float(w @ C @ w), np.full(n, 1.0 / n), jac=lambda w: 2.0 * C @ w,
                 method="SLSQP", bounds=[(0.0, 1.0)] * n,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                              "jac": lambda w: np.ones_like(w)},
                 options={"ftol": 1e-12, "maxiter": 200})
    w = np.maximum(r.x, 0.0)
    return w / w.sum()


def _profiled(w, A, y):
    v = w @ A
    c = fit_cubic(v, y)
    res = basis(v) @ c - y
    der = c[0] + 2.0 * c[1] * np.abs(v) + 3.0 * c[2] * v ** 2
    return float(np.mean(res ** 2)), 2.0 * np.mean(A * (res * der)[None, :], axis=1)


def solve_weights(A, y, cubic: bool):
    """cubic=False なら残差共分散の凸解、True なら奇3次を内側で profile out した最適化."""
    res = A - y[None, :]
    cvx = solve_convex((res @ res.T) / A.shape[1])
    if not cubic:
        return cvx
    best = None
    for s in (cvx, np.full(A.shape[0], 1.0 / A.shape[0])):
        r = minimize(lambda w: _profiled(w, A, y), s, method="SLSQP", jac=True,
                     bounds=[(0.0, 1.0)] * A.shape[0],
                     constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                  "jac": lambda w: np.ones_like(w)},
                     options={"ftol": 1e-12, "maxiter": 200})
        if best is None or r.fun < best.fun:
            best = r
    w = np.maximum(best.x, 0.0)
    return w / w.sum()


def run_blend(arms, t, fold, winsor: bool, cubic: bool):
    A = np.vstack(arms).astype(np.float64)
    if winsor:
        A = winsorize(A)
    pred = np.empty_like(t)
    ws, cs, folds = [], [], []
    for k in range(5):
        v, tr = fold == k, fold != k
        w = solve_weights(A[:, tr], t[tr], cubic)
        if cubic:
            c = fit_cubic(w @ A[:, tr], t[tr])
            pred[v] = basis(w @ A[:, v]) @ c
        else:
            c = None
            pred[v] = w @ A[:, v]
        ws.append(w.tolist())
        cs.append(c.tolist() if c is not None else None)
        folds.append(float(np.sqrt(np.mean((pred[v] - t[v]) ** 2))))
    cv = float(np.sqrt(np.mean((pred - t) ** 2)))
    # full-fit(提出用パラメータ。CV ではない)
    wf = solve_weights(A, t, cubic)
    cf = fit_cubic(wf @ A, t).tolist() if cubic else None
    return {"cv": cv, "fold_rmse": folds, "held_weights": ws, "held_cubic": cs,
            "fullfit_weights": wf.tolist(), "fullfit_cubic": cf}, pred


# ------------------------------------------------------------------ 検証


def grid_check(arms, t, step=0.005):
    """全 fold まとめの単純凸重みを グリッド全列挙 と SLSQP で突合する(ゲート4)."""
    A = np.vstack(arms).astype(np.float64)
    res = A - t[None, :]
    C = (res @ res.T) / A.shape[1]
    slsqp = solve_convex(C)
    n = int(round(1.0 / step))
    best, bw = None, None
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                d = n - a - b - c
                w = np.array([a, b, c, d], dtype=np.float64) * step
                m = float(w @ C @ w)
                if best is None or m < best:
                    best, bw = m, w
    return {"slsqp": slsqp.tolist(), "grid": bw.tolist(), "step": step,
            "absdiff": float(np.max(np.abs(slsqp - bw))),
            "tol": step / 2 + 1e-9,
            "mse_slsqp": float(slsqp @ C @ slsqp), "mse_grid": best}


def well_bootstrap(pred_new, pred_base, t, wells, n_boot=2000, seed=0):
    """井単位 paired bootstrap。返す delta = RMSE(new) - RMSE(base) で **負なら改善**."""
    uw, inv = np.unique(wells, return_inverse=True)
    nw = len(uw)
    s_new = np.bincount(inv, weights=(pred_new - t) ** 2, minlength=nw)
    s_base = np.bincount(inv, weights=(pred_base - t) ** 2, minlength=nw)
    cnt = np.bincount(inv, minlength=nw).astype(np.float64)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, nw, nw)
        n = cnt[idx].sum()
        out[i] = np.sqrt(s_new[idx].sum() / n) - np.sqrt(s_base[idx].sum() / n)
    return {"delta_p05": float(np.percentile(out, 5)), "delta_p50": float(np.percentile(out, 50)),
            "delta_p95": float(np.percentile(out, 95)), "p_improve": float(np.mean(out < 0))}


# ------------------------------------------------------------------ main


def main() -> int:
    can = np.load(CANON)
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731

    A276 = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
    modelb = np.load(REPO / "EXP" / "exp276" / "artifacts" / "modelb" / "geo_v5na" / "oof.npy").astype(np.float64)
    wo = np.load(REPO / "EXP" / "exp271" / "oof_raw_geo.npz")
    warp = wo["pred"].astype(np.float64) - (wo["true"].astype(np.float64) - t)
    hm = np.load(REPO / "EXP" / "exp223" / "cv773_hmm.npz")
    hmm = hm["hmm"].astype(np.float64) - (hm["true"].astype(np.float64) - t)
    wells = hm["wid"].repeat(hm["n"])

    z284 = np.load(REPO / "EXP" / "exp284" / "artifacts" / "arm284_canonical.npz")
    sdfs = {
        "e264_argmin": np.load(REPO / "EXP" / "exp264" / "arm264_canonical.npz")["exp264_argmin"].astype(np.float64),
        "e284_argmin_sg": z284["e284_avg_argmin_sg"].astype(np.float64),
        "e284_fused": z284["e284_avg_fused"].astype(np.float64),
    }

    out = {"gates": {}, "standalone": {}, "grid_check": {}, "blend": {}, "seed_sigma": {}, "bootstrap": {}}

    # ---- ゲート1-2
    out["standalone"] = {"modelb_geo_v5na": rmse(modelb), "warp": rmse(warp), "hmm": rmse(hmm),
                         **{f"sdf_{k}": rmse(v) for k, v in sdfs.items()}}
    out["gates"]["flat_persistence"] = rmse(np.zeros_like(t))
    for k, exp in EXPECT_STANDALONE.items():
        got = out["standalone"]["modelb_geo_v5na" if k == "modelb" else k]
        if abs(got - exp) > 5e-4:
            raise SystemExit(f"行順ゲート失敗 {k}: {got:.4f} != {exp}")
    if abs(out["gates"]["flat_persistence"] - EXPECT_FLAT) > 5e-3:
        raise SystemExit(f"flat gate 失敗: {out['gates']['flat_persistence']}")
    out["gates"]["standalone_ok"] = True
    print("[gate] 行順 OK / flat=%.4f" % out["gates"]["flat_persistence"], flush=True)

    # ---- ゲート3: グリッド x SLSQP(代表として e284_argmin_sg)
    gc = grid_check([modelb, warp, hmm, sdfs["e284_argmin_sg"]], t)
    out["grid_check"]["e284_argmin_sg"] = gc
    print(f"[gate] grid vs SLSQP |Δ|={gc['absdiff']:.6f} slsqp={np.round(gc['slsqp'],3)} "
          f"grid={np.round(gc['grid'],3)}", flush=True)
    # ★グリッドは step 刻みに量子化されているので、一致の基準は「各成分が step/2 以内」
    #   かつ「SLSQP の MSE が grid 最良値を上回らない」。step より細かい一致を要求すると
    #   量子化誤差で必ず落ちる(初回実行時に |Δ|=0.00148 で誤検知した)。
    if gc["absdiff"] > gc["tol"] or gc["mse_slsqp"] > gc["mse_grid"] + 1e-9:
        raise SystemExit(f"grid と SLSQP が不一致: {gc}")

    # ---- 本体: SDF 3変種 x 後処理 4段
    LADDER = {"P0": (False, False), "P1": (True, False), "P2": (False, True), "P3": (True, True)}
    preds = {}
    for sk, sv in sdfs.items():
        for pk, (wi, cu) in LADDER.items():
            r, pred = run_blend([modelb, warp, hmm, sv], t, fold, wi, cu)
            out["blend"][f"{sk}|{pk}"] = r
            preds[f"{sk}|{pk}"] = pred
            print(f"{sk:16s} {pk}  CV={r['cv']:.4f}  w(mean)="
                  f"{dict(zip(ARM_NAMES, np.round(np.mean(r['held_weights'],axis=0),3)))}", flush=True)

    # ---- seed σ(ModelB を v5na_s42/43/44 に差し替え。s42 は geo_v5na と bit 一致)
    for sk in sdfs:
        cvs = []
        for s in (42, 43, 44):
            mb = np.load(REPO / "EXP" / "exp283" / "artifacts" / "modelb" / f"v5na_s{s}" / "oof.npy").astype(np.float64)
            r, _ = run_blend([mb, warp, hmm, sdfs[sk]], t, fold, True, True)
            cvs.append(r["cv"])
        out["seed_sigma"][sk] = {"cvs": cvs, "mean": float(np.mean(cvs)), "sd": float(np.std(cvs, ddof=1))}
        print(f"[seed] {sk:16s} P3 CV={np.round(cvs,4)} sd={np.std(cvs,ddof=1):.4f}", flush=True)

    # ---- 井単位 paired bootstrap: ModelB 単体 vs 各 P3
    for sk in sdfs:
        out["bootstrap"][sk] = well_bootstrap(preds[f"{sk}|P3"], modelb, t, wells)
        b = out["bootstrap"][sk]
        print(f"[boot] {sk:16s} Δ(blend − modelb) p05/p50/p95 = "
              f"{b['delta_p05']:.4f}/{b['delta_p50']:.4f}/{b['delta_p95']:.4f}  "
              f"P(改善)={b['p_improve']:.4f}", flush=True)

    ART.mkdir(parents=True, exist_ok=True)
    (ART / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n[ok] {ART/'results.json'}")
    print(f"[best] " + min(((v['cv'], k) for k, v in out['blend'].items()))[1]
          + f" = {min(v['cv'] for v in out['blend'].values()):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
