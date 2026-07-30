#!/usr/bin/env python3
"""exp286 評価 — SDF 抜き ModelB を yiyu の D と比べ、さらに「SDF を線形層に残す」効果を測る.

ブレンド層は yiyu の cv62_m2_bc_postprocess / reproduce_strict_final_oof と同一手順を
自前実装(row-wise Winsor κ=1.25 → held-fold 非負単体重み(profiled) → held-fold 奇3次)。
tar 展開物に依存しないよう関数はここに持つ。

出力: artifacts/eval/eval.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
YIYU = REPO / "yiyu_" / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729" / "frozen_oof"
KAPPA = 1.25

# ---------------------------------------------------------------- 後処理層(yiyu と同一)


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
                 options={"ftol": 1e-12, "maxiter": 150})
    w = np.maximum(r.x, 0.0)
    return w / w.sum()


def _profiled(w, A, y):
    v = w @ A
    c = fit_cubic(v, y)
    res = basis(v) @ c - y
    der = c[0] + 2.0 * c[1] * np.abs(v) + 3.0 * c[2] * v ** 2
    grad = 2.0 * np.mean(A * (res * der)[None, :], axis=1)
    return float(np.mean(res ** 2)), grad


def solve_profiled(A, y, starts):
    best = None
    for s in starts:
        r = minimize(lambda w: _profiled(w, A, y), s, method="SLSQP", jac=True,
                     bounds=[(0.0, 1.0)] * A.shape[0],
                     constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                  "jac": lambda w: np.ones_like(w)},
                     options={"ftol": 1e-12, "maxiter": 150})
        if best is None or r.fun < best.fun:
            best = r
    w = np.maximum(best.x, 0.0)
    return w / w.sum()


def blend(arms, t, fold, winsor=True, cubic=True):
    A = np.vstack(arms).astype(np.float64)
    if winsor:
        A = winsorize(A)
    n = len(arms)
    pred = np.empty_like(t)
    ws = []
    for k in range(5):
        v, tr = fold == k, fold != k
        res = A[:, tr] - t[tr][None, :]
        cvx = solve_convex((res @ res.T) / tr.sum())
        w = solve_profiled(A[:, tr], t[tr], [cvx, np.full(n, 1.0 / n)]) if cubic else cvx
        if cubic:
            c = fit_cubic(w @ A[:, tr], t[tr])
            pred[v] = basis(w @ A[:, v]) @ c
        else:
            pred[v] = w @ A[:, v]
        ws.append(w)
    return float(np.sqrt(np.mean((pred - t) ** 2))), np.mean(ws, axis=0).tolist(), pred


# ---------------------------------------------------------------- データ


def main() -> int:
    can = np.load(YIYU / "canonical_compact.npz")
    t = can["truth"].astype(np.float64)
    fold = can["folds"].astype(np.int8)
    rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a, np.float64) - t) ** 2)))  # noqa: E731

    L = lambda p: np.load(p).astype(np.float64)  # noqa: E731
    A276 = REPO / "EXP" / "exp276" / "artifacts" / "anchors"
    arms = {
        "sdf_e264": L(A276 / "sdf_oof.npy"),                       # ModelB が食っている SDF
        "sdf_e284fused": L(REPO / "EXP" / "exp284" / "artifacts" / "arm284_canonical.npz")
        if False else np.load(REPO / "EXP" / "exp284" / "artifacts" / "arm284_canonical.npz")["e284_avg_fused"].astype(np.float64),
        "warp": L(A276 / "warp_oof.npy"),
        "hmm": L(A276 / "hmm_oof.npy"),
        "m2": L(REPO / "EXP" / "exp283" / "artifacts" / "m2_oof_foldout.npy"),
        "full249": L(A276 / "full249_oof.npy"),
    }
    D = L(YIYU / "d_strict_oof.npy")
    GSN = L(YIYU / "gsn_ensemble_oof.npy")

    mb = {"v6arm": REPO / "EXP" / "exp283" / "artifacts" / "modelb" / "v6arm_s42" / "oof.npy"}
    for v in ("naive", "strict", "rebuilt"):
        p = ART / "modelb" / f"{v}_s42" / "oof.npy"
        if p.exists():
            mb[v] = p
    models = {k: L(p) for k, p in mb.items()}

    out = {"standalone": {}, "residual_corr": {}, "blend": {}, "gate": {}}

    # ---- 行順ゲート: 我々の OOF が canonical と同じ行順か(v6arm の既知値で確認)
    out["gate"]["v6arm_rmse_matches_exp283"] = abs(rmse(models["v6arm"]) - 6.569728466218807) < 1e-6
    out["gate"]["flat_persistence"] = rmse(np.zeros_like(t))
    if not out["gate"]["v6arm_rmse_matches_exp283"]:
        raise SystemExit("行順ゲート失敗: v6arm の RMSE が exp283 の記録と一致しない")

    # ---- 単体
    for k, a in models.items():
        out["standalone"][f"modelb_{k}"] = rmse(a)
    out["standalone"]["yiyu_D_strict"] = rmse(D)
    for k, a in arms.items():
        out["standalone"][k] = rmse(a)
    out["standalone"]["yiyu_GSN"] = rmse(GSN)

    # ---- 残差相関
    for k, a in models.items():
        out["residual_corr"][k] = {
            n: float(np.corrcoef(a - t, arms[n] - t)[0, 1]) for n in ("sdf_e264", "sdf_e284fused", "warp", "hmm", "m2")
        }
        out["residual_corr"][k]["yiyu_D"] = float(np.corrcoef(a - t, D - t)[0, 1])
    out["residual_corr"]["yiyu_D"] = {
        n: float(np.corrcoef(D - t, arms[n] - t)[0, 1]) for n in ("sdf_e264", "sdf_e284fused", "warp", "hmm", "m2")
    }

    # ---- ブレンド: 「SDF を GBDT に食わせる」 vs 「線形層に残す」
    def do(name, armlist, labels):
        cv, w, _ = blend(armlist, t, fold)
        out["blend"][name] = {"cv": cv, "weights": dict(zip(labels, w))}
        print(f"{name:46s} CV={cv:.4f}  w={dict(zip(labels, np.round(w, 3)))}", flush=True)

    lab5 = ["modelb", "sdf", "warp", "hmm", "m2"]
    for k in models:
        do(f"{k} + SDF(e264) + WARP+HMM+M2", [models[k], arms["sdf_e264"], arms["warp"], arms["hmm"], arms["m2"]], lab5)
    for k in models:
        do(f"{k} + SDF(e284fused) + WARP+HMM+M2",
           [models[k], arms["sdf_e284fused"], arms["warp"], arms["hmm"], arms["m2"]], lab5)
    do("[参照] yiyu D + GSN + WARP + HMM + M2", [D, GSN, arms["warp"], arms["hmm"], arms["m2"]],
       ["D", "GSN", "warp", "hmm", "m2"])
    do("[参照] full249 + SDF(e284fused) + WARP+HMM+M2",
       [arms["full249"], arms["sdf_e284fused"], arms["warp"], arms["hmm"], arms["m2"]], lab5)

    (ART / "eval").mkdir(parents=True, exist_ok=True)
    (ART / "eval" / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print("\n=== 単体 CV ===")
    for k, v in sorted(out["standalone"].items(), key=lambda x: x[1]):
        print(f"  {k:26s} {v:8.4f}")
    print(f"\n[ok] {ART/'eval'/'eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
