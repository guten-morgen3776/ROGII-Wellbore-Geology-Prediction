#!/usr/bin/env python3
"""Track B relative_core direct synthesis per arm → 4-arm Winsor+held+cubic.

For each of full249 / warp / hmm / gsn-ensemble:
  X = [arm, pf_ancc_d-arm, beam_mean_d-arm, cal_proj_d-arm, noc_proj_d-arm]
  fold-honest Ridge(alpha=100) + StandardScaler → enhanced OOF

Then formal blend CV on the 4 enhanced arms:
  Winsor(κ=1.25) + held-fold convex + odd cubic  (CV6.09 D recipe)

protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
OUT = OOF / "arm_relative_core_direct_blend_geo5_20260802"
CORE = ["pf_ancc_d", "beam_mean_d", "cal_proj_d", "noc_proj_d"]
ARMS = {
    "full249": OOF / "full249_geo5fold_current/oof/oof.npy",
    "warp": OOF / "OOF_exp265/warp_d.npy",
    "hmm": OOF / "OOF_exp265/hmm_d.npy",
    "gsn_ensemble": OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy",
}
REF_CV609 = 6.093587739803292
KAPPA = 1.25
RIDGE_ALPHA = 100.0
PROTOCOL = "geo_kmeans_5fold + future_only_unknown_segment + private_safe"


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n")


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def relative_core_design(base: np.ndarray, path: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    cols = [base]
    labels = ["base"]
    for n in CORE:
        cols.append(path[n] - base)
        labels.append(f"delta_{n}")
    return np.column_stack(cols), labels


def fit_relative_oof(
    name: str,
    base: np.ndarray,
    path: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, dict]:
    X, labels = relative_core_design(base, path)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    pred = np.empty(len(y), dtype=np.float64)
    fold_rows = []
    model_dir = OUT / "models" / name
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"[fit] {name} features={labels}", flush=True)
    for held in range(5):
        tr = folds != held
        va = folds == held
        model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(X[tr], y[tr])
        pred[va] = model.predict(X[va])
        fr = rmse(pred[va], y[va])
        fold_rows.append({"fold": held, "rmse": fr, "n_rows": int(va.sum())})
        dump(model, model_dir / f"relative_core_fold{held}.joblib")
        print(f"  {name} fold={held} rmse={fr:.6f}", flush=True)
    base_r = rmse(base, y)
    enh_r = rmse(pred, y)
    meta = {
        "arm": name,
        "base_path": str(ARMS[name]),
        "base_rmse": base_r,
        "enhanced_rmse": enh_r,
        "delta_vs_base": enh_r - base_r,
        "residual_corr_vs_base": float(np.corrcoef(pred - y, base - y)[0, 1]),
        "features": labels,
        "folds": fold_rows,
    }
    print(f"  {name}: base={base_r:.6f} enh={enh_r:.6f} Δ={enh_r - base_r:+.6f}", flush=True)
    return pred.astype(np.float64), meta


def basis(v):
    return np.column_stack([v, v * np.abs(v), v**3])


def fit_cubic(v, truth):
    x = basis(v)
    scale = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 1e-12)
    coef, *_ = np.linalg.lstsq(x / scale, truth, rcond=None)
    return coef / scale


def winsorize(arms):
    median = np.median(arms, axis=0)
    spread = np.std(arms, axis=0)
    return np.clip(arms, median - KAPPA * spread, median + KAPPA * spread)


def profiled(weights, arms, truth):
    value = weights @ arms
    coef = fit_cubic(value, truth)
    pred = basis(value) @ coef
    residual = pred - truth
    derivative = coef[0] + 2 * coef[1] * np.abs(value) + 3 * coef[2] * value**2
    grad = 2 * np.mean(arms * (residual * derivative)[None, :], axis=1)
    return float(np.mean(residual**2)), grad


def solve_convex(gram):
    n = gram.shape[0]

    def obj(w):
        return float(w @ gram @ w), 2 * gram @ w

    best = None
    for start in (np.full(n, 1 / n), np.eye(n)[0], np.eye(n)[1]):
        res = minimize(
            obj,
            start,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 200},
        )
        if best is None or res.fun < best.fun:
            best = res
    w = np.maximum(best.x, 0)
    return w / w.sum()


def solve_profiled(arms, truth, starts):
    best = None
    for start in starts:
        res = minimize(
            lambda w: profiled(w, arms, truth),
            start,
            method="SLSQP",
            jac=True,
            bounds=[(0, 1)] * arms.shape[0],
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 150},
        )
        if best is None or res.fun < best.fun:
            best = res
    if best is None or not best.success:
        raise RuntimeError("profiled solve failed")
    w = np.maximum(best.x, 0)
    return w / w.sum()


def postprocess_4arm(enhanced: dict[str, np.ndarray], y: np.ndarray, folds: np.ndarray) -> dict:
    names = list(ARMS.keys())
    raw = np.vstack([enhanced[n] for n in names])
    if raw.shape != (4, len(y)) or not np.isfinite(raw).all():
        raise RuntimeError("arm align fail")
    arms = winsorize(raw)
    pred = np.empty_like(y)
    rows = []
    initial = np.array([0.45, 0.20, 0.15, 0.20], np.float64)
    for held in range(5):
        valid = folds == held
        train = ~valid
        residual = arms[:, train] - y[train][None, :]
        convex = solve_convex((residual @ residual.T) / train.sum())
        weights = solve_profiled(arms[:, train], y[train], [initial, convex, np.full(4, 0.25)])
        coef = fit_cubic(weights @ arms[:, train], y[train])
        pred[valid] = basis(weights @ arms[:, valid]) @ coef
        rows.append(
            {
                "held_fold": held,
                **{f"weight_{n}_enh": float(w) for n, w in zip(names, weights)},
                "cubic_coef": coef.tolist(),
                "valid_rmse": rmse(pred[valid], y[valid]),
            }
        )
        print(f"[post] held={held} cv={rows[-1]['valid_rmse']:.6f} w={weights}", flush=True)

    formal = rmse(pred, y)
    np.save(OUT / "joint_weight_cubic_outer_oof.npy", pred.astype(np.float32))
    pd.DataFrame(rows).to_csv(OUT / "fold_weights.csv", index=False)

    full_w = solve_profiled(
        arms,
        y,
        [initial, np.mean([[r[f"weight_{n}_enh"] for n in names] for r in rows], 0), np.full(4, 0.25)],
    )
    full_c = fit_cubic(full_w @ arms, y)
    full_pred = basis(full_w @ arms) @ full_c
    full_rmse = rmse(full_pred, y)
    return {
        "formal_outer_rmse": formal,
        "fullfit_diagnostic_rmse": full_rmse,
        "fullfit_weights": {f"{n}_enh": float(w) for n, w in zip(names, full_w)},
        "fold_rows": rows,
        "standalone_enhanced": {n: rmse(raw[i], y) for i, n in enumerate(names)},
    }


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    print("[load] canonical + bases", flush=True)
    df = pd.read_parquet(CANON, columns=["id", "well", "fold", "target"] + CORE)
    y = df["target"].to_numpy(np.float64)
    folds = df["fold"].to_numpy(np.int8)
    path = {c: df[c].to_numpy(np.float64) for c in CORE}
    if not np.isfinite(np.column_stack(list(path.values()))).all():
        raise RuntimeError("path arms non-finite")
    print(f"[load] rows={len(y)} wells={df['well'].nunique()}", flush=True)

    path_indiv = [{"name": c, "rmse": rmse(path[c], y)} for c in CORE]
    pd.DataFrame(path_indiv).to_csv(OUT / "path_arm_metrics.csv", index=False)

    enhanced: dict[str, np.ndarray] = {}
    per_arm = []
    for name, p in ARMS.items():
        base = np.load(p).astype(np.float64).reshape(-1)
        if len(base) != len(y):
            raise RuntimeError(f"{name} length mismatch")
        pred, meta = fit_relative_oof(name, base, path, y, folds)
        enhanced[name] = pred
        per_arm.append(meta)
        np.save(OUT / f"{name}_base.npy", base.astype(np.float32))
        np.save(OUT / f"{name}_relative_core_oof.npy", pred.astype(np.float32))

    print("[post] Winsor + held-fold convex + odd cubic", flush=True)
    post = postprocess_4arm(enhanced, y, folds)

    # residual correlation among enhanced arms
    resid = {n: enhanced[n] - y for n in ARMS}
    names = list(ARMS.keys())
    corr = {
        f"{a}|{b}": float(np.corrcoef(resid[a], resid[b])[0, 1])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }

    summary = {
        "protocol": PROTOCOL,
        "method": (
            "per-arm TrackB relative_core Ridge(α=100) on "
            "[arm, Δpf_ancc, Δbeam_mean, Δcal_proj, Δnoc_proj]; "
            "then Winsor(κ=1.25)+held-fold convex+odd cubic"
        ),
        "canonical": str(CANON),
        "core_path_arms": CORE,
        "per_arm": per_arm,
        "blend_standalone_rmse": post["standalone_enhanced"],
        "enhanced_residual_corr": corr,
        "formal_outer_rmse": post["formal_outer_rmse"],
        "fullfit_diagnostic_rmse": post["fullfit_diagnostic_rmse"],
        "fullfit_weights": post["fullfit_weights"],
        "fold_rows": post["fold_rows"],
        "ref_cv609_d": REF_CV609,
        "delta_vs_cv609_d": post["formal_outer_rmse"] - REF_CV609,
        "elapsed_s": time.time() - t0,
    }
    write_json(OUT / "SUMMARY.json", summary)
    (OUT / "RETRO.md").write_text(
        "\n".join(
            [
                "# Arm relative_core direct blend (Track B)",
                "",
                f"- protocol: `{PROTOCOL}`",
                f"- formal CV: **{post['formal_outer_rmse']:.6f}**",
                f"- vs CV6.09 D: {summary['delta_vs_cv609_d']:+.6f}",
                "",
                "## Per-arm",
                "",
                "| arm | base | relative_core | Δ |",
                "|---|---:|---:|---:|",
                *[
                    f"| {m['arm']} | {m['base_rmse']:.6f} | {m['enhanced_rmse']:.6f} | {m['delta_vs_base']:+.6f} |"
                    for m in per_arm
                ],
                "",
                f"- fullfit diagnostic: {post['fullfit_diagnostic_rmse']:.6f}",
                f"- fullfit weights: {post['fullfit_weights']}",
                "",
            ]
        )
        + "\n"
    )
    print("=== FINAL ===", flush=True)
    print(
        json.dumps(
            {
                "per_arm_enhanced": {m["arm"]: m["enhanced_rmse"] for m in per_arm},
                "per_arm_base": {m["arm"]: m["base_rmse"] for m in per_arm},
                "formal_outer_rmse": post["formal_outer_rmse"],
                "delta_vs_cv609_d": summary["delta_vs_cv609_d"],
                "fullfit_diagnostic_rmse": post["fullfit_diagnostic_rmse"],
                "fullfit_weights": post["fullfit_weights"],
                "enhanced_residual_corr": corr,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
