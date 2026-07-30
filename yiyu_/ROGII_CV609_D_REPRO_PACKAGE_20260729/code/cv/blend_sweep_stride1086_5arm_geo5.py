#!/usr/bin/env python3
"""Convex blend sweep for STRIDE-10.86 and the four canonical exp265 arms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


ROOT = Path("/root/rogii")
REPRO = ROOT / "experiments/repro_1086"
OUT = ROOT / "OOF/blend_sweep_stride1086_5arm_geo5_20260724"
NAMES = ["stride1086", "full249", "hmm_exp224", "warp_exp207", "gsn"]
PATHS = [
    REPRO / "crossfit_physical_route_pf_s32_p500_proj_repro/oof_projected.npy",
    ROOT / "OOF/OOF_exp265/full249_d.npy",
    ROOT / "OOF/OOF_exp265/hmm_d.npy",
    ROOT / "OOF/OOF_exp265/warp_d.npy",
    ROOT / "OOF/OOF_exp265/gsn_d.npy",
]
TRUTH_PATH = REPRO / "physical_lgb_v8_nested_l47/truth.npy"
WELLS_PATH = REPRO / "wells.npy"
FOLDS_PATH = REPRO / "folds.npy"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def solve_convex(gram: np.ndarray) -> np.ndarray:
    n = gram.shape[0]
    result = minimize(
        lambda w: float(w @ gram @ w),
        np.full(n, 1.0 / n),
        jac=lambda w: 2.0 * gram @ w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0), "jac": lambda w: np.ones(n)},
        options={"ftol": 1e-14, "maxiter": 2000, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"convex solve failed: {result.message}")
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()


def grid_1pct(gram: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Exhaust all 4,598,126 integer simplex points with 1% spacing."""
    best_sse = np.inf
    best = None
    evaluated = 0
    for a in range(101):
        for b in range(101 - a):
            for c in range(101 - a - b):
                remaining = 100 - a - b - c
                d = np.arange(remaining + 1, dtype=np.float64)
                weights = np.column_stack([
                    np.full_like(d, a), np.full_like(d, b), np.full_like(d, c), d, remaining - d,
                ]) / 100.0
                losses = np.einsum("bi,ij,bj->b", weights, gram, weights, optimize=True)
                index = int(np.argmin(losses))
                if losses[index] < best_sse:
                    best_sse = float(losses[index])
                    best = weights[index].copy()
                evaluated += len(d)
    if best is None:
        raise RuntimeError("empty grid")
    return best, best_sse, evaluated


def metrics(pred: np.ndarray, truth: np.ndarray, wells: np.ndarray, folds: np.ndarray) -> dict:
    error = pred.astype(np.float64) - truth
    codes, unique_wells = pd.factorize(wells, sort=False)
    counts = np.bincount(codes).astype(np.float64)
    levels = np.bincount(codes, weights=error) / counts
    swing = error - levels[codes]
    well_rmse = np.sqrt(np.bincount(codes, weights=error ** 2) / counts)
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "level_rmse": float(np.sqrt(np.mean(levels[codes] ** 2))),
        "swing_rmse": float(np.sqrt(np.mean(swing ** 2))),
        "mean_per_well_rmse": float(np.mean(well_rmse)),
        "fold_rmse": [float(np.sqrt(np.mean(error[folds == f] ** 2))) for f in range(5)],
    }


def main() -> None:
    truth = np.load(TRUTH_PATH).astype(np.float64)
    wells = np.load(WELLS_PATH).astype(str)
    folds = np.load(FOLDS_PATH).astype(np.int8)
    predictions = np.vstack([np.load(path).astype(np.float64) for path in PATHS])
    if predictions.shape != (5, truth.size) or wells.shape != truth.shape or folds.shape != truth.shape:
        raise RuntimeError("canonical shape gate failed")
    if not np.isfinite(predictions).all() or not np.isfinite(truth).all():
        raise RuntimeError("finite gate failed")
    if set(np.unique(folds).tolist()) != set(range(5)):
        raise RuntimeError("fold gate failed")

    residuals = predictions - truth[None, :]
    gram_all = residuals @ residuals.T / truth.size
    grid_weights, grid_mse, grid_count = grid_1pct(gram_all)
    continuous_weights = solve_convex(gram_all)
    grid_pred = grid_weights @ predictions
    continuous_pred = continuous_weights @ predictions

    crossfit_pred = np.empty_like(truth)
    fold_rows = []
    total_cross = residuals @ residuals.T
    for held_fold in range(5):
        valid = folds == held_fold
        valid_gram_sum = residuals[:, valid] @ residuals[:, valid].T
        train_count = int((~valid).sum())
        train_gram = (total_cross - valid_gram_sum) / train_count
        weights = solve_convex(train_gram)
        crossfit_pred[valid] = weights @ predictions[:, valid]
        fold_rows.append({
            "held_fold": held_fold,
            "train_rows": train_count,
            "valid_rows": int(valid.sum()),
            **{f"weight_{name}": float(weight) for name, weight in zip(NAMES, weights)},
            "train_objective_rmse": float(np.sqrt(weights @ train_gram @ weights)),
            "valid_rmse": float(np.sqrt(np.mean((crossfit_pred[valid] - truth[valid]) ** 2))),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "grid01_best_oof.npy", grid_pred.astype(np.float32))
    np.save(OUT / "continuous_full_oof.npy", continuous_pred.astype(np.float32))
    np.save(OUT / "crossfit_oof.npy", crossfit_pred.astype(np.float32))
    pd.DataFrame(fold_rows).to_csv(OUT / "crossfit_weights.csv", index=False)
    pd.DataFrame(gram_all, index=NAMES, columns=NAMES).to_csv(OUT / "residual_mse_gram.csv")

    arm_metrics = {name: metrics(pred, truth, wells, folds) for name, pred in zip(NAMES, predictions)}
    report = {
        "protocol": "canonical geo_kmeans_5fold; convex nonnegative weights summing to one; no intercept",
        "rows": int(truth.size),
        "wells": int(np.unique(wells).size),
        "fold_sha256": sha256(ROOT / "OOF/geo_kmeans_5fold.csv"),
        "truth_sha256": sha256(TRUTH_PATH),
        "assets": {name: {"path": str(path), "sha256": sha256(path)} for name, path in zip(NAMES, PATHS)},
        "arm_metrics": arm_metrics,
        "global_grid_1pct": {
            "points_evaluated": grid_count,
            "weights": dict(zip(NAMES, grid_weights.astype(float).tolist())),
            "quadratic_rmse": float(np.sqrt(grid_mse)),
            "metrics": metrics(grid_pred, truth, wells, folds),
            "note": "Descriptive full-OOF sweep; score is not an outer-crossfit estimate.",
        },
        "global_continuous_optimum": {
            "weights": dict(zip(NAMES, continuous_weights.astype(float).tolist())),
            "metrics": metrics(continuous_pred, truth, wells, folds),
            "note": "Deployment fixed weights fitted from all base OOF predictions.",
        },
        "strict_crossfit": {
            "fold_weights": fold_rows,
            "mean_weights": dict(zip(NAMES, np.mean([
                [row[f"weight_{name}"] for name in NAMES] for row in fold_rows
            ], axis=0).tolist())),
            "metrics": metrics(crossfit_pred, truth, wells, folds),
            "note": "Each held fold uses weights fitted only on the other four folds.",
        },
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
