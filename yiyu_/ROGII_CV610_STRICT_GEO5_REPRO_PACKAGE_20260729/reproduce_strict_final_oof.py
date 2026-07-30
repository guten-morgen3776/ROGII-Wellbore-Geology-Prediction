#!/usr/bin/env python3
"""Portable reproduction of the formal strict-Geo5 CV6.101265 D OOF.

This script intentionally starts from frozen, row-aligned, honest OOF arms.
It reruns the final statistical layer: row-wise Winsorization, held-fold joint
simplex weight optimization, and the odd cubic calibration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parent
OOF = ROOT / "frozen_oof"
KAPPA = 1.25
ARM_NAMES = ["fg2_nupf_a2_m2", "gsn_ensemble", "warp", "hmm", "m2"]
ARM_FILES = [
    "d_strict_oof.npy",
    "gsn_ensemble_oof.npy",
    "warp_final_geo5_oof.npy",
    "hmm_oof.npy",
    "m2_foldout_oof.npy",
]
INITIAL = np.array([0.4666, 0.4461, 0.0753, 0.0120, 0.0], dtype=np.float64)
EXPECTED_CV = 6.101265172372747


def basis(value: np.ndarray) -> np.ndarray:
    return np.column_stack([value, value * np.abs(value), value**3])


def fit_cubic(value: np.ndarray, truth: np.ndarray) -> np.ndarray:
    design = basis(value)
    scale = np.maximum(np.sqrt(np.mean(design * design, axis=0)), 1e-12)
    coef, *_ = np.linalg.lstsq(design / scale, truth, rcond=None)
    return coef / scale


def winsorize(arms: np.ndarray) -> np.ndarray:
    median = np.median(arms, axis=0)
    spread = np.std(arms, axis=0)
    return np.clip(arms, median - KAPPA * spread, median + KAPPA * spread)


def solve_convex(covariance: np.ndarray) -> np.ndarray:
    count = covariance.shape[0]
    result = minimize(
        lambda w: float(w @ covariance @ w),
        np.full(count, 1.0 / count),
        jac=lambda w: 2.0 * covariance @ w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones_like(w),
        },
        options={"ftol": 1e-12, "maxiter": 150},
    )
    if not result.success:
        raise RuntimeError(f"convex initialization failed: {result.message}")
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum()


def profiled(weights: np.ndarray, arms: np.ndarray, truth: np.ndarray):
    value = weights @ arms
    coef = fit_cubic(value, truth)
    prediction = basis(value) @ coef
    residual = prediction - truth
    derivative = coef[0] + 2.0 * coef[1] * np.abs(value) + 3.0 * coef[2] * value**2
    gradient = 2.0 * np.mean(arms * (residual * derivative)[None, :], axis=1)
    return float(np.mean(residual**2)), gradient


def solve_profiled(arms: np.ndarray, truth: np.ndarray, starts: list[np.ndarray]):
    best = None
    for start in starts:
        result = minimize(
            lambda w: profiled(w, arms, truth),
            start,
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 1.0)] * arms.shape[0],
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1.0,
                "jac": lambda w: np.ones_like(w),
            },
            options={"ftol": 1e-12, "maxiter": 150},
        )
        if best is None or result.fun < best.fun:
            best = result
    if best is None or not best.success:
        raise RuntimeError("profiled weight solve failed")
    weights = np.maximum(best.x, 0.0)
    return weights / weights.sum()


def main() -> None:
    canonical = np.load(OOF / "canonical_compact.npz")
    truth = canonical["truth"].astype(np.float64)
    folds = canonical["folds"].astype(np.int8)
    arms_raw = np.vstack([np.load(OOF / name).astype(np.float64) for name in ARM_FILES])
    if arms_raw.shape != (len(ARM_NAMES), len(truth)) or not np.isfinite(arms_raw).all():
        raise RuntimeError("arm alignment or finite-value gate failed")
    arms = winsorize(arms_raw)
    prediction = np.empty_like(truth)
    rows = []
    for held in range(5):
        valid = folds == held
        train = ~valid
        residual = arms[:, train] - truth[train][None, :]
        convex = solve_convex((residual @ residual.T) / train.sum())
        weights = solve_profiled(
            arms[:, train],
            truth[train],
            [INITIAL, convex, np.full(len(ARM_NAMES), 1.0 / len(ARM_NAMES))],
        )
        coef = fit_cubic(weights @ arms[:, train], truth[train])
        prediction[valid] = basis(weights @ arms[:, valid]) @ coef
        fold_cv = float(np.sqrt(np.mean((prediction[valid] - truth[valid]) ** 2)))
        rows.append({
            "held_fold": held,
            "weights": dict(zip(ARM_NAMES, weights.tolist())),
            "cubic_coef": coef.tolist(),
            "valid_rmse": fold_cv,
        })
        print(f"fold={held} rmse={fold_cv:.12f} weights={weights}", flush=True)

    cv = float(np.sqrt(np.mean((prediction - truth) ** 2)))
    expected = np.load(OOF / "expected_strict_outer_oof.npy").astype(np.float64)
    delta = prediction - expected
    report = {
        "formal_outer_crossfit_cv": cv,
        "expected_cv": EXPECTED_CV,
        "cv_abs_delta": abs(cv - EXPECTED_CV),
        "expected_oof_rmse_delta": float(np.sqrt(np.mean(delta**2))),
        "expected_oof_max_abs_delta": float(np.max(np.abs(delta))),
        "folds": rows,
    }
    (ROOT / "reproduced_cv_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(ROOT / "reproduced_strict_outer_oof.npy", prediction.astype(np.float32))
    print(json.dumps(report, indent=2))
    if abs(cv - EXPECTED_CV) > 1e-8 or report["expected_oof_max_abs_delta"] > 1e-5:
        raise RuntimeError("numerical reproduction gate failed")


if __name__ == "__main__":
    main()
