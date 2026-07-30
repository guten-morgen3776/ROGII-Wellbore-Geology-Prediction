#!/usr/bin/env python3
"""Convex fixed and fold-weight-crossfit blend for full249-A2 + GSN."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from a2_package_utils import metrics, sha256


ROOT = Path("/root/rogii")
REPRO = ROOT / "experiments/repro_1086"
OUT = ROOT / "OOF/blend_full249_a2_gsn_geo5_20260724"
A2 = ROOT / "OOF/full249_whs_a2_geo5_20260724/oof.npy"
GSN = ROOT / "OOF/OOF_exp265/gsn_d.npy"
TRUTH = REPRO / "truth.npy"
WELLS = REPRO / "wells.npy"
FOLDS = REPRO / "folds.npy"
FOLD_MAP = ROOT / "OOF/geo_kmeans_5fold.csv"


def fit_weight(y: np.ndarray, a2: np.ndarray, gsn: np.ndarray, mask: np.ndarray) -> float:
    delta = a2[mask] - gsn[mask]
    denominator = float(np.dot(delta, delta))
    if denominator <= 0.0:
        raise RuntimeError("degenerate A2/GSN delta")
    return float(np.clip(np.dot(y[mask] - gsn[mask], delta) / denominator, 0.0, 1.0))


def main() -> None:
    y = np.load(TRUTH).astype(np.float64)
    wells = np.load(WELLS).astype(str)
    folds = np.load(FOLDS).astype(np.int8)
    a2 = np.load(A2).astype(np.float64)
    gsn = np.load(GSN).astype(np.float64)
    if not all(array.shape == y.shape for array in (wells, folds, a2, gsn)):
        raise RuntimeError("shape gate failed")
    if not all(np.isfinite(array).all() for array in (y, a2, gsn)):
        raise RuntimeError("finite gate failed")

    all_rows = np.ones(len(y), dtype=bool)
    fixed_weight = fit_weight(y, a2, gsn, all_rows)
    fixed = fixed_weight * a2 + (1.0 - fixed_weight) * gsn
    crossfit = np.empty_like(y)
    fold_weights = []
    for held_fold in range(5):
        train = folds != held_fold
        valid = ~train
        weight = fit_weight(y, a2, gsn, train)
        crossfit[valid] = weight * a2[valid] + (1.0 - weight) * gsn[valid]
        fold_weights.append({
            "held_fold": held_fold,
            "weight_a2": weight,
            "weight_gsn": 1.0 - weight,
            "valid_rmse": float(np.sqrt(np.mean((y[valid] - crossfit[valid]) ** 2))),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "fixed_full_oof_best.npy", fixed.astype(np.float32))
    np.save(OUT / "crossfit_oof.npy", crossfit.astype(np.float32))
    report = {
        "protocol": "canonical geo_kmeans_5fold; convex full249-A2+GSN; no intercept",
        "warning": "A2 input is standard stacked OOF, not fully nested outer5 x inner4.",
        "rows": int(len(y)),
        "wells": int(np.unique(wells).size),
        "fold_sha256": sha256(FOLD_MAP),
        "inputs": {
            "full249_a2": {"path": str(A2), "sha256": sha256(A2)},
            "gsn": {"path": str(GSN), "sha256": sha256(GSN)},
            "truth": {"path": str(TRUTH), "sha256": sha256(TRUTH)},
        },
        "fixed_full_oof_best": {
            "weight_a2": fixed_weight,
            "weight_gsn": 1.0 - fixed_weight,
            "metrics": metrics(fixed, y, wells, folds),
            "note": "Weights fitted on all OOF rows; descriptive diagnostic only.",
        },
        "crossfit": {
            "fold_weights": fold_weights,
            "mean_weight_a2": float(np.mean([row["weight_a2"] for row in fold_weights])),
            "mean_weight_gsn": float(np.mean([row["weight_gsn"] for row in fold_weights])),
            "metrics": metrics(crossfit, y, wells, folds),
            "note": "Held-fold weight fitted only on the other four folds; formal blend CV conditional on the quarantined A2 OOF input.",
        },
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
