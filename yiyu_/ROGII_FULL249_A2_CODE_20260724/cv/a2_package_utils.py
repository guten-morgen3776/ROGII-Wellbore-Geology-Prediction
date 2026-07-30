#!/usr/bin/env python3
"""Minimal helpers used by the packaged A2 blend script."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(pred: np.ndarray, truth: np.ndarray, wells: np.ndarray, folds: np.ndarray | None = None) -> dict:
    error = pred.astype(np.float64) - truth.astype(np.float64)
    codes, _ = pd.factorize(wells, sort=False)
    counts = np.bincount(codes).astype(np.float64)
    level = np.bincount(codes, weights=error) / counts
    swing = error - level[codes]
    well_rmse = np.sqrt(np.bincount(codes, weights=error * error) / counts)
    out = {
        "rmse": float(np.sqrt(np.mean(error * error))),
        "level_rmse": float(np.sqrt(np.mean(level[codes] ** 2))),
        "swing_rmse": float(np.sqrt(np.mean(swing * swing))),
        "mean_per_well_rmse": float(well_rmse.mean()),
    }
    if folds is not None:
        out["fold_rmse"] = [
            float(np.sqrt(np.mean(error[folds == f] ** 2))) for f in range(5)
        ]
    return out
