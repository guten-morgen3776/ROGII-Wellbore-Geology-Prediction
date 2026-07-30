#!/usr/bin/env python3
"""Assemble five held-fold physical prediction packs into one OOF vector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from du_projection_oof import load_geometry, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    wells, folds, _dz, _slices = load_geometry(args.data_root, args.fold_map)
    n = len(wells)
    prediction = np.full(n, np.nan, np.float64)
    truth = np.full(n, np.nan, np.float64)
    coverage = np.zeros(n, np.int8)
    fold_rows: list[dict] = []

    for held in range(5):
        path = args.input_root / f"outer{held}" / f"fold{held}_prediction.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=True) as pack:
            row_index = pack["row_index"].astype(np.int64)
            pred = pack["pred"].astype(np.float64)
            target = pack["truth"].astype(np.float64)
            packed_wells = pack["wells"].astype(str)
        if len(row_index) != len(pred) or len(pred) != len(target):
            raise RuntimeError(f"length mismatch in {path}")
        if not np.all(folds[row_index] == held):
            raise RuntimeError(f"{path} contains rows outside held fold {held}")
        if not np.array_equal(wells[row_index].astype(str), packed_wells):
            raise RuntimeError(f"well alignment mismatch in {path}")
        prediction[row_index] = pred
        truth[row_index] = target
        coverage[row_index] += 1
        fold_rows.append(
            {
                "fold": held,
                **metrics(wells[row_index], target, pred),
            }
        )

    if not np.all(coverage == 1):
        raise RuntimeError(
            f"OOF coverage failure: missing={(coverage == 0).sum()} "
            f"duplicate={(coverage > 1).sum()}"
        )
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise RuntimeError("assembled OOF contains NaN or Inf")

    report = {
        "metrics": metrics(wells, truth, prediction),
        "folds": fold_rows,
        "rows": n,
        "coverage_exactly_once": True,
    }
    np.save(args.output / "oof_direct.npy", prediction.astype(np.float32))
    np.save(args.output / "truth.npy", truth.astype(np.float32))
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
