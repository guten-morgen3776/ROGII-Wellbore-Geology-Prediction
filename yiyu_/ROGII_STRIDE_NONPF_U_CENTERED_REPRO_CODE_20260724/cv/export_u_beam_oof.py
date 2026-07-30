#!/usr/bin/env python3
"""Export the row-aligned prediction vector from a U-beam OOF pack."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from du_projection_oof import load_geometry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prediction-output", type=Path, required=True)
    parser.add_argument("--truth-output", type=Path)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=True) as pack:
        pred = pack["pred"].astype(np.float32)
        truth = pack["truth"].astype(np.float32)
        source_wells = pack["wells"].astype(str)
    wells, _folds, _dz, _slices = load_geometry(args.data_root, args.fold_map)
    if len(pred) != len(wells) or not np.array_equal(source_wells, wells.astype(str)):
        raise RuntimeError("U-beam pack is not aligned to the fixed Geo5 row order")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise RuntimeError("U-beam pack contains NaN or Inf")

    args.prediction_output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.prediction_output, pred)
    if args.truth_output is not None:
        args.truth_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.truth_output, truth)
    print(f"exported {len(pred)} rows -> {args.prediction_output}")


if __name__ == "__main__":
    main()
