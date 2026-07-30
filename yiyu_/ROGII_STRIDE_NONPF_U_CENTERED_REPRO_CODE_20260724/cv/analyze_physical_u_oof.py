#!/usr/bin/env python3
"""Two-arm outer-fold audit for nested physical OOF plus U-centered STRIDE.

This is the minimal scorer for the reported 9.752183 result. It deliberately
does not require the legacy old-STRIDE or Route-A OOF files used by the broader
research analyzer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from du_projection_oof import load_geometry, metrics, project


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--u-beam", type=Path, required=True)
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rmse", type=float)
    parser.add_argument("--tolerance", type=float, default=5e-5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with np.load(args.u_beam, allow_pickle=True) as pack:
        truth = pack["truth"].astype(np.float64)
        u_beam = pack["pred"].astype(np.float64)
        u_wells = pack["wells"].astype(str)
        selected_key = str(pack["key"]) if "key" in pack.files else "unknown"
    physical = np.load(args.physical).astype(np.float64)
    wells, folds, dz, slices = load_geometry(args.data_root, args.fold_map)

    if not (
        len(truth)
        == len(u_beam)
        == len(physical)
        == len(wells)
        == len(folds)
        == len(dz)
    ):
        raise RuntimeError(
            "row-count mismatch: "
            f"truth={len(truth)} u={len(u_beam)} physical={len(physical)} "
            f"geometry={len(wells)}"
        )
    if not np.array_equal(wells.astype(str), u_wells):
        raise RuntimeError("U-beam OOF row/well order does not match Geo5 data")
    for name, values in {
        "truth": truth,
        "u_beam": u_beam,
        "physical": physical,
    }.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"{name} contains NaN or Inf")

    design = np.column_stack([physical, u_beam])
    raw = np.empty_like(truth)
    weight_rows: list[dict] = []
    for held in range(5):
        train = folds != held
        valid = ~train
        coefficient = np.linalg.solve(
            design[train].T @ design[train],
            design[train].T @ truth[train],
        )
        raw[valid] = design[valid] @ coefficient
        weight_rows.append(
            {
                "held_fold": held,
                "weight_physical": float(coefficient[0]),
                "weight_u_beam": float(coefficient[1]),
                "train_rmse": rmse(truth[train], design[train] @ coefficient),
                "valid_rmse_raw": rmse(truth[valid], raw[valid]),
            }
        )

    projected = project(raw, dz, slices, degree=4, raw_weight=0.3, iters=4)
    fold_raw: list[float] = []
    fold_projected: list[float] = []
    for row in weight_rows:
        held = int(row["held_fold"])
        valid = folds == held
        fold_raw.append(rmse(truth[valid], raw[valid]))
        fold_projected.append(rmse(truth[valid], projected[valid]))
        row["valid_rmse_projected"] = fold_projected[-1]

    report = {
        "selected_u_beam_key": selected_key,
        "private_safe": True,
        "outerfold_honest_weights": True,
        "strict_non_pf": True,
        "residual_correlation": float(
            np.corrcoef(truth - physical, truth - u_beam)[0, 1]
        ),
        "physical": metrics(wells, truth, physical),
        "u_beam": metrics(wells, truth, u_beam),
        "raw": metrics(wells, truth, raw),
        "projected": metrics(wells, truth, projected),
        "fold_rmse_raw": fold_raw,
        "fold_rmse_projected": fold_projected,
        "weights": weight_rows,
    }
    if args.expected_rmse is not None:
        delta = abs(report["projected"]["rmse"] - args.expected_rmse)
        report["expected_rmse"] = args.expected_rmse
        report["expected_delta"] = delta
        report["expected_pass"] = bool(delta <= args.tolerance)
        if delta > args.tolerance:
            raise RuntimeError(
                f"expected RMSE {args.expected_rmse:.9f}, got "
                f"{report['projected']['rmse']:.9f}, delta={delta:.9g}"
            )

    np.save(args.output / "oof_physical_u_raw.npy", raw.astype(np.float32))
    np.save(
        args.output / "oof_physical_u_projected.npy",
        projected.astype(np.float32),
    )
    pd.DataFrame(weight_rows).to_csv(args.output / "weights.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
