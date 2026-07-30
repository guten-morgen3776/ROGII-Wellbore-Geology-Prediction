#!/usr/bin/env python3
"""Strict non-PF STRIDE blend audit for the U-centered variable-length beam.

All scalar weights are fitted on the other four Geo5 folds and applied to the
held fold.  The optional Route-A arm is also a discrete, non-PF lattice.  A
locked dU polynomial projection is reported as a deterministic shape readout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from du_projection_oof import load_geometry, metrics, project


def load_stride(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as pack:
        return (
            pack["truth"].astype(np.float64),
            pack["pred"].astype(np.float64),
            pack["wells"].astype(str),
        )


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--old-stride", type=Path, required=True)
    parser.add_argument("--u-beam", type=Path, required=True)
    parser.add_argument("--route-a", type=Path, required=True)
    parser.add_argument(
        "--physical",
        type=Path,
        help="optional nested physical/full249-style OOF arm (still non-PF)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    truth, old_stride, old_wells = load_stride(args.old_stride)
    new_truth, u_beam, new_wells = load_stride(args.u_beam)
    with np.load(args.route_a) as pack:
        route = pack["post_pred"].astype(np.float64)
        route_truth = pack["truth"].astype(np.float64)
        route_wells = pack["wells"].astype(str)
        route_folds = pack["folds"].astype(np.int8)
    wells, folds, dz, slices = load_geometry(args.data_root, args.fold_map)
    if not (
        np.array_equal(wells, old_wells)
        and np.array_equal(wells, new_wells)
        and np.array_equal(wells, route_wells)
        and np.array_equal(folds, route_folds)
        and np.allclose(truth, new_truth, atol=1e-5)
        and np.allclose(truth, route_truth, atol=1e-5)
    ):
        raise RuntimeError("OOF row alignment or truth mismatch")

    arms = {
        "old_stride": old_stride,
        "u_beam": u_beam,
        "route_a": route,
    }
    configs = {
        "old_stride": ["old_stride"],
        "u_beam": ["u_beam"],
        "old_u": ["old_stride", "u_beam"],
        "old_u_route": ["old_stride", "u_beam", "route_a"],
    }
    if args.physical is not None:
        physical = np.load(args.physical).astype(np.float64)
        if len(physical) != len(truth):
            raise RuntimeError("physical OOF row count mismatch")
        arms["physical"] = physical
        configs.update(
            {
                "physical": ["physical"],
                "physical_u": ["physical", "u_beam"],
                "physical_old_u": ["physical", "old_stride", "u_beam"],
                "physical_old_u_route": [
                    "physical",
                    "old_stride",
                    "u_beam",
                    "route_a",
                ],
            }
        )
    report: dict[str, object] = {
        "arms": {name: metrics(wells, truth, pred) for name, pred in arms.items()},
        "residual_correlation": pd.DataFrame(
            {name: truth - pred for name, pred in arms.items()}
        ).corr().to_dict(),
        "configs": {},
        "private_safe": True,
        "outerfold_honest_weights": True,
        "strict_non_pf": True,
    }
    summary_rows: list[dict] = []
    for config_name, names in configs.items():
        if len(names) == 1:
            raw = arms[names[0]].copy()
            coefficient_rows = [
                {
                    "held_fold": held,
                    f"weight_{names[0]}": 1.0,
                    "valid_rmse_raw": rmse(
                        truth[folds == held], raw[folds == held]
                    ),
                }
                for held in range(5)
            ]
        else:
            design = np.column_stack([arms[name] for name in names])
            raw = np.empty_like(truth)
            coefficient_rows = []
            for held in range(5):
                train = folds != held
                valid = ~train
                coefficient = np.linalg.solve(
                    design[train].T @ design[train],
                    design[train].T @ truth[train],
                )
                raw[valid] = design[valid] @ coefficient
                coefficient_rows.append(
                    {
                        "held_fold": held,
                        **{
                            f"weight_{name}": float(value)
                            for name, value in zip(names, coefficient)
                        },
                        "train_rmse_raw": rmse(
                            truth[train], design[train] @ coefficient
                        ),
                        "valid_rmse_raw": rmse(truth[valid], raw[valid]),
                    }
                )
        projected = project(raw, dz, slices, degree=4, raw_weight=0.3, iters=4)
        fold_raw = []
        fold_projected = []
        for row in coefficient_rows:
            held = int(row["held_fold"])
            valid = folds == held
            fold_raw.append(rmse(truth[valid], raw[valid]))
            fold_projected.append(rmse(truth[valid], projected[valid]))
            row["valid_rmse_projected"] = fold_projected[-1]
        config_report = {
            "raw": metrics(wells, truth, raw),
            "projected": metrics(wells, truth, projected),
            "fold_rmse_raw": fold_raw,
            "fold_rmse_projected": fold_projected,
            "weights": coefficient_rows,
            "members": names,
        }
        report["configs"][config_name] = config_report
        np.save(args.output / f"oof_{config_name}_raw.npy", raw.astype(np.float32))
        np.save(
            args.output / f"oof_{config_name}_projected.npy",
            projected.astype(np.float32),
        )
        pd.DataFrame(coefficient_rows).to_csv(
            args.output / f"weights_{config_name}.csv", index=False
        )
        for variant in ("raw", "projected"):
            summary_rows.append(
                {
                    "config": config_name,
                    "variant": variant,
                    **config_report[variant],
                    **{
                        f"fold{fold}_rmse": value
                        for fold, value in enumerate(
                            fold_raw if variant == "raw" else fold_projected
                        )
                    },
                }
            )
    summary = pd.DataFrame(summary_rows).sort_values("rmse")
    summary.to_csv(args.output / "summary.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
