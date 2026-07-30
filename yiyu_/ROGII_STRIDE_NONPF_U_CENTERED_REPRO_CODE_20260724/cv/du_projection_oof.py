#!/usr/bin/env python3
"""Private-safe dU path projection for row-aligned ROGII OOF predictions.

The projection is a deterministic path-shape transform.  It only uses a
candidate TVT path plus current-well MD/Z and the visible heel; hidden TVT is
used exclusively for reporting metrics or selecting hyperparameters on the
other four outer folds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def metrics(wells: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict:
    frame = pd.DataFrame({"well": wells, "y": y, "p": pred})
    means = frame.groupby("well", sort=False)[["y", "p"]].transform("mean")
    level = means["y"].to_numpy() - means["p"].to_numpy()
    swing = (
        (frame["y"].to_numpy() - means["y"].to_numpy())
        - (frame["p"].to_numpy() - means["p"].to_numpy())
    )
    well_rmse = (
        frame.assign(se=(frame["y"] - frame["p"]) ** 2)
        .groupby("well", sort=False)["se"]
        .mean()
        .pow(0.5)
        .to_numpy()
    )
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "level": float(np.sqrt(np.mean(level**2))),
        "swing": float(np.sqrt(np.mean(swing**2))),
        "well_mean_rmse": float(np.mean(well_rmse)),
        "well_median_rmse": float(np.median(well_rmse)),
        "well_q90_rmse": float(np.quantile(well_rmse, 0.9)),
        "well_q95_rmse": float(np.quantile(well_rmse, 0.95)),
        "rows": int(len(y)),
        "wells": int(pd.Series(wells).nunique()),
    }


def robust_fit(s: np.ndarray, y: np.ndarray, degree: int, iters: int) -> np.ndarray:
    if len(s) < degree + 2:
        return y.copy()
    coeff = np.polyfit(s, y, degree)
    for _ in range(iters):
        resid = y - np.polyval(coeff, s)
        scale = np.median(np.abs(resid)) * 1.4826 + 1e-6
        weight = 1.0 / (1.0 + (resid / (2.0 * scale)) ** 2)
        coeff = np.polyfit(s, y, degree, w=weight)
    return np.polyval(coeff, s)


def load_geometry(
    data_root: Path, fold_map_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[slice]]:
    fold_map = (
        pd.read_csv(fold_map_path, dtype={"well_id": str})
        .set_index("well_id")["fold"]
        .astype(int)
    )
    wells: list[np.ndarray] = []
    folds: list[np.ndarray] = []
    dzs: list[np.ndarray] = []
    slices: list[slice] = []
    cursor = 0
    for path in sorted(data_root.glob("*__horizontal_well.csv")):
        well = path.name.split("__")[0]
        hw = pd.read_csv(path, usecols=["MD", "Z", "TVT_input"])
        known = hw["TVT_input"].notna().to_numpy()
        hidden = ~known
        n = int(hidden.sum())
        if n == 0:
            continue
        z = pd.to_numeric(hw["Z"], errors="coerce").interpolate(
            limit_direction="both"
        ).to_numpy(float)
        dzs.append(z[hidden] - float(z[known][-1]))
        wells.append(np.repeat(well, n))
        folds.append(np.repeat(int(fold_map.loc[well]), n).astype(np.int8))
        slices.append(slice(cursor, cursor + n))
        cursor += n
    return (
        np.concatenate(wells),
        np.concatenate(folds),
        np.concatenate(dzs),
        slices,
    )


def project(
    pred: np.ndarray,
    dz: np.ndarray,
    slices: list[slice],
    degree: int,
    raw_weight: float,
    iters: int,
) -> np.ndarray:
    out = np.empty_like(pred, dtype=np.float64)
    for sl in slices:
        n = sl.stop - sl.start
        s = np.linspace(1.0 / n, 1.0, n)
        d_u = pred[sl] + dz[sl]
        fit_u = robust_fit(s, d_u, degree, iters)
        projected_tvt = fit_u - dz[sl]
        out[sl] = raw_weight * pred[sl] + (1.0 - raw_weight) * projected_tvt
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--degrees", default="2,3,4,5")
    parser.add_argument("--raw-weights", default="0.0,0.15,0.3,0.45,0.6,0.75")
    parser.add_argument("--iters", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    pred = np.load(args.prediction).astype(np.float64)
    truth = np.load(args.truth).astype(np.float64)
    wells, folds, dz, slices = load_geometry(args.data_root, args.fold_map)
    if not (len(pred) == len(truth) == len(wells) == len(dz)):
        raise RuntimeError(
            f"alignment mismatch pred={len(pred)} truth={len(truth)} "
            f"wells={len(wells)} dz={len(dz)}"
        )

    degrees = [int(x) for x in args.degrees.split(",")]
    raw_weights = [float(x) for x in args.raw_weights.split(",")]
    candidates: dict[tuple[int, float], np.ndarray] = {}
    rows: list[dict] = []
    for degree in degrees:
        for raw_weight in raw_weights:
            key = (degree, raw_weight)
            candidates[key] = project(
                pred, dz, slices, degree, raw_weight, args.iters
            )
            rows.append(
                {
                    "degree": degree,
                    "raw_weight": raw_weight,
                    **metrics(wells, truth, candidates[key]),
                }
            )
    sweep = pd.DataFrame(rows).sort_values("rmse")
    sweep.to_csv(args.output / "projection_sweep_diagnostic.csv", index=False)

    locked_key = (4, 0.3)
    if locked_key not in candidates:
        locked = project(pred, dz, slices, *locked_key, args.iters)
    else:
        locked = candidates[locked_key]

    crossfit = np.empty_like(pred)
    choices: list[dict] = []
    for held in range(5):
        train = folds != held
        best_key = min(
            candidates,
            key=lambda key: float(
                np.sqrt(np.mean((truth[train] - candidates[key][train]) ** 2))
            ),
        )
        valid = ~train
        crossfit[valid] = candidates[best_key][valid]
        choices.append(
            {
                "held_fold": held,
                "degree": best_key[0],
                "raw_weight": best_key[1],
                "train_rmse": float(
                    np.sqrt(
                        np.mean(
                            (truth[train] - candidates[best_key][train]) ** 2
                        )
                    )
                ),
                "valid_rmse": float(
                    np.sqrt(
                        np.mean(
                            (truth[valid] - candidates[best_key][valid]) ** 2
                        )
                    )
                ),
            }
        )

    np.save(args.output / "oof_projection_locked_deg4_raw030.npy", locked.astype(np.float32))
    np.save(args.output / "oof_projection_crossfit.npy", crossfit.astype(np.float32))
    pd.DataFrame(choices).to_csv(args.output / "crossfit_choices.csv", index=False)
    report = {
        "input": metrics(wells, truth, pred),
        "locked_writeup_deg4_raw030": metrics(wells, truth, locked),
        "crossfit_selected": metrics(wells, truth, crossfit),
        "crossfit_choices": choices,
        "private_safe": True,
        "outerfold_honest_hyperparameter_selection": True,
    }
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
