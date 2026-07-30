#!/usr/bin/env python3
"""Outer-fold spatial reconstruction of train-only formation surfaces.

The organizer's ANCC/ASTNU/ASTNL/EGFDU/EGFDL/BUDA columns are unavailable in
the inference schema.  They may therefore be used only as training labels for
a fold-safe spatial surface model.  This script predicts them for each held
Geo5 fold from other-fold wells and writes arrays aligned to hidden rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SURFACES = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def design(x: np.ndarray, y: np.ndarray, x0: float, y0: float, degree: int) -> np.ndarray:
    dx = (np.asarray(x, dtype=np.float64) - x0) / 10000.0
    dy = (np.asarray(y, dtype=np.float64) - y0) / 10000.0
    cols = [np.ones_like(dx), dx, dy]
    if degree >= 2:
        cols.extend([dx * dx, dx * dy, dy * dy])
    return np.column_stack(cols)


def weighted_ridge(
    a: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float
) -> np.ndarray:
    sw = np.sqrt(np.maximum(w, 1e-12))
    aw = a * sw[:, None]
    yw = y * sw[:, None]
    reg = np.eye(a.shape[1], dtype=np.float64) * ridge
    reg[0, 0] = ridge * 1e-5
    return np.linalg.solve(aw.T @ aw + reg, aw.T @ yw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--samples-per-well", type=int, default=48)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=0.03)
    parser.add_argument("--distance-softening", type=float, default=5000.0)
    parser.add_argument(
        "--outer-held-fold",
        type=int,
        default=-1,
        help="If set, remove this fold from every surface fit; other folds remain inner-OOF.",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fold_map = (
        pd.read_csv(args.fold_map, dtype={"well_id": str})
        .set_index("well_id")["fold"]
        .astype(int)
    )
    records: dict[str, dict] = {}
    for hpath in sorted(args.data_root.glob("*__horizontal_well.csv")):
        well = hpath.name.split("__")[0]
        use = ["X", "Y", "TVT_input", *SURFACES]
        frame = pd.read_csv(hpath, usecols=lambda c: c in use)
        x = pd.to_numeric(frame["X"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(frame["Y"], errors="coerce").to_numpy(float)
        known = frame["TVT_input"].notna().to_numpy()
        idx = np.unique(
            np.linspace(
                0,
                len(frame) - 1,
                min(args.samples_per_well, len(frame)),
                dtype=int,
            )
        )
        labels = np.column_stack(
            [
                pd.to_numeric(frame.get(c), errors="coerce").to_numpy(float)
                if c in frame
                else np.full(len(frame), np.nan)
                for c in SURFACES
            ]
        )
        records[well] = {
            "x": x,
            "y": y,
            "known": known,
            "labels": labels,
            "sample_x": x[idx],
            "sample_y": y[idx],
            "sample_labels": labels[idx],
            "center": np.array([np.nanmean(x), np.nanmean(y)]),
            "fold": int(fold_map.loc[well]),
        }

    wells = list(records)
    centers = np.stack([records[w]["center"] for w in wells])
    folds = np.array([records[w]["fold"] for w in wells])
    hidden_predictions: dict[str, list[np.ndarray]] = {c: [] for c in SURFACES}
    metric_n = np.zeros(len(SURFACES), dtype=np.int64)
    metric_sse = np.zeros(len(SURFACES), dtype=np.float64)
    audit_rows: list[dict] = []

    for target_idx, well in enumerate(wells):
        rec = records[well]
        allowed_mask = folds != rec["fold"]
        if args.outer_held_fold >= 0:
            allowed_mask &= folds != args.outer_held_fold
        allowed = np.flatnonzero(allowed_mask)
        dist = np.sqrt(np.sum((centers[allowed] - rec["center"]) ** 2, axis=1))
        order = np.argsort(dist)[: min(args.neighbors, len(allowed))]
        neighbor_idx = allowed[order]
        x0, y0 = rec["center"]

        sx = np.concatenate([records[wells[j]]["sample_x"] for j in neighbor_idx])
        sy = np.concatenate([records[wells[j]]["sample_y"] for j in neighbor_idx])
        sl = np.concatenate(
            [records[wells[j]]["sample_labels"] for j in neighbor_idx], axis=0
        )
        point_weights = np.concatenate(
            [
                np.full(
                    len(records[wells[j]]["sample_x"]),
                    1.0
                    / (
                        args.distance_softening
                        + np.linalg.norm(records[wells[j]]["center"] - rec["center"])
                    ),
                )
                for j in neighbor_idx
            ]
        )
        a_train = design(sx, sy, x0, y0, args.degree)
        a_target = design(rec["x"], rec["y"], x0, y0, args.degree)
        pred = np.zeros((len(rec["x"]), len(SURFACES)), dtype=np.float64)
        for ci, col in enumerate(SURFACES):
            good = np.isfinite(sl[:, ci]) & np.isfinite(sx) & np.isfinite(sy)
            if int(good.sum()) < a_train.shape[1] + 4:
                pred[:, ci] = float(np.nanmedian(sl[:, ci]))
                continue
            beta = weighted_ridge(
                a_train[good],
                sl[good, ci : ci + 1],
                point_weights[good],
                args.ridge,
            )
            pred[:, ci] = a_target @ beta[:, 0]
            label = rec["labels"][:, ci]
            valid = np.isfinite(label) & np.isfinite(pred[:, ci])
            metric_n[ci] += int(valid.sum())
            metric_sse[ci] += float(np.sum((label[valid] - pred[valid, ci]) ** 2))

        hidden = ~rec["known"]
        for ci, col in enumerate(SURFACES):
            hidden_predictions[col].append(pred[hidden, ci].astype(np.float32))
        audit_rows.append(
            {
                "well_id": well,
                "fold": rec["fold"],
                "neighbors": len(neighbor_idx),
                "nearest_center_distance": float(dist[order[0]]),
                "furthest_used_distance": float(dist[order[-1]]),
                "hidden_rows": int(hidden.sum()),
            }
        )

    packed = {c: np.concatenate(hidden_predictions[c]) for c in SURFACES}
    packed["well_ids"] = np.asarray(wells)
    packed["folds"] = folds.astype(np.int8)
    np.savez_compressed(args.output, **packed)
    pd.DataFrame(audit_rows).to_csv(
        args.output.with_suffix(".well_audit.csv"), index=False
    )
    report = {
        "configuration": vars(args),
        "fold_sha256_note": "Predictions for each well use only wells in other Geo5 folds.",
        "surface_rmse": {
            c: float(np.sqrt(metric_sse[i] / max(metric_n[i], 1)))
            for i, c in enumerate(SURFACES)
        },
        "surface_rows": {c: int(metric_n[i]) for i, c in enumerate(SURFACES)},
        "hidden_rows": int(len(packed[SURFACES[0]])),
        "wells": len(wells),
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
