#!/usr/bin/env python3
"""Geo5-OOF physical calibration head for the pure STRIDE path.

Features are restricted to current-well observable inputs, typewell response at
the STRIDE candidate, and the STRIDE path itself. Hidden TVT is used only as
the held-fold training target and metric.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def fill(x: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    return (
        pd.Series(np.asarray(x, dtype=np.float64))
        .interpolate(limit_direction="both")
        .bfill()
        .ffill()
        .fillna(fallback)
        .to_numpy(np.float64)
    )


def roll_mean(x: np.ndarray, window: int) -> np.ndarray:
    return (
        pd.Series(x)
        .rolling(window, center=True, min_periods=1)
        .mean()
        .to_numpy(np.float64)
    )


def roll_std(x: np.ndarray, window: int) -> np.ndarray:
    return (
        pd.Series(x)
        .rolling(window, center=True, min_periods=2)
        .std()
        .fillna(0.0)
        .to_numpy(np.float64)
    )


def safe_gradient(x: np.ndarray, md: np.ndarray) -> np.ndarray:
    if len(x) < 2:
        return np.zeros_like(x)
    return np.gradient(x, md, edge_order=1)


def diagnose(wells: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    frame = pd.DataFrame({"well": wells, "y": y, "p": p})
    means = frame.groupby("well", sort=False)[["y", "p"]].transform("mean")
    level = means["y"].to_numpy() - means["p"].to_numpy()
    swing = (
        (frame["y"].to_numpy() - means["y"].to_numpy())
        - (frame["p"].to_numpy() - means["p"].to_numpy())
    )
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "level": float(np.sqrt(np.mean(level**2))),
        "swing": float(np.sqrt(np.mean(swing**2))),
        "rows": int(len(y)),
        "wells": int(pd.Series(wells).nunique()),
    }


def build_matrix(
    data_root: Path,
    fold_path: Path,
    stride_path: Path,
    surface_predictions_path: Path | None = None,
    allow_train_only_raw_surfaces: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    fold_map = (
        pd.read_csv(fold_path, dtype={"well_id": str})
        .set_index("well_id")["fold"]
        .astype(int)
    )
    stride = np.load(stride_path).astype(np.float64)
    surface_predictions: dict[str, np.ndarray] | None = None
    surface_uncertainty: dict[str, np.ndarray] | None = None
    if surface_predictions_path is not None:
        with np.load(surface_predictions_path) as pack:
            surface_predictions = {
                col: pack[col].astype(np.float64)
                for col in ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
            }
            surface_uncertainty = {
                col: (
                    pack[f"{col}_std"].astype(np.float64)
                    if f"{col}_std" in pack.files
                    else np.zeros_like(pack[col], dtype=np.float64)
                )
                for col in ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
            }
    names = [
        "stride",
        "stride_abs",
        "stride_rate",
        "candidate_tvt_abs",
        "candidate_u",
        "candidate_u_vs_heel",
        "md_abs",
        "md_delta",
        "md_frac",
        "md_log",
        "x_abs",
        "y_abs",
        "z_abs",
        "x_delta",
        "y_delta",
        "horizontal_delta",
        "azimuth_sin",
        "azimuth_cos",
        "z_delta",
        "z_rate",
        "local_z_rate",
        "local_x_rate",
        "local_y_rate",
        "gr",
        "gr_m21",
        "gr_m101",
        "gr_s21",
        "gr_s101",
        "gr_grad",
        "tw_expected_gr",
        "gr_minus_tw",
        "abs_gr_minus_tw",
        "tw_gr_grad",
        "tw_pos",
        "tw_room_lo",
        "tw_room_hi",
        "known_gr_mean",
        "known_gr_std",
        "known_cal_sigma",
        "known_tvt_rate",
        "candidate_vs_z",
        "known_u_mean",
        "known_u_std",
        "known_u_rate",
    ]
    formation_cols = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
    for col in formation_cols:
        names.extend(
            [
                f"{col}_surface",
                f"z_minus_{col}",
                f"candidate_u_minus_{col}",
                f"{col}_rate",
                f"{col}_surface_uncertainty",
            ]
        )
    for upper, lower in zip(formation_cols[:-1], formation_cols[1:]):
        names.append(f"gap_{upper}_{lower}")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    wells: list[np.ndarray] = []
    folds: list[np.ndarray] = []
    cursor = 0

    for hpath in sorted(data_root.glob("*__horizontal_well.csv")):
        well = hpath.name.split("__")[0]
        twpath = data_root / f"{well}__typewell.csv"
        hw = pd.read_csv(hpath)
        tw = pd.read_csv(twpath)
        known = hw["TVT_input"].notna().to_numpy()
        hidden = ~known
        n = int(hidden.sum())
        row_start = cursor
        sp = stride[row_start : row_start + n]
        cursor += n

        md = fill(pd.to_numeric(hw["MD"], errors="coerce").to_numpy(), 0.0)
        z = fill(pd.to_numeric(hw["Z"], errors="coerce").to_numpy(), 0.0)
        xcoord = fill(pd.to_numeric(hw["X"], errors="coerce").to_numpy(), 0.0)
        ycoord = fill(pd.to_numeric(hw["Y"], errors="coerce").to_numpy(), 0.0)
        gr = fill(pd.to_numeric(hw["GR"], errors="coerce").to_numpy(), 85.0)
        tvt_in = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(float)
        truth = pd.to_numeric(hw.loc[hidden, "TVT"], errors="coerce").to_numpy(float)
        last_tvt = float(tvt_in[known][-1])
        last_md = float(md[known][-1])
        last_z = float(z[known][-1])
        last_x = float(xcoord[known][-1])
        last_y = float(ycoord[known][-1])
        hmd = md[hidden]
        md_delta = np.maximum(hmd - last_md, 1e-3)
        md_frac = md_delta / max(float(md_delta[-1]), 1.0)
        hx_delta = xcoord[hidden] - last_x
        hy_delta = ycoord[hidden] - last_y
        horizontal_delta = np.sqrt(hx_delta**2 + hy_delta**2)
        horizontal_safe = np.maximum(horizontal_delta, 1e-6)

        tw_tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(float)
        tw_gr = fill(pd.to_numeric(tw["GR"], errors="coerce").to_numpy(), 85.0)
        order = np.argsort(tw_tvt)
        tw_tvt, tw_gr = tw_tvt[order], tw_gr[order]
        uniq, idx = np.unique(tw_tvt, return_index=True)
        tw_tvt, tw_gr = uniq, tw_gr[idx]
        x_known = np.interp(tvt_in[known], tw_tvt, tw_gr)
        cal_offset = float(np.nanmedian(gr[known] - x_known))
        tw_cal = tw_gr + cal_offset
        cal_resid = gr[known] - np.interp(tvt_in[known], tw_tvt, tw_cal)
        cal_sigma = float(np.clip(np.nanstd(cal_resid), 8.0, 55.0))

        cand_tvt = last_tvt + sp
        cand_u = cand_tvt + z[hidden]
        known_u = tvt_in[known] + z[known]
        tw_expected = np.interp(cand_tvt, tw_tvt, tw_cal)
        tw_grad_grid = safe_gradient(tw_cal, tw_tvt)
        tw_grad = np.interp(cand_tvt, tw_tvt, tw_grad_grid)
        hgr = gr[hidden]
        gr_m21 = roll_mean(gr, 21)[hidden]
        gr_m101 = roll_mean(gr, 101)[hidden]
        gr_s21 = roll_std(gr, 21)[hidden]
        gr_s101 = roll_std(gr, 101)[hidden]
        gr_grad = safe_gradient(gr, md)[hidden]
        local_z_rate = -safe_gradient(z, md)[hidden]
        local_x_rate = safe_gradient(xcoord, md)[hidden]
        local_y_rate = safe_gradient(ycoord, md)[hidden]
        stride_rate = safe_gradient(sp, hmd)

        kmd = md[known]
        ktvt = tvt_in[known]
        tail = kmd >= kmd[-1] - 300.0
        if int(tail.sum()) >= 8:
            known_tvt_rate = float(np.polyfit(kmd[tail], ktvt[tail], 1)[0])
            known_u_rate = float(np.polyfit(kmd[tail], known_u[tail], 1)[0])
        else:
            known_tvt_rate = 0.0
            known_u_rate = 0.0

        tw_span = max(float(tw_tvt[-1] - tw_tvt[0]), 1.0)
        residual = hgr - tw_expected
        matrix_parts = [
            sp,
            np.abs(sp),
            stride_rate,
            cand_tvt,
            cand_u,
            cand_u - float(known_u[-1]),
            hmd,
            md_delta,
            md_frac,
            np.log1p(md_delta),
            xcoord[hidden],
            ycoord[hidden],
            z[hidden],
            hx_delta,
            hy_delta,
            horizontal_delta,
            hy_delta / horizontal_safe,
            hx_delta / horizontal_safe,
            -(z[hidden] - last_z),
            -(z[hidden] - last_z) / md_delta,
            local_z_rate,
            local_x_rate,
            local_y_rate,
            hgr,
            gr_m21,
            gr_m101,
            gr_s21,
            gr_s101,
            gr_grad,
            tw_expected,
            residual,
            np.abs(residual),
            tw_grad,
            (cand_tvt - tw_tvt[0]) / tw_span,
            cand_tvt - tw_tvt[0],
            tw_tvt[-1] - cand_tvt,
            np.full(n, float(np.mean(gr[known]))),
            np.full(n, float(np.std(gr[known]))),
            np.full(n, cal_sigma),
            np.full(n, known_tvt_rate),
            sp + (z[hidden] - last_z),
            np.full(n, float(np.mean(known_u))),
            np.full(n, float(np.std(known_u))),
            np.full(n, known_u_rate),
        ]
        surface_hidden: dict[str, np.ndarray] = {}
        for col in formation_cols:
            if surface_predictions is not None:
                hs = surface_predictions[col][row_start : row_start + n]
                hs_uncertainty = surface_uncertainty[col][
                    row_start : row_start + n
                ]
                surface = None
            elif allow_train_only_raw_surfaces and col in hw.columns:
                surface = fill(
                    pd.to_numeric(hw[col], errors="coerce").to_numpy(),
                    float(np.nanmedian(z)),
                )
                hs = surface[hidden]
                hs_uncertainty = np.zeros(n, dtype=np.float64)
            else:
                surface = np.full(len(hw), float(np.nanmedian(z)))
                hs = surface[hidden]
                hs_uncertainty = np.zeros(n, dtype=np.float64)
            surface_hidden[col] = hs
            matrix_parts.extend(
                [
                    hs,
                    z[hidden] - hs,
                    cand_u - hs,
                    (
                        safe_gradient(hs, hmd)
                        if surface is None
                        else safe_gradient(surface, md)[hidden]
                    ),
                    hs_uncertainty,
                ]
            )
        for upper, lower in zip(formation_cols[:-1], formation_cols[1:]):
            matrix_parts.append(surface_hidden[upper] - surface_hidden[lower])
        matrix = np.column_stack(matrix_parts).astype(np.float32)
        xs.append(matrix)
        ys.append((truth - last_tvt).astype(np.float32))
        wells.append(np.repeat(well, n))
        folds.append(np.repeat(int(fold_map.loc[well]), n).astype(np.int8))

    if cursor != len(stride):
        raise RuntimeError(f"STRIDE alignment mismatch: {cursor} != {len(stride)}")
    if surface_predictions is not None:
        for col, values in surface_predictions.items():
            if cursor != len(values):
                raise RuntimeError(
                    f"Surface alignment mismatch for {col}: {cursor} != {len(values)}"
                )
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        stride.astype(np.float32),
        np.concatenate(wells),
        np.concatenate(folds),
        names,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--stride-oof", type=Path, required=True)
    parser.add_argument("--surface-predictions", type=Path)
    parser.add_argument(
        "--allow-train-only-raw-surfaces",
        action="store_true",
        help="Diagnostic only: these columns are absent from the inference schema.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=800)
    parser.add_argument("--held-fold", type=int, default=-1)
    parser.add_argument("--no-save-features", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.035)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-data-in-leaf", type=int, default=500)
    parser.add_argument("--max-bin", type=int, default=127)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    X, y, stride, wells, folds, names = build_matrix(
        args.data_root,
        args.fold_map,
        args.stride_oof,
        args.surface_predictions,
        args.allow_train_only_raw_surfaces,
    )
    if not args.no_save_features:
        np.savez_compressed(
            args.output / "physical_features.npz",
            X=X,
            y=y,
            stride=stride,
            wells=wells,
            folds=folds,
            names=np.asarray(names),
        )
    target = y - stride
    oof_resid = np.full_like(y, np.nan)
    fold_rows = []
    held_folds = range(5) if args.held_fold < 0 else [args.held_fold]
    for held in held_folds:
        tr = folds != held
        va = ~tr
        train = lgb.Dataset(X[tr], label=target[tr], feature_name=names)
        valid = lgb.Dataset(X[va], label=target[va], reference=train)
        model = lgb.train(
            {
                "objective": "regression_l2",
                "metric": "rmse",
                "learning_rate": args.learning_rate,
                "num_leaves": args.num_leaves,
                "min_data_in_leaf": args.min_data_in_leaf,
                "feature_fraction": 0.9,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "lambda_l2": 3.0,
                "max_bin": args.max_bin,
                "num_threads": 8,
                "verbosity": -1,
                "seed": 1745,
            },
            train,
            num_boost_round=args.rounds,
            valid_sets=[valid],
            callbacks=[lgb.early_stopping(60), lgb.log_evaluation(100)],
        )
        oof_resid[va] = model.predict(X[va], num_iteration=model.best_iteration)
        pred = stride[va] + oof_resid[va]
        fold_rows.append({"fold": held, **diagnose(wells[va], y[va], pred)})
        model.save_model(str(args.output / f"fold{held}.txt"))
        if args.held_fold >= 0:
            np.savez_compressed(
                args.output / f"fold{held}_prediction.npz",
                row_index=np.flatnonzero(va),
                pred=pred.astype(np.float32),
                truth=y[va].astype(np.float32),
                stride=stride[va].astype(np.float32),
                wells=wells[va],
            )

    if args.held_fold >= 0:
        report = {
            "fold": args.held_fold,
            "metrics": fold_rows[0],
            "surface_predictions": str(args.surface_predictions),
            "nested_outer_fold": True,
        }
        pd.DataFrame(fold_rows).to_csv(
            args.output / "fold_metrics.csv", index=False
        )
        (args.output / "summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        return

    direct = stride + oof_resid
    strict = np.zeros_like(y)
    alphas = []
    for held in range(5):
        tr = folds != held
        va = ~tr
        r = oof_resid[tr].astype(np.float64)
        a = float(np.dot(r, y[tr] - stride[tr]) / max(np.dot(r, r), 1e-12))
        a = float(np.clip(a, 0.0, 1.25))
        strict[va] = stride[va] + a * oof_resid[va]
        alphas.append({"held_fold": held, "alpha": a})

    report = {
        "stride": diagnose(wells, y, stride),
        "direct": diagnose(wells, y, direct),
        "strict_meta_oof": diagnose(wells, y, strict),
        "alphas": alphas,
    }
    np.save(args.output / "oof_direct.npy", direct.astype(np.float32))
    np.save(args.output / "oof_strict.npy", strict.astype(np.float32))
    pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
