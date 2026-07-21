"""Evaluate a bounded residual-rate expert on the complete E126 replay.

WARP-lite learns the derivative of the remaining TVT residual rather than an
absolute TVT level. Predictions are integrated from zero at the last visible
TVT, smoothed, and softly capped before they can modify the frozen E126
alpha-zero control. The model uses only deployment-visible geometry, GR,
typewell alignment, formation surfaces, and the frozen base prediction.

The upstream E126 replay is behavioral pseudo-OOF because pretrained artifacts
may have seen replay wells. WARP itself is evaluated with well-isolated models:
four-fold OOF on a deterministic development split, followed by one untouched
well lockbox.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "outputs" / "e129_e126_cached_full_stack_merged"
DEFAULT_REPLAY = ROOT / "outputs" / "e116_ext_g0_full_replay"
DEFAULT_OUTPUT = ROOT / "outputs" / "e132_warp_lite_residual_rate"
FORMATION_COLUMNS = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA")
SHIFT_GRID = np.asarray((-12.0, -8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0, 12.0))


def rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    error = np.asarray(prediction, float) - np.asarray(target, float)
    return float(np.sqrt(np.mean(error * error)))


def safe_gradient(values: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    coordinates = np.asarray(coordinates, float)
    if len(values) < 2:
        return np.zeros(len(values), dtype=float)
    step = np.gradient(coordinates)
    step = np.where(np.abs(step) < 1e-6, 1.0, step)
    return np.gradient(values) / step


def rolling(
    values: np.ndarray,
    window: int,
    statistic: str = "mean",
) -> np.ndarray:
    series = pd.Series(np.asarray(values, float))
    roller = series.rolling(window, center=True, min_periods=1)
    if statistic == "mean":
        return roller.mean().to_numpy(float)
    if statistic == "std":
        return roller.std(ddof=0).fillna(0.0).to_numpy(float)
    if statistic == "median":
        return roller.median().to_numpy(float)
    raise ValueError(f"Unknown statistic: {statistic}")


def interpolate_gr(frame: pd.DataFrame) -> np.ndarray:
    return (
        pd.to_numeric(frame["GR"], errors="coerce")
        .interpolate(limit_direction="both")
        .fillna(pd.to_numeric(frame["GR"], errors="coerce").median())
        .fillna(0.0)
        .to_numpy(float)
    )


def prefix_features(horizontal: pd.DataFrame) -> dict[str, float]:
    tvt = pd.to_numeric(horizontal["TVT_input"], errors="coerce").to_numpy(float)
    md = pd.to_numeric(horizontal["MD"], errors="coerce").to_numpy(float)
    z = pd.to_numeric(horizontal["Z"], errors="coerce").to_numpy(float)
    known = np.flatnonzero(np.isfinite(tvt))
    if len(known) == 0:
        raise RuntimeError("Horizontal well has no visible TVT prefix")
    tail = known[-min(128, len(known)) :]
    u = tvt[tail] + z[tail]
    slope = float(np.median(safe_gradient(u, md[tail]))) if len(tail) > 2 else 0.0
    return {
        "last_known_row": float(known[-1]),
        "last_known_md": float(md[known[-1]]),
        "last_known_tvt": float(tvt[known[-1]]),
        "last_known_u": float(tvt[known[-1]] + z[known[-1]]),
        "known_rows": float(len(known)),
        "prefix_u_slope": slope,
        "prefix_tvt_span": float(np.nanmax(tvt[known]) - np.nanmin(tvt[known])),
    }


def typewell_alignment_features(
    horizontal_gr: np.ndarray,
    base_tvt: np.ndarray,
    typewell: pd.DataFrame,
) -> dict[str, np.ndarray]:
    tw = typewell.dropna(subset=["TVT", "GR"]).sort_values("TVT")
    tw_tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(float)
    tw_gr = pd.to_numeric(tw["GR"], errors="coerce").to_numpy(float)
    finite = np.isfinite(tw_tvt) & np.isfinite(tw_gr)
    tw_tvt = tw_tvt[finite]
    tw_gr = tw_gr[finite]
    if len(tw_tvt) < 3:
        zeros = np.zeros(len(base_tvt), dtype=float)
        return {
            "type_gr_base": zeros,
            "gr_type_mismatch": horizontal_gr.copy(),
            "type_gr_slope": zeros,
            "warp_shift_soft": zeros,
            "warp_shift_best": zeros,
            "warp_cost_zero": np.square(horizontal_gr),
            "warp_cost_gap": zeros,
            "warp_entropy": zeros,
        }

    expected = np.column_stack(
        [
            np.interp(
                base_tvt + shift,
                tw_tvt,
                tw_gr,
                left=tw_gr[0],
                right=tw_gr[-1],
            )
            for shift in SHIFT_GRID
        ]
    )
    squared = np.square(horizontal_gr[:, None] - expected)
    costs = np.column_stack(
        [rolling(squared[:, i], 31, "mean") for i in range(len(SHIFT_GRID))]
    )
    best_index = np.argmin(costs, axis=1)
    best_shift = SHIFT_GRID[best_index]
    sorted_cost = np.sort(costs, axis=1)
    gap = sorted_cost[:, 1] - sorted_cost[:, 0]
    scale = np.maximum(np.median(costs, axis=1), 25.0)
    logits = -(costs - costs.min(axis=1, keepdims=True)) / scale[:, None]
    weights = np.exp(np.clip(logits, -40.0, 0.0))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    soft_shift = weights @ SHIFT_GRID
    entropy = -np.sum(weights * np.log(np.maximum(weights, 1e-12)), axis=1)
    base_gr = expected[:, int(np.flatnonzero(SHIFT_GRID == 0.0)[0])]
    plus = np.interp(base_tvt + 0.5, tw_tvt, tw_gr)
    minus = np.interp(base_tvt - 0.5, tw_tvt, tw_gr)
    return {
        "type_gr_base": base_gr,
        "gr_type_mismatch": horizontal_gr - base_gr,
        "type_gr_slope": plus - minus,
        "warp_shift_soft": soft_shift,
        "warp_shift_best": best_shift,
        "warp_cost_zero": costs[:, int(np.flatnonzero(SHIFT_GRID == 0.0)[0])],
        "warp_cost_gap": gap,
        "warp_entropy": entropy,
    }


def build_well_rows(
    well: str,
    aligned: pd.DataFrame,
    test_dir: Path,
    base_column: str,
) -> pd.DataFrame:
    group = aligned[aligned["well"].astype(str) == str(well)].copy()
    group = group.sort_values("row_idx").reset_index(drop=True)
    horizontal = pd.read_csv(test_dir / f"{well}__horizontal_well.csv")
    typewell = pd.read_csv(test_dir / f"{well}__typewell.csv")
    rows = group["row_idx"].to_numpy(int)
    if np.any(rows < 0) or np.any(rows >= len(horizontal)):
        raise RuntimeError(f"{well}: aligned row index is outside horizontal file")

    prefix = prefix_features(horizontal)
    md_all = pd.to_numeric(horizontal["MD"], errors="coerce").to_numpy(float)
    x_all = pd.to_numeric(horizontal["X"], errors="coerce").to_numpy(float)
    y_all = pd.to_numeric(horizontal["Y"], errors="coerce").to_numpy(float)
    z_all = pd.to_numeric(horizontal["Z"], errors="coerce").to_numpy(float)
    gr_all = interpolate_gr(horizontal)
    md = md_all[rows]
    x = x_all[rows]
    y = y_all[rows]
    z = z_all[rows]
    gr = gr_all[rows]
    base = group[base_column].to_numpy(float)
    truth = group["tvt_true"].to_numpy(float)

    previous_md = np.r_[prefix["last_known_md"], md[:-1]]
    dmd = np.maximum(md - previous_md, 1e-3)
    previous_base = np.r_[prefix["last_known_tvt"], base[:-1]]
    base_rate = (base - previous_base) / dmd
    base_u = base + z
    previous_u = np.r_[prefix["last_known_u"], base_u[:-1]]
    base_u_rate = (base_u - previous_u) / dmd
    residual = truth - base
    target_rate = np.diff(np.r_[0.0, residual]) / dmd

    last_row = int(prefix["last_known_row"])
    last_x = float(x_all[last_row])
    last_y = float(y_all[last_row])
    last_z = float(z_all[last_row])
    md_since = np.maximum(md - prefix["last_known_md"], 0.0)
    md_span = max(float(md_since[-1]), 1.0)
    xy_distance = np.hypot(x - last_x, y - last_y)
    dz_rate = safe_gradient(z, md)
    d2z = safe_gradient(dz_rate, md)

    features = pd.DataFrame(
        {
            "id": group["id"].astype(str),
            "well": str(well),
            "row_idx": rows,
            "tvt_true": truth,
            "base": base,
            "target_residual": residual,
            "target_rate": target_rate,
            "dmd": dmd,
            "md_since": md_since,
            "log_md_since": np.log1p(md_since),
            "horizon_fraction": md_since / md_span,
            "relative_x": x - last_x,
            "relative_y": y - last_y,
            "relative_z": z - last_z,
            "xy_distance": xy_distance,
            "dz_dmd": dz_rate,
            "d2z_dmd2": d2z,
            "base_delta": base - prefix["last_known_tvt"],
            "base_rate": base_rate,
            "base_u_rate": base_u_rate,
            "base_rate_smooth31": rolling(base_rate, 31),
            "base_rate_smooth127": rolling(base_rate, 127),
            "base_curvature": safe_gradient(base_rate, md),
            "gr": gr,
            "gr_smooth5": rolling(gr, 5),
            "gr_smooth15": rolling(gr, 15),
            "gr_smooth31": rolling(gr, 31),
            "gr_smooth63": rolling(gr, 63),
            "gr_std15": rolling(gr, 15, "std"),
            "gr_std63": rolling(gr, 63, "std"),
            "gr_slope": safe_gradient(rolling(gr, 7), md),
            "known_rows": prefix["known_rows"],
            "hidden_rows": float(len(rows)),
            "prefix_u_slope": prefix["prefix_u_slope"],
            "prefix_tvt_span": prefix["prefix_tvt_span"],
        }
    )
    for name, values in typewell_alignment_features(gr, base, typewell).items():
        features[name] = values
    features["warp_shift_soft_smooth31"] = rolling(
        features["warp_shift_soft"].to_numpy(float), 31
    )
    features["warp_shift_rate"] = safe_gradient(
        features["warp_shift_soft_smooth31"].to_numpy(float), md
    )

    for formation in FORMATION_COLUMNS:
        if formation not in horizontal:
            features[f"u_minus_{formation.lower()}"] = 0.0
            features[f"{formation.lower()}_slope"] = 0.0
            continue
        surface = pd.to_numeric(horizontal[formation], errors="coerce").to_numpy(float)
        surface = (
            pd.Series(surface)
            .interpolate(limit_direction="both")
            .fillna(np.nanmedian(surface))
            .fillna(0.0)
            .to_numpy(float)
        )
        selected = surface[rows]
        features[f"u_minus_{formation.lower()}"] = base_u - selected
        features[f"{formation.lower()}_slope"] = safe_gradient(selected, md)
    return features


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        "id",
        "well",
        "row_idx",
        "tvt_true",
        "base",
        "target_residual",
        "target_rate",
    }
    return [column for column in frame.columns if column not in excluded]


def make_model(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="huber",
        n_estimators=450,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=5,
        min_child_samples=600,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=0.5,
        reg_lambda=12.0,
        max_bin=127,
        random_state=int(seed),
        n_jobs=-1,
        verbosity=-1,
    )


def training_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("well")["well"].transform("size").to_numpy(float)
    return np.sqrt(np.median(counts) / np.maximum(counts, 1.0))


def fit_predict(
    frame: pd.DataFrame,
    train_mask: np.ndarray,
    predict_mask: np.ndarray,
    columns: list[str],
    seed: int,
) -> tuple[np.ndarray, lgb.LGBMRegressor]:
    model = make_model(seed)
    target = np.clip(frame.loc[train_mask, "target_rate"].to_numpy(float), -0.08, 0.08)
    model.fit(
        frame.loc[train_mask, columns],
        target,
        sample_weight=training_weights(frame.loc[train_mask]),
    )
    prediction = model.predict(frame.loc[predict_mask, columns])
    return np.clip(np.asarray(prediction, float), -0.04, 0.04), model


def bounded_correction(
    frame: pd.DataFrame,
    rate_prediction: np.ndarray,
    *,
    smoothing_window: int,
    cap: float,
) -> np.ndarray:
    output = np.zeros(len(frame), dtype=float)
    rate_prediction = np.asarray(rate_prediction, float)
    for _, group in frame.groupby("well", sort=False):
        position = group.index.to_numpy(int)
        order = np.argsort(group["row_idx"].to_numpy(int))
        sorted_position = position[order]
        rate = rate_prediction[sorted_position]
        if smoothing_window >= 5 and len(rate) >= 5:
            window = min(
                int(smoothing_window),
                len(rate) if len(rate) % 2 else len(rate) - 1,
            )
            if window >= 5:
                rate = savgol_filter(rate, window, 2, mode="interp")
        raw = np.cumsum(rate * frame.loc[sorted_position, "dmd"].to_numpy(float))
        output[sorted_position] = float(cap) * np.tanh(raw / float(cap))
    return output


def split_is_lockbox(well: str) -> bool:
    digest = hashlib.sha256(str(well).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 4 == 0


def score_candidate(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    subset: np.ndarray,
    label: str,
) -> dict:
    target = frame["tvt_true"].to_numpy(float)
    base = frame["base"].to_numpy(float)
    selected = np.asarray(subset, bool)
    rows = {
        "candidate": label,
        "rows": int(selected.sum()),
        "wells": int(frame.loc[selected, "well"].nunique()),
        "base_rmse": rmse(target[selected], base[selected]),
        "candidate_rmse": rmse(target[selected], prediction[selected]),
    }
    rows["gain"] = rows["base_rmse"] - rows["candidate_rmse"]
    per_well = []
    for well, group in frame.loc[selected].groupby("well", sort=False):
        position = group.index.to_numpy(int)
        before = rmse(target[position], base[position])
        after = rmse(target[position], prediction[position])
        per_well.append((well, before, after, after - before))
    well_frame = pd.DataFrame(
        per_well,
        columns=("well", "base_rmse", "candidate_rmse", "delta_rmse"),
    )
    rows.update(
        {
            "wells_improved": int((well_frame["delta_rmse"] < 0).sum()),
            "wells_worsened": int((well_frame["delta_rmse"] > 0).sum()),
            "wells_regressed_gt_1": int((well_frame["delta_rmse"] > 1.0).sum()),
            "median_well_delta_rmse": float(well_frame["delta_rmse"].median()),
            "worst_well_delta_rmse": float(well_frame["delta_rmse"].max()),
            "mean_abs_move": float(np.mean(np.abs(prediction[selected] - base[selected]))),
            "p95_abs_move": float(
                np.quantile(np.abs(prediction[selected] - base[selected]), 0.95)
            ),
            "max_abs_move": float(np.max(np.abs(prediction[selected] - base[selected]))),
        }
    )
    return rows


def choose_development_policy(summary: pd.DataFrame) -> pd.Series:
    safe = summary[
        (summary["wells_regressed_gt_1"] <= 3)
        & (summary["worst_well_delta_rmse"] <= 2.5)
        & (summary["gain"] > 0.0)
    ]
    if safe.empty:
        raise RuntimeError("No development policy passed the preregistered safety gate")
    return safe.sort_values(
        ["candidate_rmse", "wells_regressed_gt_1", "worst_well_delta_rmse"]
    ).iloc[0]


def parse_policy(label: str) -> tuple[int, float, float]:
    fields = dict(part.split("=") for part in label.split("|")[1:])
    return int(fields["smooth"]), float(fields["cap"]), float(fields["weight"])


def bootstrap_well_gain(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    subset: np.ndarray,
    *,
    seeds: int = 2000,
) -> dict:
    selected = frame.loc[np.asarray(subset, bool)].copy()
    parts = []
    for _, group in selected.groupby("well", sort=False):
        position = group.index.to_numpy(int)
        truth = frame.loc[position, "tvt_true"].to_numpy(float)
        base = frame.loc[position, "base"].to_numpy(float)
        candidate = np.asarray(prediction, float)[position]
        parts.append(
            (
                float(np.sum(np.square(base - truth))),
                float(np.sum(np.square(candidate - truth))),
                int(len(position)),
            )
        )
    parts = np.asarray(parts, float)
    rng = np.random.default_rng(132)
    gains = []
    for _ in range(int(seeds)):
        sampled = parts[rng.integers(0, len(parts), len(parts))]
        before = np.sqrt(sampled[:, 0].sum() / sampled[:, 2].sum())
        after = np.sqrt(sampled[:, 1].sum() / sampled[:, 2].sum())
        gains.append(before - after)
    gains = np.asarray(gains, float)
    return {
        "bootstrap_seeds": int(seeds),
        "median_gain": float(np.median(gains)),
        "gain_ci95": [float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))],
        "positive_gain_probability": float(np.mean(gains > 0.0)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-column", default="mha_alpha000")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    aligned = pd.read_csv(args.input.resolve() / "aligned_predictions.csv.gz")
    aligned["well"] = aligned["well"].astype(str)
    test_dir = args.replay.resolve() / "c29_synthetic_data" / "test"
    wells = sorted(aligned["well"].unique())

    rows = [
        build_well_rows(well, aligned, test_dir, args.base_column)
        for well in wells
    ]
    frame = pd.concat(rows, ignore_index=True)
    frame.index = np.arange(len(frame))
    columns = feature_columns(frame)
    if not np.isfinite(frame[columns].to_numpy(float)).all():
        bad = frame[columns].columns[
            ~np.isfinite(frame[columns].to_numpy(float)).all(axis=0)
        ]
        raise RuntimeError(f"Non-finite WARP features: {list(bad)}")

    lock_wells = {well for well in wells if split_is_lockbox(well)}
    lock = frame["well"].isin(lock_wells).to_numpy()
    development = ~lock
    if len(lock_wells) < 20 or len(lock_wells) > 40:
        raise RuntimeError(f"Unexpected deterministic lockbox size: {len(lock_wells)}")

    development_rate = np.full(len(frame), np.nan, dtype=float)
    groups = frame.loc[development, "well"].to_numpy()
    development_index = frame.index[development].to_numpy(int)
    splitter = GroupKFold(n_splits=4)
    fold_rows = []
    for fold, (train_local, valid_local) in enumerate(
        splitter.split(development_index, groups=groups)
    ):
        train_index = development_index[train_local]
        valid_index = development_index[valid_local]
        train_mask = frame.index.isin(train_index)
        valid_mask = frame.index.isin(valid_index)
        prediction, _ = fit_predict(
            frame,
            train_mask,
            valid_mask,
            columns,
            seed=132 + fold,
        )
        development_rate[valid_index] = prediction
        fold_rows.append(
            {
                "fold": int(fold),
                "train_wells": int(frame.loc[train_mask, "well"].nunique()),
                "valid_wells": int(frame.loc[valid_mask, "well"].nunique()),
                "train_rows": int(train_mask.sum()),
                "valid_rows": int(valid_mask.sum()),
            }
        )
    if not np.isfinite(development_rate[development]).all():
        raise RuntimeError("Development OOF rate predictions are incomplete")

    lock_rate, final_model = fit_predict(
        frame,
        development,
        lock,
        columns,
        seed=1320,
    )
    all_rate = development_rate.copy()
    all_rate[lock] = lock_rate

    policies: dict[str, np.ndarray] = {}
    for smoothing in (15, 31, 63):
        for cap in (4.0, 8.0, 12.0):
            correction = bounded_correction(
                frame,
                all_rate,
                smoothing_window=smoothing,
                cap=cap,
            )
            for weight in (0.25, 0.50, 0.75, 1.0):
                label = f"warp|smooth={smoothing}|cap={cap:g}|weight={weight:g}"
                policies[label] = frame["base"].to_numpy(float) + weight * correction

    development_summary = pd.DataFrame(
        [
            score_candidate(frame, prediction, development, label)
            for label, prediction in policies.items()
        ]
    )
    selected = choose_development_policy(development_summary)
    selected_label = str(selected["candidate"])
    selected_prediction = policies[selected_label]
    lock_summary = score_candidate(
        frame,
        selected_prediction,
        lock,
        selected_label,
    )
    full_summary = score_candidate(
        frame,
        selected_prediction,
        np.ones(len(frame), dtype=bool),
        selected_label,
    )

    truth = frame["tvt_true"].to_numpy(float)
    base = frame["base"].to_numpy(float)
    correction = selected_prediction - base
    target_residual = truth - base
    correlations = {
        "development_correction_target_residual": float(
            np.corrcoef(correction[development], target_residual[development])[0, 1]
        ),
        "lockbox_correction_target_residual": float(
            np.corrcoef(correction[lock], target_residual[lock])[0, 1]
        ),
        "development_error_correlation": float(
            np.corrcoef(
                base[development] - truth[development],
                selected_prediction[development] - truth[development],
            )[0, 1]
        ),
        "lockbox_error_correlation": float(
            np.corrcoef(
                base[lock] - truth[lock],
                selected_prediction[lock] - truth[lock],
            )[0, 1]
        ),
    }

    development_summary.sort_values("candidate_rmse").to_csv(
        output / "development_policy_screen.csv",
        index=False,
    )
    pd.DataFrame(fold_rows).to_csv(output / "folds.csv", index=False)
    importance = pd.DataFrame(
        {
            "feature": columns,
            "gain": final_model.booster_.feature_importance(importance_type="gain"),
            "split": final_model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False)
    importance.to_csv(output / "feature_importance.csv", index=False)

    export = frame[
        ["id", "well", "row_idx", "tvt_true", "base", "target_residual"]
    ].copy()
    export["is_lockbox"] = lock
    export["warp_rate_oof_or_lock"] = all_rate
    export["warp_selected"] = selected_prediction
    export["warp_move"] = correction
    export.to_csv(
        output / "aligned_predictions.csv.gz",
        index=False,
        compression="gzip",
    )

    report = {
        "contract": {
            "upstream": "E126 full-stack no-contact behavioral pseudo-OOF",
            "warp_development": "4-fold GroupKFold by well",
            "warp_lockbox": "deterministic SHA256 25% well holdout, untouched by policy selection",
            "rows": int(len(frame)),
            "wells": int(len(wells)),
            "development_wells": int(frame.loc[development, "well"].nunique()),
            "lockbox_wells": int(frame.loc[lock, "well"].nunique()),
            "base_column": args.base_column,
        },
        "model": {
            "target": "clipped derivative of truth-minus-base residual per MD",
            "anchor": "zero residual correction at last visible TVT",
            "features": columns,
            "shift_grid_ft": SHIFT_GRID.tolist(),
        },
        "policy_selection": {
            "selected": selected.to_dict(),
            "safety_gate": {
                "max_development_wells_regressed_gt_1": 3,
                "max_development_worst_well_delta_rmse": 2.5,
                "requires_positive_development_gain": True,
            },
        },
        "lockbox": lock_summary,
        "full_behavioral": full_summary,
        "correlations": correlations,
        "lockbox_bootstrap": bootstrap_well_gain(
            frame,
            selected_prediction,
            lock,
        ),
        "limitations": [
            "E126 upstream pretrained artifacts may have seen replay wells.",
            "Only the WARP residual-rate learner is well-isolated.",
            "The policy grid is selected on development wells and evaluated once on the lockbox.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
