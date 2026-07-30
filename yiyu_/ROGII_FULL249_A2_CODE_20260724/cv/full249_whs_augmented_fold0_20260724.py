#!/usr/bin/env python3
"""Fold0 screen: augment canonical full249 with WARP/HMM/STRIDE evidence.

This is a standard stacked-OOF screening experiment, not a fully nested
outer5 x inner4 estimate. All feature construction is private-safe and reads
no hidden horizontal TVT, but learned base OOFs used on outer-train rows are
not rebuilt inside fold0.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction/train"
FOLD_MAP = OOF / "geo_kmeans_5fold.csv"
BASE_ROOT = OOF / "full249_geo5fold_current"
FOLD_DIR = BASE_ROOT / "features/fold_0"
CANON_FRAME = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
CANON_WELLS = ROOT / "experiments/repro_1086/wells.npy"

FULL249 = OOF / "OOF_exp265/full249_d.npy"
WARP = OOF / "OOF_exp265/warp_d.npy"
HMM = OOF / "OOF_exp265/hmm_d.npy"
GSN = OOF / "OOF_exp265/gsn_d.npy"
STRIDE = OOF / "stride_nonpf_u_centered_repro_20260724/nonpf_physical_u_reproduction/oof_physical_u_projected.npy"
STRIDE_RAW = OOF / "stride_nonpf_u_centered_repro_20260724/nonpf_physical_u_reproduction/oof_physical_u_raw.npy"
STRIDE_U = OOF / "stride_nonpf_u_centered_repro_20260724/u_beam_oof.npy"
WARP_SG = OOF / "sg_path_strict_oof_div90_geo5_20260723/warp/warp_anchor_sg_path_features_strict_oof.parquet"
HMM_SG = OOF / "sg_path_strict_oof_div90_geo5_20260723/hmm/hmm_anchor_sg_path_features_strict_oof.parquet"

DEFAULT_OUT = OOF / "full249_whs_augmented_fold0_20260724"
OFFSETS = np.array([-12.0, -6.0, -3.0, 0.0, 3.0, 6.0, 12.0], dtype=np.float64)
WINDOWS = (101, 301, 801)
ARM_NAMES = ("full249", "warp", "hmm", "stride")
FOLD_BY_WELL = pd.read_csv(FOLD_MAP).set_index("well_id")["fold"].astype(int).to_dict()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_fill(values: np.ndarray, fallback: float) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=np.float64))
        .interpolate(limit_direction="both").bfill().ffill().fillna(fallback)
        .to_numpy(np.float64)
    )


def gradient(values: np.ndarray, md: np.ndarray) -> np.ndarray:
    if len(values) < 2:
        return np.zeros_like(values, dtype=np.float64)
    md_safe = np.asarray(md, dtype=np.float64).copy()
    for i in range(1, len(md_safe)):
        if md_safe[i] <= md_safe[i - 1]:
            md_safe[i] = md_safe[i - 1] + 1e-3
    return np.gradient(np.asarray(values, dtype=np.float64), md_safe, edge_order=1)


def rolling(values: np.ndarray, window: int, op: str = "mean") -> np.ndarray:
    roller = pd.Series(np.asarray(values, dtype=np.float64)).rolling(window, center=True, min_periods=1)
    if op == "mean":
        return roller.mean().to_numpy(np.float64)
    if op == "std":
        return roller.std(ddof=0).fillna(0.0).to_numpy(np.float64)
    if op == "max":
        return roller.max().to_numpy(np.float64)
    raise ValueError(op)


def replay_features(
    arm: str,
    drift: np.ndarray,
    *,
    last_tvt: float,
    md: np.ndarray,
    z: np.ndarray,
    gr: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    cal_sigma: float,
) -> list[tuple[str, np.ndarray]]:
    tvt = last_tvt + drift
    grid = tvt[:, None] + OFFSETS[None, :]
    expected = np.empty_like(grid)
    for j in range(len(OFFSETS)):
        expected[:, j] = np.interp(grid[:, j], tw_tvt, tw_gr)
    emission = np.log1p(((gr[:, None] - expected) / cal_sigma) ** 2)
    center = emission[:, 3]
    minimum = emission.min(axis=1)
    best_shift = OFFSETS[emission.argmin(axis=1)]
    logits = -(emission - minimum[:, None]) / 0.5
    weights = np.exp(np.clip(logits, -50.0, 0.0))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    shift_mean = weights @ OFFSETS
    shift_std = np.sqrt(np.maximum(weights @ (OFFSETS ** 2) - shift_mean ** 2, 0.0))
    entropy = -np.sum(weights * np.log(np.maximum(weights, 1e-12)), axis=1)
    rate = gradient(drift, md)
    drilled = -gradient(z, md)
    rate_resid = rate - drilled
    transition = 2.0 * np.log1p((rate_resid / 0.04) ** 2)
    u_rough = np.abs(gradient(rate_resid, md) * 120.0)
    outside = np.maximum(tw_tvt[0] - tvt, 0.0) + np.maximum(tvt - tw_tvt[-1], 0.0)
    gap = center - minimum
    cols = [
        (f"replay_{arm}_em", center),
        (f"replay_{arm}_em_min", minimum),
        (f"replay_{arm}_em_gap", gap),
        (f"replay_{arm}_best_shift", best_shift),
        (f"replay_{arm}_shift_mean", shift_mean),
        (f"replay_{arm}_shift_std", shift_std),
        (f"replay_{arm}_entropy", entropy),
        (f"replay_{arm}_mass3", weights[:, 2:5].sum(axis=1)),
        (f"replay_{arm}_mass6", weights[:, 1:6].sum(axis=1)),
        (f"replay_{arm}_rate_resid", rate_resid),
        (f"replay_{arm}_transition", transition),
        (f"replay_{arm}_u_rough", u_rough),
        (f"replay_{arm}_outside", outside),
    ]
    for label, values in (("em", center), ("gap", gap), ("transition", transition)):
        for window in WINDOWS:
            cols.append((f"replay_{arm}_{label}_mean{window}", rolling(values, window)))
    return cols


def build_one(
    hpath: Path,
    start: int,
    end: int,
    f249: np.ndarray,
    warp: np.ndarray,
    hmm: np.ndarray,
    stride: np.ndarray,
    stride_raw: np.ndarray,
    stride_u: np.ndarray,
) -> tuple[int, int, np.ndarray, list[str], dict]:
    well = hpath.name.split("__")[0]
    hw = pd.read_csv(hpath, usecols=["MD", "Z", "GR", "TVT_input"])
    tw = pd.read_csv(hpath.parent / f"{well}__typewell.csv", usecols=["TVT", "GR"])
    tvt_input = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(np.float64)
    known = np.isfinite(tvt_input)
    hidden = ~known
    if int(hidden.sum()) != end - start:
        raise RuntimeError(f"{well}: hidden-row mismatch")
    md = finite_fill(pd.to_numeric(hw["MD"], errors="coerce").to_numpy(), 0.0)[hidden]
    z = finite_fill(pd.to_numeric(hw["Z"], errors="coerce").to_numpy(), 0.0)[hidden]
    gr_all = finite_fill(pd.to_numeric(hw["GR"], errors="coerce").to_numpy(), 85.0)
    gr = gr_all[hidden]
    last_tvt = float(tvt_input[known][-1])

    tw_tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float64)
    tw_gr = finite_fill(pd.to_numeric(tw["GR"], errors="coerce").to_numpy(), 85.0)
    order = np.argsort(tw_tvt)
    tw_tvt, tw_gr = tw_tvt[order], tw_gr[order]
    tw_tvt, unique = np.unique(tw_tvt, return_index=True)
    tw_gr = tw_gr[unique]
    known_expected = np.interp(tvt_input[known], tw_tvt, tw_gr)
    cal_offset = float(np.median(gr_all[known] - known_expected))
    tw_cal = tw_gr + cal_offset
    known_resid = gr_all[known] - np.interp(tvt_input[known], tw_tvt, tw_cal)
    cal_sigma = float(np.clip(np.std(known_resid), 8.0, 55.0))

    paths = np.column_stack([f249, warp, hmm, stride]).astype(np.float64)
    whs = paths[:, 1:]
    all_mean = paths.mean(axis=1)
    all_median = np.median(paths, axis=1)
    whs_mean = whs.mean(axis=1)
    whs_median = np.median(whs, axis=1)
    cols: list[tuple[str, np.ndarray]] = [
        ("path_full249_d", paths[:, 0]),
        ("path_warp_d", paths[:, 1]),
        ("path_hmm_d", paths[:, 2]),
        ("path_stride_d", paths[:, 3]),
        ("path_warp_minus_full249", paths[:, 1] - paths[:, 0]),
        ("path_hmm_minus_full249", paths[:, 2] - paths[:, 0]),
        ("path_stride_minus_full249", paths[:, 3] - paths[:, 0]),
        ("path_abs_warp_minus_full249", np.abs(paths[:, 1] - paths[:, 0])),
        ("path_abs_hmm_minus_full249", np.abs(paths[:, 2] - paths[:, 0])),
        ("path_abs_stride_minus_full249", np.abs(paths[:, 3] - paths[:, 0])),
    ]
    cols.extend([
        ("cons_whs_mean", whs_mean),
        ("cons_whs_median", whs_median),
        ("cons_whs_std", whs.std(axis=1)),
        ("cons_whs_range", whs.max(axis=1) - whs.min(axis=1)),
        ("cons_all_mean", all_mean),
        ("cons_all_median", all_median),
        ("cons_all_std", paths.std(axis=1)),
        ("cons_all_range", paths.max(axis=1) - paths.min(axis=1)),
        ("cons_whs_minus_full249", whs_median - paths[:, 0]),
        ("cons_all_minus_full249", all_median - paths[:, 0]),
        ("cons_warp_minus_hmm", paths[:, 1] - paths[:, 2]),
        ("cons_warp_minus_stride", paths[:, 1] - paths[:, 3]),
        ("cons_hmm_minus_stride", paths[:, 2] - paths[:, 3]),
        ("cons_sign_positive_count", (paths > 0).sum(axis=1)),
        ("cons_sign_agree", (np.abs(np.sign(paths).sum(axis=1)) == 4).astype(np.float64)),
    ])

    drilled = -gradient(z, md)
    for j, arm in enumerate(ARM_NAMES):
        rate = gradient(paths[:, j], md)
        u_rate = rate - drilled
        rough = np.abs(gradient(u_rate, md) * 120.0)
        cols.extend([
            (f"phys_{arm}_rate", rate),
            (f"phys_{arm}_u_rate", u_rate),
            (f"phys_{arm}_u_rough", rough),
        ])
    disagreement = paths.std(axis=1)
    for window in WINDOWS:
        cols.extend([
            (f"win_disagree_mean{window}", rolling(disagreement, window)),
            (f"win_disagree_max{window}", rolling(disagreement, window, "max")),
            (f"win_whs_minus_full249_mean{window}", rolling(whs_median - paths[:, 0], window)),
            (f"win_whs_minus_full249_std{window}", rolling(whs_median - paths[:, 0], window, "std")),
        ])

    for j, arm in enumerate(ARM_NAMES):
        cols.extend(replay_features(
            arm,
            paths[:, j],
            last_tvt=last_tvt,
            md=md,
            z=z,
            gr=gr,
            tw_tvt=tw_tvt,
            tw_gr=tw_cal,
            cal_sigma=cal_sigma,
        ))

    # STRIDE component disagreement is label-free and available online.
    fold_weights = {
        0: (0.5378565924196297, 0.5044748926002661),
        1: (0.5624767547400648, 0.4967081153944394),
        2: (0.5110147314856408, 0.5301676017534556),
        3: (0.5249668329493450, 0.4858367830625348),
        4: (0.5465283767062038, 0.5153032820126162),
    }
    fold = int(FOLD_BY_WELL[well])
    wp, wu = fold_weights[fold]
    stride_physical = (stride_raw - wu * stride_u) / wp
    components = np.column_stack([stride_physical, stride_u, stride_raw, stride])
    cols.extend([
        ("stride_internal_physical_d", stride_physical),
        ("stride_internal_u_beam_d", stride_u),
        ("stride_internal_raw_d", stride_raw),
        ("stride_internal_projected_d", stride),
        ("stride_internal_raw_minus_projected", stride_raw - stride),
        ("stride_internal_physical_minus_u", stride_physical - stride_u),
        ("stride_internal_std", components.std(axis=1)),
        ("stride_internal_range", components.max(axis=1) - components.min(axis=1)),
    ])
    names = [name for name, _ in cols]
    matrix = np.column_stack([values for _, values in cols]).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise RuntimeError(f"{well}: non-finite sidecar")
    return start, end, matrix, names, {
        "well": well,
        "rows": end - start,
        "fold": fold,
        "known_rows": int(known.sum()),
        "cal_sigma": cal_sigma,
    }


def make_feature_sets(names: list[str]) -> dict[str, list[str]]:
    a1 = [name for name in names if name.startswith("path_")]
    a2 = a1 + [name for name in names if name.startswith(("cons_", "phys_", "win_"))]
    a3 = a2 + [name for name in names if name.startswith("replay_")]
    a4 = list(names)
    return {
        "A1_raw_paths": list(dict.fromkeys(a1)),
        "A2_consensus_physics": list(dict.fromkeys(a2)),
        "A3_candidate_replay": list(dict.fromkeys(a3)),
        "A4_all_confidence": list(dict.fromkeys(a4)),
    }


def make_attribution_feature_sets(names: list[str]) -> dict[str, list[str]]:
    def existing(selected: list[str]) -> list[str]:
        return [name for name in selected if name in names]

    whs_raw = existing(["path_warp_d", "path_hmm_d", "path_stride_d"])
    whs_structure = whs_raw + existing([
        "cons_whs_mean", "cons_whs_median", "cons_whs_std", "cons_whs_range",
        "cons_warp_minus_hmm", "cons_warp_minus_stride", "cons_hmm_minus_stride",
        "phys_warp_rate", "phys_warp_u_rate", "phys_warp_u_rough",
        "phys_hmm_rate", "phys_hmm_u_rate", "phys_hmm_u_rough",
        "phys_stride_rate", "phys_stride_u_rate", "phys_stride_u_rough",
    ])
    whs_replay = [
        name for name in names
        if name.startswith(("replay_warp_", "replay_hmm_", "replay_stride_"))
    ]
    whs_confidence = [
        name for name in names
        if name.startswith(("warp_sg_", "hmm_sg_", "stride_internal_"))
    ]
    return {
        "B0_self_full249_path": existing(["path_full249_d"]),
        "B1_whs_raw_only": list(dict.fromkeys(whs_raw)),
        "B2_whs_structure_only": list(dict.fromkeys(whs_structure)),
        "B3_whs_all_no_full249": list(dict.fromkeys(whs_structure + whs_replay + whs_confidence)),
    }


def build_sidecar(out: Path, threads: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "full249": np.load(FULL249, mmap_mode="r"),
        "warp": np.load(WARP, mmap_mode="r"),
        "hmm": np.load(HMM, mmap_mode="r"),
        "stride": np.load(STRIDE, mmap_mode="r"),
        "stride_raw": np.load(STRIDE_RAW, mmap_mode="r"),
        "stride_u": np.load(STRIDE_U, mmap_mode="r"),
    }
    wells = np.load(CANON_WELLS).astype(str)
    n_rows = len(wells)
    if any(value.shape != (n_rows,) for value in arrays.values()):
        raise RuntimeError("base-array shape gate failed")
    unique_wells, counts = np.unique(wells, return_counts=True)
    count_map = dict(zip(unique_wells.tolist(), counts.astype(int).tolist()))
    tasks = []
    cursor = 0
    for hpath in sorted(DATA.glob("*__horizontal_well.csv")):
        well = hpath.name.split("__")[0]
        count = count_map[well]
        if not np.all(wells[cursor:cursor + count] == well):
            raise RuntimeError(f"canonical order mismatch at {well}")
        tasks.append((
            hpath, cursor, cursor + count,
            arrays["full249"][cursor:cursor + count], arrays["warp"][cursor:cursor + count],
            arrays["hmm"][cursor:cursor + count], arrays["stride"][cursor:cursor + count],
            arrays["stride_raw"][cursor:cursor + count], arrays["stride_u"][cursor:cursor + count],
        ))
        cursor += count
    if cursor != n_rows:
        raise RuntimeError("sidecar row coverage mismatch")

    first = build_one(*tasks[0])
    names = first[3]
    dynamic_count = len(names)
    sg_columns = pd.read_parquet(WARP_SG).columns.tolist()
    all_names = names + [f"warp_sg_{c}" for c in sg_columns] + [f"hmm_sg_{c}" for c in sg_columns]
    side_path = out / "whs_sidecar.npy"
    side = np.lib.format.open_memmap(side_path, mode="w+", dtype=np.float32, shape=(n_rows, len(all_names)))
    side[first[0]:first[1], :dynamic_count] = first[2]
    audits = [first[4]]
    with ThreadPoolExecutor(max_workers=min(threads, len(tasks) - 1)) as executor:
        futures = [executor.submit(build_one, *task) for task in tasks[1:]]
        for done, future in enumerate(as_completed(futures), 2):
            start, end, matrix, got_names, audit = future.result()
            if got_names != names:
                raise RuntimeError("dynamic feature schema mismatch")
            side[start:end, :dynamic_count] = matrix
            audits.append(audit)
            if done % 50 == 0 or done == len(tasks):
                print(f"[build] replay {done}/{len(tasks)} wells", flush=True)
    del arrays
    gc.collect()
    warp_sg = pd.read_parquet(WARP_SG, columns=sg_columns).to_numpy(np.float32)
    hmm_sg = pd.read_parquet(HMM_SG, columns=sg_columns).to_numpy(np.float32)
    if warp_sg.shape[0] != n_rows or hmm_sg.shape[0] != n_rows:
        raise RuntimeError("SG sidecar shape mismatch")
    side[:, dynamic_count:dynamic_count + len(sg_columns)] = warp_sg
    side[:, dynamic_count + len(sg_columns):] = hmm_sg
    side.flush()
    if not np.isfinite(side).all():
        raise RuntimeError("sidecar finite gate failed")
    (out / "sidecar_features.json").write_text(json.dumps(all_names, indent=2) + "\n")
    sets = make_feature_sets(all_names)
    (out / "feature_sets.json").write_text(json.dumps(sets, indent=2) + "\n")
    pd.DataFrame(audits).sort_values("well").to_csv(out / "well_audit.csv", index=False)
    summary = {
        "protocol": "canonical geo5 aligned, private-safe label-free WARP/HMM/STRIDE evidence",
        "warning": "standard stacked-OOF screen; outer5 x inner4 base rebuild not done",
        "rows": n_rows,
        "wells": int(len(unique_wells)),
        "features": len(all_names),
        "feature_set_sizes": {key: len(value) for key, value in sets.items()},
        "fold_map": str(FOLD_MAP),
        "fold_sha256": sha256(FOLD_MAP),
        "sidecar": str(side_path),
        "sidecar_sha256": sha256(side_path),
        "inputs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in {
            "full249": FULL249, "warp": WARP, "hmm": HMM, "stride": STRIDE,
            "stride_raw": STRIDE_RAW, "stride_u": STRIDE_U, "warp_sg": WARP_SG, "hmm_sg": HMM_SG,
        }.items()},
        "pseudo_cutoff": "not included; requires separate historical-cutoff base inference",
    }
    (out / "BUILD_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


_XTR_BASE: np.ndarray | None = None
_XVA_BASE: np.ndarray | None = None
_XTR_SIDE: np.ndarray | None = None
_XVA_SIDE: np.ndarray | None = None
_YTR: np.ndarray | None = None
_YVA: np.ndarray | None = None
_BASE_NAMES: list[str] = []
_SIDE_NAMES: list[str] = []
_SETS: dict[str, list[str]] = {}
_OUT: Path | None = None
_THREADS = 32
_ROUNDS = 8000


def train_variant(variant: str) -> dict:
    assert all(value is not None for value in (_XTR_BASE, _XVA_BASE, _XTR_SIDE, _XVA_SIDE, _YTR, _YVA, _OUT))
    indices = [_SIDE_NAMES.index(name) for name in _SETS[variant]]
    xtr = np.concatenate([_XTR_BASE, _XTR_SIDE[:, indices]], axis=1)
    xva = np.concatenate([_XVA_BASE, _XVA_SIDE[:, indices]], axis=1)
    names = _BASE_NAMES + _SETS[variant]
    train_set = lgb.Dataset(xtr, label=_YTR, feature_name=names, free_raw_data=True)
    valid_set = lgb.Dataset(xva, label=_YVA, reference=train_set, feature_name=names, free_raw_data=True)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.02,
        "num_leaves": 127,
        "min_data_in_leaf": 80,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.6,
        "lambda_l1": 1.0,
        "lambda_l2": 10.0,
        "max_bin": 256,
        "seed": 43,
        "num_threads": _THREADS,
        "verbosity": -1,
        "force_col_wise": True,
    }
    t0 = time.time()
    model = lgb.train(
        params,
        train_set,
        num_boost_round=_ROUNDS,
        valid_sets=[valid_set],
        valid_names=["fold0"],
        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(200)],
    )
    pred = model.predict(xva, num_iteration=model.best_iteration).astype(np.float32)
    variant_dir = _OUT / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(variant_dir / "model_fold0.txt"), num_iteration=model.best_iteration)
    np.save(variant_dir / "pred_fold0.npy", pred)
    importance = pd.DataFrame({
        "feature": names,
        "gain": model.feature_importance(importance_type="gain"),
        "split": model.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    importance.to_csv(variant_dir / "importance.csv", index=False)
    return {
        "variant": variant,
        "features_total": len(names),
        "features_sidecar": len(indices),
        "best_iteration": int(model.best_iteration),
        "rmse": float(np.sqrt(np.mean((pred.astype(np.float64) - _YVA) ** 2))),
        "elapsed_s": float(time.time() - t0),
        "pred_path": str(variant_dir / "pred_fold0.npy"),
    }


def metrics(pred: np.ndarray, truth: np.ndarray, wells: np.ndarray) -> dict:
    err = pred.astype(np.float64) - truth.astype(np.float64)
    codes, _ = pd.factorize(wells, sort=False)
    count = np.bincount(codes).astype(np.float64)
    level = np.bincount(codes, weights=err) / count
    swing = err - level[codes]
    well_rmse = np.sqrt(np.bincount(codes, weights=err * err) / count)
    return {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "level": float(np.sqrt(np.mean(level[codes] ** 2))),
        "swing": float(np.sqrt(np.mean(swing * swing))),
        "mean_per_well_rmse": float(well_rmse.mean()),
    }


def train_all(
    out: Path,
    parallel: int,
    threads_per_model: int,
    rounds: int,
    *,
    sidecar_root: Path | None = None,
    profile: str = "primary",
) -> None:
    global _XTR_BASE, _XVA_BASE, _XTR_SIDE, _XVA_SIDE, _YTR, _YVA
    global _BASE_NAMES, _SIDE_NAMES, _SETS, _OUT, _THREADS, _ROUNDS
    _OUT, _THREADS, _ROUNDS = out, threads_per_model, rounds
    assets = sidecar_root or out
    _BASE_NAMES = json.loads((BASE_ROOT / "features.json").read_text())
    _SIDE_NAMES = json.loads((assets / "sidecar_features.json").read_text())
    if profile == "primary":
        _SETS = json.loads((assets / "feature_sets.json").read_text())
    elif profile == "attribution":
        _SETS = make_attribution_feature_sets(_SIDE_NAMES)
        (out / "feature_sets.json").write_text(json.dumps(_SETS, indent=2) + "\n")
    else:
        raise ValueError(f"unknown profile: {profile}")
    needed = list(dict.fromkeys(["id", "well", "target"] + _BASE_NAMES))
    print("[train] loading fold0 train/val base features", flush=True)
    train_df = pd.read_parquet(FOLD_DIR / "Xy_train.parquet", columns=needed)
    valid_df = pd.read_parquet(FOLD_DIR / "Xy_val.parquet", columns=needed)
    canonical = pd.read_parquet(CANON_FRAME, columns=["id"])
    lookup = pd.Series(np.arange(len(canonical), dtype=np.int64), index=canonical["id"].astype(str))
    train_pos = lookup.reindex(train_df["id"].astype(str)).to_numpy()
    valid_pos = lookup.reindex(valid_df["id"].astype(str)).to_numpy()
    if np.isnan(train_pos).any() or np.isnan(valid_pos).any():
        raise RuntimeError("ID alignment failed")
    train_pos, valid_pos = train_pos.astype(np.int64), valid_pos.astype(np.int64)
    side = np.load(assets / "whs_sidecar.npy", mmap_mode="r")
    _XTR_SIDE = np.asarray(side[train_pos], dtype=np.float32)
    _XVA_SIDE = np.asarray(side[valid_pos], dtype=np.float32)
    _XTR_BASE = train_df[_BASE_NAMES].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    _XVA_BASE = valid_df[_BASE_NAMES].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    _YTR = train_df["target"].to_numpy(np.float32)
    _YVA = valid_df["target"].to_numpy(np.float64)
    valid_wells = valid_df["well"].astype(str).to_numpy()
    del train_df, canonical, lookup, side
    gc.collect()

    base_all = np.load(FULL249, mmap_mode="r")
    gsn_all = np.load(GSN, mmap_mode="r")
    base = np.asarray(base_all[valid_pos], dtype=np.float64)
    gsn = np.asarray(gsn_all[valid_pos], dtype=np.float64)
    base_metrics = metrics(base, _YVA, valid_wells)
    expected = 8.981635258597567
    if abs(base_metrics["rmse"] - expected) > 1e-5:
        raise RuntimeError(f"fold0 baseline gate failed: {base_metrics['rmse']} != {expected}")
    wf, wg = 0.4823746207795315, 0.5176253792204685
    base_blend = wf * base + wg * gsn
    summary = {
        "protocol": f"fold0 only; standard stacked-OOF screen; canonical geo_kmeans fold0; profile={profile}",
        "warning": "not fully nested outer5 x inner4; do not promote from this screen alone",
        "private_safe_feature_semantics": True,
        "pseudo_cutoff": "not included",
        "fold0": {"train_rows": len(_YTR), "valid_rows": len(_YVA), "valid_wells": int(len(np.unique(valid_wells)))},
        "baseline_full249": base_metrics,
        "baseline_full249_gsn_fixed": metrics(base_blend, _YVA, valid_wells),
        "fixed_blend_weights": {"full249_or_augmented": wf, "gsn": wg},
        "variants": {},
    }
    ctx = get_context("fork")
    rows = []
    with ProcessPoolExecutor(max_workers=parallel, mp_context=ctx) as executor:
        futures = {executor.submit(train_variant, variant): variant for variant in _SETS}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            pred = np.load(row["pred_path"]).astype(np.float64)
            direct = metrics(pred, _YVA, valid_wells)
            blend = metrics(wf * pred + wg * gsn, _YVA, valid_wells)
            residual_corr_gsn = float(np.corrcoef(pred - _YVA, gsn - _YVA)[0, 1])
            row.update({
                "direct_metrics": direct,
                "fixed_gsn_blend_metrics": blend,
                "residual_corr_gsn": residual_corr_gsn,
                "delta_direct_vs_full249": direct["rmse"] - base_metrics["rmse"],
                "delta_blend_vs_full249_gsn": blend["rmse"] - summary["baseline_full249_gsn_fixed"]["rmse"],
            })
            summary["variants"][row["variant"]] = row
            print(
                f"[train] {row['variant']} direct={direct['rmse']:.6f} "
                f"blend_gsn={blend['rmse']:.6f} iter={row['best_iteration']} "
                f"elapsed={row['elapsed_s']:.0f}s",
                flush=True,
            )
            (out / "SUMMARY.partial.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(rows).sort_values("rmse").to_csv(out / "fold0_results.csv", index=False)

    # Diagnostic quintiles are defined only by baseline truth error.
    well_df = pd.DataFrame({"well": valid_wells, "e2": (base - _YVA) ** 2})
    well_rmse = np.sqrt(well_df.groupby("well", sort=False)["e2"].mean())
    rank = well_rmse.rank(method="first")
    bucket = pd.qcut(rank, 5, labels=False).astype(int) + 1
    bucket_map = bucket.to_dict()
    bucket_rows = []
    predictions = {"full249": base}
    predictions.update({variant: np.load(out / variant / "pred_fold0.npy") for variant in _SETS})
    for name, pred in predictions.items():
        err2 = (np.asarray(pred, dtype=np.float64) - _YVA) ** 2
        for q in range(1, 6):
            mask = np.array([bucket_map[w] == q for w in valid_wells])
            bucket_rows.append({"model": name, "bucket": q, "wells": int(sum(bucket == q)), "rmse": float(np.sqrt(err2[mask].mean()))})
    pd.DataFrame(bucket_rows).to_csv(out / "fold0_baseline_error_buckets.csv", index=False)
    summary["results_table"] = sorted(rows, key=lambda row: row["direct_metrics"]["rmse"])
    summary["artifacts"] = {
        "results_csv": str(out / "fold0_results.csv"),
        "bucket_csv": str(out / "fold0_baseline_error_buckets.csv"),
        "sidecar_sha256": sha256(assets / "whs_sidecar.npy"),
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--build-threads", type=int, default=128)
    parser.add_argument("--parallel-models", type=int, default=4)
    parser.add_argument("--threads-per-model", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=8000)
    parser.add_argument("--sidecar-root", type=Path, default=None)
    parser.add_argument("--profile", choices=("primary", "attribution"), default="primary")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if args.parallel_models * args.threads_per_model > 128:
        raise SystemExit("parallel_models * threads_per_model must be <= 128")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.skip_build:
        build_sidecar(args.output, args.build_threads)
    if not args.build_only:
        train_all(
            args.output,
            args.parallel_models,
            args.threads_per_model,
            args.rounds,
            sidecar_root=args.sidecar_root,
            profile=args.profile,
        )


if __name__ == "__main__":
    main()
