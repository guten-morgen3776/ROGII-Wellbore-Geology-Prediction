#!/usr/bin/env python3
"""Build per-outer 49-col A2 sidecars from nested (or mixed) path arrays, then train A2.

Path inputs per outer fold k (shape (5, N) arrays):
  full249_nested_by_outer[k]
  warp_nested_by_outer[k]   (or fallback global warp)
  hmm global
  stride_nested_by_outer[k] (or fallback global stride)

protocol: geo_kmeans_5fold + future_only + private_safe + nested_outer5_inner4_path_stack
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
BASE_FEATURE_ROOT = BASE_ROOT / "features"
CANON_FRAME = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
PATH_ROOT = OOF / "full249_whs_a2_nested_paths_geo5_20260724"
HMM = OOF / "OOF_exp265/hmm_d.npy"
FULL249_GLOBAL = OOF / "OOF_exp265/full249_d.npy"
WARP_GLOBAL = OOF / "OOF_exp265/warp_d.npy"
STRIDE_GLOBAL = OOF / "stride_nonpf_u_centered_repro_20260724/nonpf_physical_u_reproduction/oof_physical_u_projected.npy"
GSN = OOF / "OOF_exp265/gsn_d.npy"
TRUTH = ROOT / "experiments/repro_1086/truth.npy"
SIDE_TEMPLATE = OOF / "full249_whs_augmented_fold0_20260724"
DEFAULT_OUT = OOF / "full249_whs_a2_nested_geo5_20260724"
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


def a2_from_paths(f249, warp, hmm, stride, md, z) -> tuple[list[str], np.ndarray]:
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
        ("cons_sign_positive_count", (paths > 0).sum(axis=1).astype(np.float64)),
        ("cons_sign_agree", (np.abs(np.sign(paths).sum(axis=1)) == 4).astype(np.float64)),
    ]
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
    names = [n for n, _ in cols]
    mat = np.column_stack([v for _, v in cols]).astype(np.float32)
    return names, mat


def _sidecar_one_well(payload: dict) -> tuple[str, int, int, np.ndarray]:
    """Module-level worker for ProcessPool (must be picklable)."""
    wid = payload["wid"]
    s = int(payload["s"])
    e = int(payload["e"])
    hpath = payload["hpath"]
    a2_names = payload["a2_names"]
    f249 = payload["f249"]
    warp = payload["warp"]
    hmm = payload["hmm"]
    stride = payload["stride"]

    hw = pd.read_csv(hpath, usecols=["MD", "Z", "TVT_input"])
    tvt_input = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(np.float64)
    hidden = ~np.isfinite(tvt_input)
    if int(hidden.sum()) != e - s:
        raise RuntimeError(f"{wid}: hidden mismatch")
    md = finite_fill(pd.to_numeric(hw["MD"], errors="coerce").to_numpy(), 0.0)[hidden]
    z = finite_fill(pd.to_numeric(hw["Z"], errors="coerce").to_numpy(), 0.0)[hidden]
    blocks = []
    names_ref = None
    idx = None
    for outer in range(5):
        names, block = a2_from_paths(
            f249[outer], warp[outer], hmm, stride[outer], md, z
        )
        if names_ref is None:
            names_ref = names
            idx = [names.index(nm) for nm in a2_names]
        elif names != names_ref:
            raise RuntimeError(f"{wid}: A2 name drift")
        blocks.append(block[:, idx])
    stacked = np.stack(blocks, axis=0).astype(np.float32)
    if not np.isfinite(stacked).all():
        raise RuntimeError(f"{wid}: non-finite sidecar")
    return wid, s, e, stacked


def build_sidecars(path_root: Path, out: Path, n_jobs: int) -> list[str]:
    wells_arr = np.load(ROOT / "experiments/repro_1086/wells.npy").astype(str)
    f249 = np.load(path_root / "full249_nested_by_outer.npy")
    if (path_root / "warp_nested_by_outer.npy").exists():
        warp = np.load(path_root / "warp_nested_by_outer.npy")
        warp_mode = "nested_outer5_inner4_real_warp"
    else:
        g = np.load(WARP_GLOBAL).astype(np.float32)
        warp = np.stack([g] * 5, axis=0)
        warp_mode = "FALLBACK_stacked_global"
    if (path_root / "stride_nested_by_outer.npy").exists():
        stride = np.load(path_root / "stride_nested_by_outer.npy")
        stride_mode = json.loads((path_root / "SUMMARY_stride_nested.json").read_text()).get(
            "protocol", "nested_stride"
        )
    else:
        g = np.load(STRIDE_GLOBAL).astype(np.float32)
        stride = np.stack([g] * 5, axis=0)
        stride_mode = "FALLBACK_stacked_global"
    hmm = np.load(HMM).astype(np.float32)

    order = pd.Series(wells_arr)
    starts: dict[str, tuple[int, int]] = {}
    cursor = 0
    well_order: list[str] = []
    for w, g in order.groupby(order, sort=False):
        starts[str(w)] = (cursor, cursor + len(g))
        well_order.append(str(w))
        cursor += len(g)

    a2_names = json.loads((SIDE_TEMPLATE / "feature_sets.json").read_text())["A2_consensus_physics"]
    side_dir = out / "sidecars"
    side_dir.mkdir(parents=True, exist_ok=True)
    n = len(wells_arr)
    hpaths: dict[str, str] = {}
    for wid in well_order:
        direct = DATA / f"{wid}__horizontal_well.csv"
        if direct.exists():
            hpaths[wid] = str(direct)
            continue
        matches = sorted(DATA.glob(f"{wid}__*horizontal_well.csv"))
        if not matches:
            raise FileNotFoundError(f"missing horizontal csv for {wid} under {DATA}")
        hpaths[wid] = str(matches[0])
    print(f"[sidecar] resolved {len(hpaths)} horizontal csv paths", flush=True)

    payloads = []
    for wid in well_order:
        s, e = starts[wid]
        payloads.append(
            {
                "wid": wid,
                "s": s,
                "e": e,
                "hpath": hpaths[wid],
                "a2_names": a2_names,
                # Pass per-well slices to keep payloads smaller.
                "f249": f249[:, s:e],
                "warp": warp[:, s:e],
                "hmm": hmm[s:e],
                "stride": stride[:, s:e],
            }
        )

    print(f"[sidecar] wells={len(well_order)} workers={n_jobs}", flush=True)
    mats = [np.full((n, len(a2_names)), np.nan, np.float32) for _ in range(5)]
    ctx = get_context("fork")
    done = 0
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
        futs = [ex.submit(_sidecar_one_well, p) for p in payloads]
        for fut in as_completed(futs):
            wid, s, e, stacked = fut.result()
            for outer in range(5):
                mats[outer][s:e] = stacked[outer]
            done += 1
            if done % 50 == 0 or done == len(well_order):
                print(f"[sidecar] wells {done}/{len(well_order)}", flush=True)

    results = []
    for outer in range(5):
        if not np.isfinite(mats[outer]).all():
            raise RuntimeError(f"outer{outer}: NaNs after assemble")
        path = side_dir / f"a2_sidecar_outer{outer}.npy"
        np.save(path, mats[outer])
        results.append({"outer": outer, "path": str(path), "sha256": sha256(path)})
        print(f"[sidecar] wrote outer{outer}", flush=True)

    meta = {
        "a2_names": a2_names,
        "warp_mode": warp_mode,
        "stride_mode": stride_mode,
        "full249_mode": "nested_outer5_inner4",
        "hmm_mode": "fold_independent_reuse",
        "outers": results,
    }
    (out / "SIDECAR_META.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "a2_features.json").write_text(json.dumps(a2_names, indent=2) + "\n")
    return a2_names


def metrics(pred, truth, wells):
    error = pred.astype(np.float64) - truth.astype(np.float64)
    codes, _ = pd.factorize(wells, sort=False)
    counts = np.bincount(codes).astype(np.float64)
    level = np.bincount(codes, weights=error) / counts
    swing = error - level[codes]
    well_rmse = np.sqrt(np.bincount(codes, weights=error * error) / counts)
    return {
        "rmse": float(np.sqrt(np.mean(error * error))),
        "level": float(np.sqrt(np.mean(level[codes] ** 2))),
        "swing": float(np.sqrt(np.mean(swing * swing))),
        "mean_per_well_rmse": float(well_rmse.mean()),
    }


def train_fold(fold, out, base_names, a2_names, threads, rounds, early_stopping):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    fold_dir = BASE_FEATURE_ROOT / f"fold_{fold}"
    needed = list(dict.fromkeys(["id", "well", "target"] + base_names))
    train_df = pd.read_parquet(fold_dir / "Xy_train.parquet", columns=needed)
    valid_df = pd.read_parquet(fold_dir / "Xy_val.parquet", columns=needed)
    canonical_ids = pd.read_parquet(CANON_FRAME, columns=["id"])["id"].astype(str)
    canonical_index = pd.Index(canonical_ids)
    train_pos = canonical_index.get_indexer(train_df["id"].astype(str))
    valid_pos = canonical_index.get_indexer(valid_df["id"].astype(str))
    if (train_pos < 0).any() or (valid_pos < 0).any():
        raise RuntimeError(f"fold{fold}: id alignment failed")
    side = np.load(out / "sidecars" / f"a2_sidecar_outer{fold}.npy", mmap_mode="r")
    xtr_side = np.asarray(side[train_pos], dtype=np.float32)
    xva_side = np.asarray(side[valid_pos], dtype=np.float32)
    xtr = np.concatenate([
        train_df[base_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32),
        xtr_side,
    ], axis=1)
    xva = np.concatenate([
        valid_df[base_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32),
        xva_side,
    ], axis=1)
    ytr = train_df["target"].to_numpy(np.float32)
    yva = valid_df["target"].to_numpy(np.float32)
    feature_names = base_names + a2_names
    dtrain = lgb.Dataset(xtr, label=ytr, feature_name=feature_names, free_raw_data=True)
    dvalid = lgb.Dataset(xva, label=yva, reference=dtrain, feature_name=feature_names, free_raw_data=True)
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
        "seed": 43 + fold,
        "num_threads": threads,
        "verbosity": -1,
        "force_col_wise": True,
    }
    t0 = time.time()
    model = lgb.train(
        params, dtrain, num_boost_round=rounds,
        valid_sets=[dvalid], valid_names=[f"fold{fold}"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.log_evaluation(200)],
    )
    pred = model.predict(xva, num_iteration=model.best_iteration).astype(np.float32)
    fold_metrics = metrics(pred, yva, valid_df["well"].astype(str).to_numpy())
    models_dir = out / "models"
    folds_dir = out / "folds"
    models_dir.mkdir(parents=True, exist_ok=True)
    folds_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"model_fold{fold}.txt"
    model.save_model(str(model_path), num_iteration=model.best_iteration)
    shard = pd.DataFrame({
        "id": valid_df["id"].astype(str),
        "well": valid_df["well"].astype(str),
        "target": yva,
        "pred": pred,
        "fold": fold,
        "canonical_pos": valid_pos,
    })
    shard.to_parquet(folds_dir / f"oof_fold{fold}.parquet", index=False)
    result = {
        "fold": fold,
        "best_iteration": int(model.best_iteration),
        "elapsed_s": float(time.time() - t0),
        "metrics": fold_metrics,
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
    }
    (folds_dir / f"result_fold{fold}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"[train] fold{fold} rmse={fold_metrics['rmse']:.6f} iter={model.best_iteration}", flush=True)
    return result


def assemble(out, fold_results, base_names, a2_names):
    canonical = pd.read_parquet(CANON_FRAME, columns=["id", "well", "target", "fold"])
    n = len(canonical)
    pred = np.full(n, np.nan, np.float32)
    coverage = np.zeros(n, dtype=np.uint8)
    for fold in range(5):
        shard = pd.read_parquet(out / "folds" / f"oof_fold{fold}.parquet")
        pos = shard["canonical_pos"].to_numpy(np.int64)
        pred[pos] = shard["pred"].to_numpy(np.float32)
        coverage[pos] += 1
    if not np.all(coverage == 1) or not np.isfinite(pred).all():
        raise RuntimeError("OOF coverage failed")
    np.save(out / "oof.npy", pred)
    truth = np.load(TRUTH).astype(np.float64)
    wells = canonical["well"].astype(str).to_numpy()
    base = np.load(FULL249_GLOBAL).astype(np.float64)
    a2_metrics = metrics(pred, truth, wells)
    base_metrics = metrics(base, truth, wells)
    row_folds = canonical["fold"].to_numpy(np.int8)
    fold_rmse = {
        f"fold{f}": metrics(pred[row_folds == f], truth[row_folds == f], wells[row_folds == f])["rmse"]
        for f in range(5)
    }
    summary = {
        "protocol": (
            "geo_kmeans_5fold + future_only_unknown_segment + private_safe "
            "+ nested_outer5_inner4_path_stack"
        ),
        "features": {"base": len(base_names), "a2": len(a2_names), "total": len(base_names) + len(a2_names)},
        "baseline_full249": base_metrics,
        "a2_nested": a2_metrics,
        "delta_vs_full249": a2_metrics["rmse"] - base_metrics["rmse"],
        "delta_vs_stacked_a2": a2_metrics["rmse"] - 7.298638076039843,
        "fold_rmse": fold_rmse,
        "folds": sorted(fold_results, key=lambda r: r["fold"]),
        "sidecar_meta": json.loads((out / "SIDECAR_META.json").read_text()),
        "artifacts": {"oof": str(out / "oof.npy"), "oof_sha256": sha256(out / "oof.npy")},
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path-root", type=Path, default=PATH_ROOT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cmd", choices=("sidecar", "train", "all"), default="all")
    ap.add_argument("--parallel-folds", type=int, default=4)
    ap.add_argument("--threads-per-fold", type=int, default=32)
    ap.add_argument("--sidecar-jobs", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=8000)
    ap.add_argument("--early-stopping", type=int, default=200)
    args = ap.parse_args()
    if args.parallel_folds * args.threads_per_fold > 128:
        raise SystemExit("parallel-folds * threads-per-fold must be <= 128")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    base_names = json.loads((BASE_ROOT / "features.json").read_text())

    if args.cmd in ("sidecar", "all"):
        a2_names = build_sidecars(args.path_root, out, args.sidecar_jobs)
    else:
        a2_names = json.loads((out / "a2_features.json").read_text())

    if args.cmd in ("train", "all"):
        results = []
        ctx = get_context("fork")
        with ProcessPoolExecutor(max_workers=args.parallel_folds, mp_context=ctx) as ex:
            futs = {
                ex.submit(
                    train_fold, fold, out, base_names, a2_names,
                    args.threads_per_fold, args.rounds, args.early_stopping,
                ): fold
                for fold in range(5)
            }
            for fut in as_completed(futs):
                results.append(fut.result())
        summary = assemble(out, results, base_names, a2_names)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
