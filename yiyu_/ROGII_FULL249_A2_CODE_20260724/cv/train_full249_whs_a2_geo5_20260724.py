#!/usr/bin/env python3
"""Train the fold0-promoted full249 + WHS A2 configuration on all geo5 folds.

The A2 sidecar contains frozen OOF full249/WARP/HMM/STRIDE paths plus
consensus, physical-rate and multiscale disagreement features. This remains a
standard stacked-OOF experiment; it is not an outer5 x inner4 nested stack.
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
BASE_ROOT = OOF / "full249_geo5fold_current"
BASE_FEATURE_ROOT = BASE_ROOT / "features"
CANON_FRAME = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
FOLD_MAP = OOF / "geo_kmeans_5fold.csv"
SIDE_ROOT = OOF / "full249_whs_augmented_fold0_20260724"
SIDE_PATH = SIDE_ROOT / "whs_sidecar.npy"
SIDE_NAMES_PATH = SIDE_ROOT / "sidecar_features.json"
FEATURE_SETS_PATH = SIDE_ROOT / "feature_sets.json"
FULL249 = OOF / "OOF_exp265/full249_d.npy"
GSN = OOF / "OOF_exp265/gsn_d.npy"
TRUTH = ROOT / "experiments/repro_1086/truth.npy"
DEFAULT_OUT = OOF / "full249_whs_a2_geo5_20260724"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(pred: np.ndarray, truth: np.ndarray, wells: np.ndarray) -> dict:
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


def train_fold(
    fold: int,
    out: Path,
    base_names: list[str],
    side_names: list[str],
    a2_names: list[str],
    threads: int,
    rounds: int,
    early_stopping: int,
) -> dict:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    fold_dir = BASE_FEATURE_ROOT / f"fold_{fold}"
    needed = list(dict.fromkeys(["id", "well", "target"] + base_names))
    print(f"[fold{fold}] loading train/val", flush=True)
    train_df = pd.read_parquet(fold_dir / "Xy_train.parquet", columns=needed)
    valid_df = pd.read_parquet(fold_dir / "Xy_val.parquet", columns=needed)

    canonical_ids = pd.read_parquet(CANON_FRAME, columns=["id"])["id"].astype(str)
    canonical_index = pd.Index(canonical_ids)
    train_pos = canonical_index.get_indexer(train_df["id"].astype(str))
    valid_pos = canonical_index.get_indexer(valid_df["id"].astype(str))
    if (train_pos < 0).any() or (valid_pos < 0).any():
        raise RuntimeError(f"fold{fold}: canonical ID alignment failed")
    side_indices = [side_names.index(name) for name in a2_names]
    side = np.load(SIDE_PATH, mmap_mode="r")
    xtr_side = np.asarray(side[np.ix_(train_pos, side_indices)], dtype=np.float32)
    xva_side = np.asarray(side[np.ix_(valid_pos, side_indices)], dtype=np.float32)
    del side, canonical_ids, canonical_index, train_pos
    gc.collect()

    xtr_base = train_df[base_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    xva_base = valid_df[base_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    xtr = np.concatenate([xtr_base, xtr_side], axis=1)
    xva = np.concatenate([xva_base, xva_side], axis=1)
    del xtr_base, xva_base, xtr_side, xva_side
    gc.collect()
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
        params,
        dtrain,
        num_boost_round=rounds,
        valid_sets=[dvalid],
        valid_names=[f"fold{fold}"],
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
    np.save(folds_dir / f"oof_fold{fold}.npy", pred)
    importance = pd.DataFrame({
        "feature": feature_names,
        "gain": model.feature_importance(importance_type="gain"),
        "split": model.feature_importance(importance_type="split"),
        "fold": fold,
    }).sort_values("gain", ascending=False)
    importance.to_csv(folds_dir / f"importance_fold{fold}.csv", index=False)
    result = {
        "fold": fold,
        "train_rows": int(len(train_df)),
        "valid_rows": int(len(valid_df)),
        "train_wells": int(train_df["well"].nunique()),
        "valid_wells": int(valid_df["well"].nunique()),
        "best_iteration": int(model.best_iteration),
        "elapsed_s": float(time.time() - t0),
        "metrics": fold_metrics,
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
    }
    (folds_dir / f"result_fold{fold}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"[fold{fold}] done rmse={fold_metrics['rmse']:.6f} "
        f"iter={model.best_iteration} elapsed={result['elapsed_s']:.0f}s",
        flush=True,
    )
    return result


def assemble(out: Path, fold_results: list[dict], base_names: list[str], a2_names: list[str]) -> dict:
    canonical = pd.read_parquet(CANON_FRAME, columns=["id", "well", "target", "fold"])
    n_rows = len(canonical)
    pred = np.full(n_rows, np.nan, dtype=np.float32)
    coverage = np.zeros(n_rows, dtype=np.uint8)
    for fold in range(5):
        shard = pd.read_parquet(out / "folds" / f"oof_fold{fold}.parquet")
        pos = shard["canonical_pos"].to_numpy(np.int64)
        if not np.array_equal(canonical.iloc[pos]["id"].astype(str).to_numpy(), shard["id"].astype(str).to_numpy()):
            raise RuntimeError(f"fold{fold}: final ID gate failed")
        if not np.all(canonical.iloc[pos]["fold"].to_numpy(np.int8) == fold):
            raise RuntimeError(f"fold{fold}: final fold gate failed")
        pred[pos] = shard["pred"].to_numpy(np.float32)
        coverage[pos] += 1
    if not np.all(coverage == 1) or not np.isfinite(pred).all():
        raise RuntimeError("OOF coverage/finite gate failed")
    np.save(out / "oof.npy", pred)

    frame_truth = canonical["target"].to_numpy(np.float64)
    truth = np.load(TRUTH).astype(np.float64)
    if truth.shape != frame_truth.shape or float(np.max(np.abs(truth - frame_truth))) > 1e-3:
        raise RuntimeError("canonical truth alignment gate failed")
    wells = canonical["well"].astype(str).to_numpy()
    base = np.load(FULL249).astype(np.float64)
    gsn = np.load(GSN).astype(np.float64)
    if base.shape != pred.shape or gsn.shape != pred.shape:
        raise RuntimeError("evaluation input shape gate failed")
    wf, wg = 0.4823746207795315, 0.5176253792204685
    baseline_metrics = metrics(base, truth, wells)
    a2_metrics = metrics(pred, truth, wells)
    row_folds = canonical["fold"].to_numpy(np.int8)
    for result in fold_results:
        mask = row_folds == int(result["fold"])
        result["metrics"] = metrics(pred[mask], truth[mask], wells[mask])
    baseline_blend = wf * base + wg * gsn
    a2_blend = wf * pred + wg * gsn

    # Baseline-error quintiles are diagnostic only.
    per_well_base = pd.DataFrame({"well": wells, "e2": (base - truth) ** 2}).groupby("well", sort=False)["e2"].mean()
    rank = np.sqrt(per_well_base).rank(method="first")
    bucket = pd.qcut(rank, 5, labels=False).astype(int) + 1
    bucket_map = bucket.to_dict()
    bucket_rows = []
    for name, values in {
        "full249": base,
        "a2": pred,
        "full249_gsn_fixed": baseline_blend,
        "a2_gsn_fixed": a2_blend,
    }.items():
        err2 = (values - truth) ** 2
        for q in range(1, 6):
            mask = np.fromiter((bucket_map[w] == q for w in wells), dtype=bool, count=len(wells))
            bucket_rows.append({
                "model": name,
                "bucket": q,
                "wells": int((bucket == q).sum()),
                "rows": int(mask.sum()),
                "rmse": float(np.sqrt(err2[mask].mean())),
            })
    pd.DataFrame(bucket_rows).to_csv(out / "baseline_error_buckets.csv", index=False)

    per_well = pd.DataFrame({
        "well": wells,
        "base_e2": (base - truth) ** 2,
        "a2_e2": (pred - truth) ** 2,
        "base_blend_e2": (baseline_blend - truth) ** 2,
        "a2_blend_e2": (a2_blend - truth) ** 2,
    }).groupby("well", sort=False).mean().reset_index()
    for column in ("base_e2", "a2_e2", "base_blend_e2", "a2_blend_e2"):
        per_well[column.replace("_e2", "_rmse")] = np.sqrt(per_well[column])
    per_well["a2_delta"] = per_well["a2_rmse"] - per_well["base_rmse"]
    per_well["a2_blend_delta"] = per_well["a2_blend_rmse"] - per_well["base_blend_rmse"]
    per_well.to_csv(out / "per_well.csv", index=False)

    all_importance = pd.concat(
        [pd.read_csv(out / "folds" / f"importance_fold{fold}.csv") for fold in range(5)],
        ignore_index=True,
    )
    importance_summary = all_importance.groupby("feature", as_index=False).agg(
        mean_gain=("gain", "mean"),
        total_gain=("gain", "sum"),
        mean_split=("split", "mean"),
    ).sort_values("mean_gain", ascending=False)
    importance_summary.to_csv(out / "importance_mean.csv", index=False)

    summary = {
        "protocol": "canonical geo_kmeans_5fold; full249 fold-honest features + A2 standard stacked OOF sidecar",
        "warning": "not fully nested outer5 x inner4; do not treat as end-to-end honest promotion CV",
        "private_safe_feature_semantics": True,
        "rows": n_rows,
        "wells": int(len(np.unique(wells))),
        "features": {"base": len(base_names), "a2": len(a2_names), "total": len(base_names) + len(a2_names)},
        "fold_map": str(FOLD_MAP),
        "fold_sha256": sha256(FOLD_MAP),
        "folds": sorted(fold_results, key=lambda row: row["fold"]),
        "baseline_full249": baseline_metrics,
        "a2": a2_metrics,
        "delta_a2_vs_full249": a2_metrics["rmse"] - baseline_metrics["rmse"],
        "baseline_full249_gsn_fixed": metrics(baseline_blend, truth, wells),
        "a2_gsn_fixed": metrics(a2_blend, truth, wells),
        "delta_a2_gsn_vs_baseline_blend": metrics(a2_blend, truth, wells)["rmse"] - metrics(baseline_blend, truth, wells)["rmse"],
        "fixed_blend_weights": {"full249_or_a2": wf, "gsn": wg},
        "residual_corr_gsn": float(np.corrcoef(pred.astype(np.float64) - truth, gsn - truth)[0, 1]),
        "well_improvement": {
            "a2_improved_wells": int((per_well["a2_delta"] < 0).sum()),
            "a2_improve_fraction": float((per_well["a2_delta"] < 0).mean()),
            "a2_mean_well_delta": float(per_well["a2_delta"].mean()),
            "a2_blend_improved_wells": int((per_well["a2_blend_delta"] < 0).sum()),
            "a2_blend_improve_fraction": float((per_well["a2_blend_delta"] < 0).mean()),
            "a2_blend_mean_well_delta": float(per_well["a2_blend_delta"].mean()),
        },
        "artifacts": {
            "oof": str(out / "oof.npy"),
            "oof_sha256": sha256(out / "oof.npy"),
            "sidecar": str(SIDE_PATH),
            "sidecar_sha256": sha256(SIDE_PATH),
            "models": str(out / "models"),
            "truth": str(TRUTH),
            "truth_sha256": sha256(TRUTH),
        },
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--parallel-folds", type=int, default=4)
    parser.add_argument("--threads-per-fold", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=8000)
    parser.add_argument("--early-stopping", type=int, default=200)
    args = parser.parse_args()
    if args.parallel_folds * args.threads_per_fold > 128:
        raise SystemExit("parallel-folds * threads-per-fold must be <= 128")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    base_names = json.loads((BASE_ROOT / "features.json").read_text())
    side_names = json.loads(SIDE_NAMES_PATH.read_text())
    feature_sets = json.loads(FEATURE_SETS_PATH.read_text())
    a2_names = feature_sets["A2_consensus_physics"]
    if len(base_names) != 249 or len(a2_names) != 49 or len(set(base_names + a2_names)) != 298:
        raise RuntimeError("feature schema gate failed")
    (out / "base_features.json").write_text(json.dumps(base_names, indent=2) + "\n")
    (out / "a2_features.json").write_text(json.dumps(a2_names, indent=2) + "\n")
    (out / "features.json").write_text(json.dumps(base_names + a2_names, indent=2) + "\n")
    protocol = {
        "protocol": "canonical geo_kmeans_5fold + fold-honest full249 features + A2 standard stacked OOF sidecar",
        "warning": "not outer5 x inner4 nested",
        "fold_map": str(FOLD_MAP),
        "fold_sha256": sha256(FOLD_MAP),
        "sidecar": str(SIDE_PATH),
        "sidecar_sha256": sha256(SIDE_PATH),
        "parallel_folds": args.parallel_folds,
        "threads_per_fold": args.threads_per_fold,
        "total_thread_cap": args.parallel_folds * args.threads_per_fold,
    }
    (out / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2) + "\n")

    results = []
    ctx = get_context("fork")
    with ProcessPoolExecutor(max_workers=args.parallel_folds, mp_context=ctx) as executor:
        futures = {
            executor.submit(
                train_fold,
                fold,
                out,
                base_names,
                side_names,
                a2_names,
                args.threads_per_fold,
                args.rounds,
                args.early_stopping,
            ): fold
            for fold in range(5)
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            (out / "SUMMARY.partial.json").write_text(json.dumps({"folds": sorted(results, key=lambda row: row["fold"])}, indent=2) + "\n")
    summary = assemble(out, results, base_names, a2_names)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
