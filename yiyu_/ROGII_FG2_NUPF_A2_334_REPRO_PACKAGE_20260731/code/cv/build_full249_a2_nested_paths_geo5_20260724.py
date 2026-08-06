#!/usr/bin/env python3
"""Build outer5×inner4 nested full249 path drifts for A2 sidecar.

For each outer fold k:
  - Val wells (fold==k): keep the existing outer OOF path (model trained on T_k).
  - Train wells (fold==j≠k): predict with a LightGBM head trained on folds \\ {k,j}
    using the outer-k fold-honest feature frame (practical imputer approx).

HMM is fold-independent and is not rebuilt here.
protocol: geo_kmeans_5fold + future_only_unknown_segment + private_safe
          + nested_outer5_inner4_path_stack (full249; feature_imputer=outer_train_approx)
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
BASE = OOF / "full249_geo5fold_current"
FOLD_MAP = OOF / "geo_kmeans_5fold.csv"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
GLOBAL_F249 = OOF / "OOF_exp265/full249_d.npy"
DEFAULT_OUT = OOF / "full249_whs_a2_nested_paths_geo5_20260724"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _train_one(task: dict) -> dict:
    outer = int(task["outer"])
    inner = int(task["inner"])
    threads = int(task["threads"])
    rounds = int(task["rounds"])
    early = int(task["early_stopping"])
    out_dir = Path(task["out_dir"])
    feat_names = task["feat_names"]

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    fold_dir = BASE / "features" / f"fold_{outer}"
    needed = ["id", "well", "target"] + feat_names
    train_df = pd.read_parquet(fold_dir / "Xy_train.parquet", columns=needed)
    # Attach geo fold labels for wells in T_outer.
    fm = pd.read_csv(FOLD_MAP).set_index("well_id")["fold"].astype(int)
    well_fold = train_df["well"].astype(str).map(fm).to_numpy(np.int8)
    if np.any(well_fold == outer):
        raise RuntimeError(f"outer{outer}: train frame contains held-fold wells")
    if not np.all(np.isin(well_fold, [f for f in range(5) if f != outer])):
        raise RuntimeError(f"outer{outer}: unexpected fold labels in train frame")

    tr_mask = well_fold != inner
    va_mask = well_fold == inner
    if not tr_mask.any() or not va_mask.any():
        raise RuntimeError(f"outer{outer} inner{inner}: empty split")

    xtr = train_df.loc[tr_mask, feat_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    ytr = train_df.loc[tr_mask, "target"].to_numpy(np.float32)
    xva = train_df.loc[va_mask, feat_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    yva = train_df.loc[va_mask, "target"].to_numpy(np.float32)
    ids = train_df.loc[va_mask, "id"].astype(str).to_numpy()

    dtrain = lgb.Dataset(xtr, label=ytr, feature_name=feat_names, free_raw_data=True)
    dvalid = lgb.Dataset(xva, label=yva, reference=dtrain, feature_name=feat_names, free_raw_data=True)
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
        "seed": 43 + 10 * outer + inner,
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
        valid_names=[f"o{outer}_i{inner}"],
        callbacks=[lgb.early_stopping(early, verbose=False), lgb.log_evaluation(0)],
    )
    pred = model.predict(xva, num_iteration=model.best_iteration).astype(np.float32)
    rmse = float(np.sqrt(np.mean((pred - yva) ** 2)))
    shard = out_dir / "full249" / f"outer{outer}_inner{inner}.npz"
    shard.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(shard, id=ids, pred=pred, truth=yva, outer=outer, inner=inner)
    model_path = out_dir / "full249_models" / f"outer{outer}_inner{inner}.txt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path), num_iteration=model.best_iteration)
    return {
        "outer": outer,
        "inner": inner,
        "rows": int(len(pred)),
        "best_iteration": int(model.best_iteration),
        "rmse": rmse,
        "elapsed_s": float(time.time() - t0),
        "shard": str(shard),
        "model": str(model_path),
    }


def assemble(out_dir: Path, feat_names: list[str], job_results: list[dict]) -> dict:
    canon = pd.read_parquet(CANON, columns=["id", "well", "fold"])
    n = len(canon)
    global_path = np.load(GLOBAL_F249).astype(np.float64)
    if global_path.shape != (n,):
        raise RuntimeError("global full249 path length mismatch")
    fm = canon["fold"].to_numpy(np.int8)
    id_to_pos = {i: p for p, i in enumerate(canon["id"].astype(str).to_numpy())}

    nested = np.full((5, n), np.nan, np.float64)
    for outer in range(5):
        # Val rows: existing outer OOF.
        nested[outer, fm == outer] = global_path[fm == outer]
        for inner in range(5):
            if inner == outer:
                continue
            shard = np.load(
                out_dir / "full249" / f"outer{outer}_inner{inner}.npz",
                allow_pickle=True,
            )
            ids = shard["id"].astype(str)
            pred = shard["pred"].astype(np.float64)
            pos = np.array([id_to_pos[i] for i in ids], dtype=np.int64)
            if not np.all(fm[pos] == inner):
                raise RuntimeError(f"outer{outer} inner{inner}: fold gate failed")
            nested[outer, pos] = pred
        if not np.isfinite(nested[outer]).all():
            missing = int(np.isnan(nested[outer]).sum())
            raise RuntimeError(f"outer{outer}: {missing} NaNs after assemble")

    np.save(out_dir / "full249_nested_by_outer.npy", nested.astype(np.float32))
    # Convenience: for each row, the path that its own outer fold would use when
    # that fold is the A2 training fold is row's geo-fold's nested vector — not
    # needed for training (train uses per-outer arrays). Save global outer OOF copy too.
    np.save(out_dir / "full249_global_oof.npy", global_path.astype(np.float32))

    report = {
        "protocol": (
            "geo_kmeans_5fold + future_only_unknown_segment + private_safe "
            "+ nested_outer5_inner4_full249_path"
        ),
        "feature_imputer": "outer_train_approx",
        "note": (
            "Inner heads train on outer-k fold-honest Xy_train rows with well fold != inner; "
            "imputers are those of outer train T_k (not rebuilt for each double-held trio)."
        ),
        "fold_map": str(FOLD_MAP),
        "fold_sha256": sha256(FOLD_MAP),
        "n_rows": n,
        "n_features": len(feat_names),
        "jobs": sorted(job_results, key=lambda r: (r["outer"], r["inner"])),
        "artifacts": {
            "full249_nested_by_outer": str(out_dir / "full249_nested_by_outer.npy"),
            "sha256": sha256(out_dir / "full249_nested_by_outer.npy"),
        },
    }
    (out_dir / "SUMMARY_full249_nested.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8, help="parallel double-held jobs")
    ap.add_argument("--threads-per-job", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--early-stopping", type=int, default=100)
    ap.add_argument("--outer", type=int, default=-1, help="optional single outer fold")
    args = ap.parse_args()
    if args.workers * args.threads_per_job > 128:
        raise SystemExit("workers * threads-per-job must be <= 128")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    feat_names = json.loads((BASE / "features.json").read_text())
    if len(feat_names) != 249:
        raise RuntimeError("expected 249 base features")

    outers = range(5) if args.outer < 0 else [args.outer]
    tasks = []
    for outer in outers:
        for inner in range(5):
            if inner == outer:
                continue
            tasks.append(
                {
                    "outer": outer,
                    "inner": inner,
                    "threads": args.threads_per_job,
                    "rounds": args.rounds,
                    "early_stopping": args.early_stopping,
                    "out_dir": str(out),
                    "feat_names": feat_names,
                }
            )

    print(f"[nested-full249] jobs={len(tasks)} workers={args.workers} threads/job={args.threads_per_job}", flush=True)
    t0 = time.time()
    results = []
    ctx = get_context("fork")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_train_one, task): task for task in tasks}
        for fut in as_completed(futs):
            task = futs[fut]
            res = fut.result()
            results.append(res)
            print(
                f"[nested-full249] outer{res['outer']} inner{res['inner']} "
                f"rmse={res['rmse']:.4f} iter={res['best_iteration']} "
                f"rows={res['rows']} {res['elapsed_s']:.0f}s",
                flush=True,
            )
            (out / "SUMMARY_full249_nested.partial.json").write_text(
                json.dumps({"jobs": sorted(results, key=lambda r: (r["outer"], r["inner"]))}, indent=2) + "\n"
            )
    if args.outer < 0:
        report = assemble(out, feat_names, results)
    else:
        report = {"jobs": results, "partial_outer": args.outer}
        (out / f"SUMMARY_full249_nested_outer{args.outer}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[nested-full249] done in {time.time()-t0:.1f}s", flush=True)
    print(json.dumps(report if args.outer < 0 else {"n_jobs": len(results)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
