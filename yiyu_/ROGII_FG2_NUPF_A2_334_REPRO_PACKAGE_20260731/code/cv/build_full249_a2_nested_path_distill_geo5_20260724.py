#!/usr/bin/env python3
"""Nested LGB distillation of a stacked path (default: WARP) for A2.

For each outer k / inner j, train LightGBM on outer-k fold-honest features to
predict the stacked path target on folds\\{k,j}, then predict fold j.
Val rows (fold==k) keep the stacked path (already outer-OOF).

This yields a nested-safe path feature that targets the WARP (or other) arm.
It is not a retrain of the WARP neural net; PROTOCOL records distill_of_stacked.
"""
from __future__ import annotations

import argparse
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
    target = np.load(task["target_path"], mmap_mode="r")
    feat_names = task["feat_names"]
    out_dir = Path(task["out_dir"])
    tag = task["tag"]

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    fold_dir = BASE / "features" / f"fold_{outer}"
    train_df = pd.read_parquet(fold_dir / "Xy_train.parquet", columns=["id", "well"] + feat_names)
    fm = pd.read_csv(FOLD_MAP).set_index("well_id")["fold"].astype(int)
    well_fold = train_df["well"].astype(str).map(fm).to_numpy(np.int8)
    canon_ids = pd.read_parquet(CANON, columns=["id"])["id"].astype(str)
    pos = pd.Index(canon_ids).get_indexer(train_df["id"].astype(str))
    if (pos < 0).any():
        raise RuntimeError("id alignment failed")
    y_all = np.asarray(target[pos], dtype=np.float32)

    tr = well_fold != inner
    va = well_fold == inner
    xtr = train_df.loc[tr, feat_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    xva = train_df.loc[va, feat_names].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    ytr, yva = y_all[tr], y_all[va]
    ids = train_df.loc[va, "id"].astype(str).to_numpy()

    dtrain = lgb.Dataset(xtr, label=ytr, feature_name=feat_names, free_raw_data=True)
    dvalid = lgb.Dataset(xva, label=yva, reference=dtrain, feature_name=feat_names, free_raw_data=True)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "seed": 7 + 10 * outer + inner,
        "num_threads": threads,
        "verbosity": -1,
        "force_col_wise": True,
    }
    t0 = time.time()
    model = lgb.train(
        params, dtrain, num_boost_round=task["rounds"],
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(task["early_stopping"], verbose=False), lgb.log_evaluation(0)],
    )
    pred = model.predict(xva, num_iteration=model.best_iteration).astype(np.float32)
    shard = out_dir / tag / f"outer{outer}_inner{inner}.npz"
    shard.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(shard, id=ids, pred=pred, truth=yva)
    return {
        "outer": outer, "inner": inner,
        "rmse": float(np.sqrt(np.mean((pred - yva) ** 2))),
        "best_iteration": int(model.best_iteration),
        "elapsed_s": float(time.time() - t0),
        "rows": int(len(pred)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--target", type=Path, default=OOF / "OOF_exp265/warp_d.npy")
    ap.add_argument("--tag", type=str, default="warp")
    ap.add_argument("--out-name", type=str, default="warp_nested_by_outer.npy")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads-per-job", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--early-stopping", type=int, default=80)
    args = ap.parse_args()
    if args.workers * args.threads_per_job > 128:
        raise SystemExit("workers * threads-per-job must be <= 128")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    feat_names = json.loads((BASE / "features.json").read_text())
    target = np.load(args.target).astype(np.float64)
    canon = pd.read_parquet(CANON, columns=["id", "fold"])
    n = len(canon)
    if target.shape != (n,):
        raise RuntimeError("target length mismatch")
    fm = canon["fold"].to_numpy(np.int8)
    id_to_pos = {i: p for p, i in enumerate(canon["id"].astype(str))}

    tasks = []
    for outer in range(5):
        for inner in range(5):
            if inner == outer:
                continue
            tasks.append({
                "outer": outer, "inner": inner,
                "threads": args.threads_per_job,
                "rounds": args.rounds,
                "early_stopping": args.early_stopping,
                "out_dir": str(out),
                "feat_names": feat_names,
                "target_path": str(args.target),
                "tag": args.tag,
            })
    print(f"[distill-{args.tag}] jobs={len(tasks)}", flush=True)
    results = []
    ctx = get_context("fork")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_train_one, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"[distill-{args.tag}] o{r['outer']} i{r['inner']} rmse={r['rmse']:.4f} iter={r['best_iteration']} {r['elapsed_s']:.0f}s", flush=True)

    nested = np.full((5, n), np.nan, np.float64)
    for outer in range(5):
        nested[outer, fm == outer] = target[fm == outer]
        for inner in range(5):
            if inner == outer:
                continue
            shard = np.load(
                out / args.tag / f"outer{outer}_inner{inner}.npz",
                allow_pickle=True,
            )
            pos = np.array([id_to_pos[i] for i in shard["id"].astype(str)], dtype=np.int64)
            nested[outer, pos] = shard["pred"].astype(np.float64)
        if not np.isfinite(nested[outer]).all():
            raise RuntimeError(f"NaNs outer{outer}")
    out_path = out / args.out_name
    np.save(out_path, nested.astype(np.float32))
    report = {
        "protocol": f"nested_outer5_inner4_{args.tag}_lgb_distill_of_stacked_target",
        "target": str(args.target),
        "target_sha256": sha256(args.target),
        "artifact": str(out_path),
        "sha256": sha256(out_path),
        "jobs": sorted(results, key=lambda r: (r["outer"], r["inner"])),
    }
    (out / f"SUMMARY_{args.tag}_distill_nested.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"artifact": report["artifact"], "sha256": report["sha256"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
