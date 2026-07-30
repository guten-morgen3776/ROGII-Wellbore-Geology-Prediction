#!/usr/bin/env python3
"""Build strict fold-out and outer5xinner4 M2 path sidecars.

For outer k, validation rows exclude fold k. Training rows in inner fold j
exclude the union of folds k and j. The teammate implementation's global ANCC
fallback is also refit from the retained samples for every exclusion group.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
sys.path.insert(0, str(OOF / "rogii_m2_arm"))
import m2_arm  # noqa: E402

DATA = ROOT / "datasets/rogii-wellbore-geology-prediction"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
CANONICAL = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
DEFAULT_OUT = OOF / "cv62_m2_bc_ablation_geo5_20260729/m2_nested"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_global_theta(sp: np.ndarray) -> float:
    x = np.column_stack([
        np.ones(len(sp)), sp[:, 0] - sp[:, 0].mean(), sp[:, 1] - sp[:, 1].mean()
    ])
    coef = np.linalg.lstsq(x, sp[:, 2], rcond=None)[0]
    return float(np.arctan2(coef[2], coef[1]))


def _run_task(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    kind = task["kind"]
    folds_by_well = task["folds_by_well"]
    if kind == "foldout":
        group_map = folds_by_well
        label = "foldout"
    else:
        a, b = task["pair"]
        group_map = {
            well: (min(a, b) if fold in (a, b) else 10 + fold)
            for well, fold in folds_by_well.items()
        }
        label = f"pair_{a}_{b}"

    original_theta_loc = m2_arm.theta_loc
    cache: dict[bytes, float] = {}

    def strict_theta_loc(sp, _global, keep, mid):
        key = np.packbits(keep).tobytes()
        if key not in cache:
            cache[key] = _strict_global_theta(sp[keep])
        return original_theta_loc(sp, cache[key], keep, mid)

    m2_arm.theta_loc = strict_theta_loc
    started = time.time()
    fitted = m2_arm.fit(
        DATA, models=("M2",), exclude="fold", foldmap=group_map, verbose=False
    )
    output = m2_arm.oof(fitted, "M2")
    pred = output["drift"].astype(np.float32)
    out_path = Path(task["out"]) / f"{label}.npy"
    np.save(out_path, pred)
    return {
        "kind": kind,
        "pair": task.get("pair"),
        "path": str(out_path),
        "sha256": sha256(out_path),
        "rows": int(len(pred)),
        "elapsed_s": time.time() - started,
        "fallback_groups": len(cache),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)

    fmap_df = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    folds_by_well = dict(zip(fmap_df.well_id.astype(str), fmap_df.fold.astype(int)))
    canonical = pd.read_parquet(CANONICAL, columns=["well", "target", "fold"])
    folds = canonical.fold.to_numpy(np.int8)
    truth = canonical.target.to_numpy(np.float64)

    tasks = [{"kind": "foldout", "folds_by_well": folds_by_well, "out": str(args.out)}]
    for a in range(5):
        for b in range(a + 1, 5):
            tasks.append({
                "kind": "pair", "pair": (a, b), "folds_by_well": folds_by_well,
                "out": str(args.out),
            })

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_task, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f"[done] {row}", flush=True)

    foldout = np.load(args.out / "foldout.npy", mmap_mode="r")
    nested = np.full((5, len(canonical)), np.nan, dtype=np.float32)
    for outer in range(5):
        nested[outer, folds == outer] = foldout[folds == outer]
        for inner in range(5):
            if inner == outer:
                continue
            a, b = sorted((outer, inner))
            pair = np.load(args.out / f"pair_{a}_{b}.npy", mmap_mode="r")
            nested[outer, folds == inner] = pair[folds == inner]
    if not np.isfinite(nested).all():
        raise RuntimeError("nested M2 contains non-finite values")
    np.save(args.out / "m2_nested_by_outer.npy", nested)

    fold_metrics = [
        float(np.sqrt(np.mean((foldout[folds == k] - truth[folds == k]) ** 2)))
        for k in range(5)
    ]
    summary = {
        "experiment": "strict M2 foldout and outer5xinner4 sidecar",
        "protocol": (
            "validation excludes outer fold; training inner-j rows exclude outer+inner; "
            "global ANCC fallback refit after each exclusion"
        ),
        "fold_map": str(FOLD_CSV),
        "fold_sha256": sha256(FOLD_CSV),
        "rows": len(canonical),
        "foldout_cv": float(np.sqrt(np.mean((foldout - truth) ** 2))),
        "foldout_folds": fold_metrics,
        "nested_shape": list(nested.shape),
        "nested_path": str(args.out / "m2_nested_by_outer.npy"),
        "nested_sha256": sha256(args.out / "m2_nested_by_outer.npy"),
        "jobs": sorted(results, key=lambda x: (x["kind"], x.get("pair") or (-1, -1))),
        "private_safe": True,
        "target_oof": True,
    }
    (args.out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
