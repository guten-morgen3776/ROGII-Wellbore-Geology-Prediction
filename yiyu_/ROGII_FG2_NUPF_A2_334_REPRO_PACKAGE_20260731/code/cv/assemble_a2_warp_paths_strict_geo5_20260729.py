#!/usr/bin/env python3
"""Assemble A2 path inputs with deploy-identical strict Geo5 WARP validation rows.

The existing nested WARP matrix is already double-held for each outer-fold
training row. Only its outer validation rows came from a legacy non-Geo OOF.
This script preserves every double-held training value and replaces exactly
the outer validation block with the newly trained standalone Geo5 WARP OOF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
CANONICAL = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
OLD_PATH_ROOT = OOF / "full249_whs_a2_nested_paths_geo5_20260724"
WARP_OOF = OOF / "cv609_strict_geo5_rebuild_20260729/warp_raw_geo5/oof_raw_geo5_d.npy"
DEFAULT_OUT = OOF / "cv609_strict_geo5_rebuild_20260729/a2_paths_strict_warp_geo5"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-path-root", type=Path, default=OLD_PATH_ROOT)
    parser.add_argument("--warp-oof", type=Path, default=WARP_OOF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if sha256(FOLD_CSV) != EXPECTED_FOLD_SHA:
        raise RuntimeError("canonical Geo5 checksum mismatch")
    args.out.mkdir(parents=True, exist_ok=False)

    canonical = pd.read_parquet(CANONICAL, columns=["id", "well", "fold"])
    fold_map = pd.read_csv(FOLD_CSV, dtype={"well_id": str}).set_index("well_id")["fold"]
    mapped = canonical.well.astype(str).map(fold_map).to_numpy()
    folds = canonical.fold.to_numpy(np.int8)
    if np.isnan(mapped).any() or not np.array_equal(mapped.astype(np.int8), folds):
        raise RuntimeError("canonical row folds do not match fixed Geo5 CSV")

    old_warp_path = args.old_path_root / "warp_nested_by_outer.npy"
    old_warp = np.load(old_warp_path, mmap_mode="r")
    strict_warp = np.load(args.warp_oof, mmap_mode="r")
    if old_warp.shape != (5, len(canonical)) or strict_warp.shape != (len(canonical),):
        raise RuntimeError("WARP path shape mismatch")
    corrected = np.asarray(old_warp).copy()
    checks = []
    for outer in range(5):
        held = folds == outer
        train = ~held
        before = corrected[outer].copy()
        corrected[outer, held] = strict_warp[held]
        if not np.array_equal(corrected[outer, train], before[train]):
            raise RuntimeError(f"outer{outer}: double-held training block changed")
        if not np.array_equal(corrected[outer, held], np.asarray(strict_warp[held])):
            raise RuntimeError(f"outer{outer}: strict validation replacement failed")
        checks.append({
            "outer": outer,
            "train_rows_preserved": int(train.sum()),
            "validation_rows_replaced": int(held.sum()),
            "validation_max_abs_delta_vs_old": float(
                np.max(np.abs(before[held].astype(np.float64) - strict_warp[held].astype(np.float64)))
            ),
        })
    corrected_path = args.out / "warp_nested_by_outer.npy"
    np.save(corrected_path, corrected.astype(np.float32))

    copied = []
    for name in (
        "full249_nested_by_outer.npy",
        "stride_nested_by_outer.npy",
        "SUMMARY_stride_nested.json",
    ):
        source = args.old_path_root / name
        target = args.out / name
        shutil.copy2(source, target)
        if sha256(source) != sha256(target):
            raise RuntimeError(f"copy checksum mismatch: {name}")
        copied.append({"name": name, "source": str(source), "sha256": sha256(target)})

    metadata = {
        "protocol": "A2 outer5xinner4 paths; preserve double-held train rows and replace outer validation rows with strict standalone Geo5 WARP OOF",
        "fold_csv": str(FOLD_CSV),
        "fold_sha256": sha256(FOLD_CSV),
        "old_nested_warp": str(old_warp_path),
        "old_nested_warp_sha256": sha256(old_warp_path),
        "strict_warp_oof": str(args.warp_oof),
        "strict_warp_oof_sha256": sha256(args.warp_oof),
        "corrected_nested_warp": str(corrected_path),
        "corrected_nested_warp_sha256": sha256(corrected_path),
        "copied_unchanged": copied,
        "checks": checks,
        "strict_geo5_oof": True,
        "deployment_warp_semantics_identical_on_outer_validation": True,
    }
    (args.out / "SUMMARY.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
