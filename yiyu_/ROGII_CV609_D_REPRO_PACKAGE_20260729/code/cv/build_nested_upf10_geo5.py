#!/usr/bin/env python3
"""Build per-outer UPF10 sidecars with a nested full249 comparator.

Nine UPF columns are deterministic same-well physical features. The tenth,
upf_level_vs_full249_base, is rebuilt for every outer fold from the existing
outer5 x inner4 full249 path matrix: outer validation rows use outer OOF and
outer training rows use double-held inner OOF predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XY = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache/Xy.parquet"
OLD_UPF = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/upf_level_fold1_v1/upf_level_cached_gap6_features.parquet"
OLD_NAMES = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/upf_level_fold1_v1/upf_level_cached_gap6_features.features.json"
NESTED_F249 = ROOT / "OOF/full249_whs_a2_nested_paths_geo5_20260724/full249_nested_by_outer.npy"
FOLD_CSV = ROOT / "OOF/geo_kmeans_5fold.csv"
OUT = ROOT / "OOF/upf10_nested_geo5_20260726"
COMPARATOR = "upf_level_vs_full249_base"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--old-upf", type=Path, default=OLD_UPF)
    parser.add_argument("--nested-full249", type=Path, default=NESTED_F249)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    names = json.loads(OLD_NAMES.read_text())
    if len(names) != 10 or COMPARATOR not in names or "upf_level_d" not in names:
        raise RuntimeError("unexpected UPF10 definition")
    xy = pd.read_parquet(XY, columns=["id", "well"])
    old = pd.read_parquet(args.old_upf, columns=names)
    nested = np.load(args.nested_full249, mmap_mode="r")
    n = len(xy)
    if old.shape != (n, 10) or nested.shape != (5, n):
        raise RuntimeError(f"shape mismatch old={old.shape} nested={nested.shape} n={n}")
    wells = xy.well.astype(str)
    codes, unique_wells = pd.factorize(wells, sort=False)
    counts = np.bincount(codes).astype(np.float64)
    if len(unique_wells) != 773 or np.any(counts <= 0):
        raise RuntimeError("unexpected canonical well coverage")

    base = old[names].to_numpy(np.float32, copy=True)
    comp_j = names.index(COMPARATOR)
    upf_level_j = names.index("upf_level_d")
    rows = []
    for outer in range(5):
        full_path = np.asarray(nested[outer], dtype=np.float64)
        sums = np.bincount(codes, weights=full_path, minlength=len(unique_wells))
        well_level = sums / counts
        block = base.copy()
        block[:, comp_j] = block[:, upf_level_j] - well_level[codes].astype(np.float32)
        if not np.isfinite(block).all():
            raise RuntimeError(f"outer{outer}: non-finite nested UPF")
        path = args.out / f"upf10_sidecar_outer{outer}.npy"
        np.save(path, block)
        rows.append({
            "outer": outer,
            "path": str(path),
            "sha256": sha256(path),
            "comparator_mean": float(block[:, comp_j].mean()),
            "comparator_std": float(block[:, comp_j].std()),
        })

    (args.out / "upf_features.json").write_text(json.dumps(names, indent=2) + "\n")
    meta = {
        "protocol": "UPF9 deterministic same-well physical + nested outer5xinner4 full249 comparator",
        "fold_csv": str(FOLD_CSV),
        "fold_sha256": sha256(FOLD_CSV),
        "rows": n,
        "wells": int(len(unique_wells)),
        "features": names,
        "deterministic_columns_reused": [x for x in names if x != COMPARATOR],
        "rebuilt_column": COMPARATOR,
        "old_upf": str(args.old_upf),
        "old_upf_sha256": sha256(args.old_upf),
        "nested_full249": str(args.nested_full249),
        "nested_full249_sha256": sha256(args.nested_full249),
        "full249_inner_preprocessing": "outer-train imputer approximation, as declared by source asset",
        "outers": rows,
        "private_safe": True,
        "target_oof": True,
    }
    (args.out / "METADATA.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
