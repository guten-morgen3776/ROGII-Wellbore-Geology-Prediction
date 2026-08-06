#!/usr/bin/env python3
"""Build train-derived deployment caches for full249-A2.

Outputs are Private-safe: fold-specific imputers use only each fold's training
wells, and the STRIDE surface index contains samples from competition train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np


ROOT = Path("/root/rogii")
DEFAULT_ASSET = ROOT / "OOF/kaggle_datasets/rogii-full249-a2-geo5-deploy-assets-v001"
COMP_ROOT = ROOT / "datasets/rogii-wellbore-geology-prediction"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_well_hash(wells: list[str]) -> str:
    payload = json.dumps(sorted(map(str, wells)), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def export_surface_index(asset: Path) -> dict:
    if str(asset) not in sys.path:
        sys.path.insert(0, str(asset))
    import stride_deploy

    t0 = time.time()
    records = stride_deploy._surface_records(COMP_ROOT / "train")
    centers = np.stack([record["center"] for record in records]).astype(np.float64)
    lengths = np.asarray([len(record["sample_x"]) for record in records], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    sample_x = np.concatenate([record["sample_x"] for record in records]).astype(np.float64)
    sample_y = np.concatenate([record["sample_y"] for record in records]).astype(np.float64)
    labels = np.concatenate([record["sample_labels"] for record in records], axis=0).astype(np.float64)
    output = asset / "stride_surface_index.npz"
    np.savez_compressed(
        output,
        centers=centers,
        offsets=offsets,
        sample_x=sample_x,
        sample_y=sample_y,
        sample_labels=labels,
        surfaces=np.asarray(stride_deploy.SURFACES),
        samples_per_well=np.asarray([64], dtype=np.int32),
    )
    return {
        "path": str(output),
        "sha256": sha256(output),
        "bytes": output.stat().st_size,
        "wells": len(records),
        "samples": len(sample_x),
        "elapsed_s": time.time() - t0,
    }


def build_imputers(asset: Path) -> list[dict]:
    if str(asset) not in sys.path:
        sys.path.insert(0, str(asset))
    import a2_deploy

    feature_env = json.loads((asset / "manifest.json").read_text()).get(
        "public_train19_feature_env", {}
    )
    output_dir = asset / "imputers"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for fold in range(5):
        t0 = time.time()
        wells = json.loads((asset / "folds" / f"train_wells_fold{fold}.json").read_text())
        pseudo = a2_deploy._make_fold_root(COMP_ROOT, wells, fold)
        source = a2_deploy._import_source(
            asset / "public_xgb_train19_source.py", pseudo, feature_env, fold
        )
        si, dfield = source._build_imputers(t0)
        payload = {
            "protocol": "geo_kmeans fold-train-only full249 imputers",
            "private_safe": True,
            "fold": fold,
            "train_wells": wells,
            "train_well_hash": stable_well_hash(wells),
            "source_sha256": sha256(asset / "public_xgb_train19_source.py"),
            "FI": source.FI,
            "DI": source.DI,
            "SI": si,
            "DFIELD": dfield,
        }
        output = output_dir / f"imputers_fold{fold}.joblib"
        joblib.dump(payload, output, compress=3)
        check = joblib.load(output)
        if check["fold"] != fold or check["train_well_hash"] != payload["train_well_hash"]:
            raise RuntimeError(f"fold{fold}: serialized imputer audit failed")
        rows.append(
            {
                "fold": fold,
                "path": str(output),
                "sha256": sha256(output),
                "bytes": output.stat().st_size,
                "train_wells": len(wells),
                "train_well_hash": payload["train_well_hash"],
                "types": {
                    "FI": type(check["FI"]).__name__,
                    "DI": type(check["DI"]).__name__,
                    "SI": type(check["SI"]).__name__,
                    "DFIELD": type(check["DFIELD"]).__name__,
                },
                "elapsed_s": time.time() - t0,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    args = parser.parse_args()
    args.asset.mkdir(parents=True, exist_ok=True)
    summary = {
        "protocol": "full249-A2 train-derived deploy caches v1",
        "private_safe": True,
        "surface_index": export_surface_index(args.asset),
        "imputers": build_imputers(args.asset),
    }
    output = args.asset / "CACHE_SUMMARY.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
