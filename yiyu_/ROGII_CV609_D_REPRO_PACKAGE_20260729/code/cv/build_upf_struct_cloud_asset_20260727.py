#!/usr/bin/env python3
"""Serialize the fixed train-derived UPF formation cloud used at inference."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path("/root/rogii")
COMP = ROOT / "datasets/rogii-wellbore-geology-prediction"
ASSET = ROOT / "OOF/kaggle_datasets/rogii-fg2-nupf-geo5-deploy-assets-v001"
OUTPUT = ASSET / "upf_struct_cloud.npz"
SUMMARY = ASSET / "upf_struct_cloud_summary.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    os.environ["ROGII_ROOT"] = str(COMP)
    os.environ["DATA_DIR"] = str(COMP)
    sys.path.insert(0, str(ASSET))
    import cv_runner
    import pf_torch_motion_prior_exact as motion
    from cv_runner import WellStore

    cv_runner.DATA_ROOT = COMP
    motion._STRUCT_CLOUD = None
    start = time.time()
    motion._init_struct_cloud(WellStore(COMP))
    build_seconds = time.time() - start
    arrays = {}
    forms = []
    for index, form in enumerate(motion.FORMATION_COLS):
        block = motion._STRUCT_CLOUD[form]
        prefix = f"form_{index}"
        xy = np.asarray(block["xy"], dtype=np.float64)
        surface = np.asarray(block["s"], dtype=np.float64)
        wells = np.asarray(block["well"], dtype=str)
        arrays[f"{prefix}_xy"] = xy
        arrays[f"{prefix}_s"] = surface
        arrays[f"{prefix}_well"] = wells
        forms.append({
            "index": index,
            "formation": form,
            "rows": int(len(surface)),
            "xy_sha256": hashlib.sha256(xy.tobytes()).hexdigest(),
            "surface_sha256": hashlib.sha256(surface.tobytes()).hexdigest(),
            "well_sha256": hashlib.sha256(wells.tobytes()).hexdigest(),
        })
    np.savez_compressed(OUTPUT, **arrays)
    report = {
        "asset": str(OUTPUT),
        "asset_sha256": sha256(OUTPUT),
        "source": "exact pf_torch_motion_prior_exact._init_struct_cloud over competition train",
        "private_safe": True,
        "build_seconds": build_seconds,
        "formations": forms,
    }
    SUMMARY.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
