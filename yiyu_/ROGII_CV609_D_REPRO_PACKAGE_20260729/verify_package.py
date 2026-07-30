#!/usr/bin/env python3
"""Verify file integrity and the key schema invariants of this package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np


ROOT = Path(__file__).resolve().parent
FOLD_SHA256 = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    failures = []
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing: {relative}")
        elif digest(path) != expected:
            failures.append(f"checksum: {relative}")
    if digest(ROOT / "geo_kmeans_5fold.csv") != FOLD_SHA256:
        failures.append("canonical fold-map checksum")

    frozen = ROOT / "frozen_oof"
    canonical = np.load(frozen / "canonical_compact.npz")
    rows = len(canonical["truth"])
    for name in (
        "fg2_nupf_a2_m2_oof.npy", "gsn_ensemble_oof.npy", "warp_oof.npy",
        "hmm_oof.npy", "m2_foldout_oof.npy", "expected_d_outer_oof.npy",
    ):
        values = np.load(frozen / name, mmap_mode="r")
        if values.shape != (rows,) or not np.isfinite(values).all():
            failures.append(f"frozen OOF shape/finite: {name}")

    d_asset = ROOT / "deployment/assets/rogii-cv609-d-geo5-deploy-assets-v001"
    for fold in range(5):
        model = lgb.Booster(
            model_file=str(d_asset / "fg2_nupf_a2_m2_models" / f"model_fold{fold}.txt")
        )
        if model.num_feature() != 354:
            failures.append(f"D fold{fold} feature count: {model.num_feature()}")
    summary = json.loads((ROOT / "results/SUMMARY.json").read_text())
    if abs(summary["formal_outer"]["metrics"]["rmse"] - 6.093587739803292) > 1e-12:
        failures.append("formal CV summary")

    if failures:
        raise SystemExit("PACKAGE VERIFICATION FAILED\n" + "\n".join(failures))
    print(f"PACKAGE VERIFIED: files, {rows:,} OOF rows, five 354-feature D models")


if __name__ == "__main__":
    main()
