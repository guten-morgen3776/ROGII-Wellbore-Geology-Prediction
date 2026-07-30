#!/usr/bin/env python3
"""Verify package structure, frozen OOF alignment, and recorded CV."""
from __future__ import annotations

import hashlib
import json
import py_compile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
EXPECTED_ROWS = 3_783_989
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"
EXPECTED_CV = 6.101265172372747


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    require(sha256(ROOT / "protocol/geo_kmeans_5fold.csv") == EXPECTED_FOLD_SHA, "fold hash")
    compact = np.load(ROOT / "frozen_oof/canonical_compact.npz")
    require(len(compact["truth"]) == EXPECTED_ROWS, "canonical row count")
    require(len(compact["folds"]) == EXPECTED_ROWS, "fold row count")
    require(set(np.unique(compact["folds"]).tolist()) == set(range(5)), "fold values")
    arrays = [
        "d_strict_oof.npy", "gsn_ensemble_oof.npy", "warp_final_geo5_oof.npy",
        "hmm_oof.npy", "m2_foldout_oof.npy", "expected_strict_outer_oof.npy",
    ]
    for name in arrays:
        values = np.load(ROOT / "frozen_oof" / name, mmap_mode="r")
        require(values.shape == (EXPECTED_ROWS,), f"{name} shape")
        require(np.isfinite(values).all(), f"{name} finite")
    report = json.loads((ROOT / "reproduced_cv_report.json").read_text())
    require(abs(report["formal_outer_crossfit_cv"] - EXPECTED_CV) < 1e-10, "reproduced CV")
    require(report["expected_oof_max_abs_delta"] <= 1e-5, "reproduced OOF delta")
    final = json.loads((ROOT / "results/FINAL_VERIFICATION.json").read_text())
    require(final["status"] == "PASS", "source final verification")
    require(abs(final["strict_formal_cv"] - EXPECTED_CV) < 1e-10, "source CV")
    kernel = ROOT / "deployment/kernel/rogii-cv610-strict-d-geo5-v002.py"
    py_compile.compile(str(kernel), doraise=True)
    require(len(list((ROOT / "code/cv").glob("*.py"))) >= 25, "CV code inventory")
    print(json.dumps({
        "status": "PASS",
        "rows": EXPECTED_ROWS,
        "formal_cv": EXPECTED_CV,
        "code_files": len(list(ROOT.rglob("*.py"))),
        "kernel_sha256": sha256(kernel),
    }, indent=2))


if __name__ == "__main__":
    main()
