#!/usr/bin/env python3
"""Verify protocol fingerprints and optional numerical reproduction outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_FOLD_SHA = (
    "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--u-beam", type=Path)
    parser.add_argument("--blend-summary", type=Path)
    args = parser.parse_args()

    result: dict[str, object] = {}
    fold_sha = sha256(args.fold_map)
    fold_frame = pd.read_csv(args.fold_map)
    result["fold_map"] = {
        "sha256": fold_sha,
        "expected_sha256": EXPECTED_FOLD_SHA,
        "pass": fold_sha == EXPECTED_FOLD_SHA,
        "wells": int(len(fold_frame)),
    }
    if fold_sha != EXPECTED_FOLD_SHA:
        raise RuntimeError("fold map checksum mismatch")

    if args.u_beam is not None:
        with np.load(args.u_beam, allow_pickle=True) as pack:
            pred = pack["pred"]
            truth = pack["truth"]
            key = str(pack["key"]) if "key" in pack.files else "unknown"
        score = float(np.sqrt(np.mean((truth - pred) ** 2)))
        result["u_beam"] = {
            "rows": int(len(pred)),
            "finite": bool(np.isfinite(pred).all()),
            "selected_key": key,
            "rmse": score,
            "expected_rmse": 12.01470467109389,
            "pass": bool(
                len(pred) == 3783989
                and np.isfinite(pred).all()
                and key == "post"
                and abs(score - 12.01470467109389) <= 5e-5
            ),
        }
        if not result["u_beam"]["pass"]:
            raise RuntimeError("U-beam numerical verification failed")

    if args.blend_summary is not None:
        summary = json.loads(args.blend_summary.read_text())
        score = float(summary["projected"]["rmse"])
        result["physical_u"] = {
            "rmse": score,
            "expected_rmse": 9.752183032063975,
            "pass": abs(score - 9.752183032063975) <= 5e-5,
        }
        if not result["physical_u"]["pass"]:
            raise RuntimeError("physical+U numerical verification failed")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
