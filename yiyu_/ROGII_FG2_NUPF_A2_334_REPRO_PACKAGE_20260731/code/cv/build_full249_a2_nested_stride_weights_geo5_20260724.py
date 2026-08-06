#!/usr/bin/env python3
"""Nested STRIDE projected path for A2: outer5×inner4 weight crossfit.

Physical path and U-beam arrays are the existing private-safe OOF vectors.
For each outer k / inner j, convex weights (w_p, w_u) are fit only on
folds \\ {k,j}, then applied to fold-j rows. Val rows (fold==k) keep the
existing projected OOF.

This nests the *blend weights* (the learned STRIDE fusion). The physical LGB
head itself remains the stacked outer OOF (rebuilding 20 physical heads +
nested surfaces is a follow-on). Documented in SUMMARY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
FOLD_MAP = OOF / "geo_kmeans_5fold.csv"
PHYSICAL = OOF / "stride_nonpf_u_centered_repro_20260724/nonpf_physical_u_reproduction/oof_physical_u_raw.npy"
# Prefer direct physical if present; else raw before projection.
PHYSICAL_ALT = OOF / "experiments/repro_1086/physical_lgb_v8_nested_l47/oof_direct.npy"
if not PHYSICAL_ALT.exists():
    PHYSICAL_ALT = ROOT / "experiments/repro_1086/physical_lgb_v8_nested_l47/oof_direct.npy"
U_BEAM = OOF / "stride_nonpf_u_centered_repro_20260724/u_beam_oof.npy"
PROJECTED = OOF / "stride_nonpf_u_centered_repro_20260724/nonpf_physical_u_reproduction/oof_physical_u_projected.npy"
DEFAULT_OUT = OOF / "full249_whs_a2_nested_paths_geo5_20260724"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_weights(y: np.ndarray, phys: np.ndarray, ubeam: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Unconstrained least squares then project to a practical non-negative cone.

    Matches the production style where weights need not sum to 1 exactly
    (see nonpf weights.csv). We solve min ||y - wp*phys - wu*u|| and clip.
    """
    a = np.column_stack([phys[mask], ubeam[mask]])
    coef, _, _, _ = np.linalg.lstsq(a, y[mask], rcond=None)
    wp = float(np.clip(coef[0], 0.0, 2.0))
    wu = float(np.clip(coef[1], 0.0, 2.0))
    return wp, wu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    canon = pd.read_parquet(CANON, columns=["id", "well", "fold", "target"])
    n = len(canon)
    folds = canon["fold"].to_numpy(np.int8)
    y = canon["target"].to_numpy(np.float64)

    # Physical: prefer nested-assembled physical if available, else raw component.
    if PHYSICAL_ALT.exists():
        phys = np.load(PHYSICAL_ALT).astype(np.float64)
        phys_src = str(PHYSICAL_ALT)
    else:
        phys = np.load(PHYSICAL).astype(np.float64)
        phys_src = str(PHYSICAL)
    ubeam = np.load(U_BEAM).astype(np.float64)
    projected = np.load(PROJECTED).astype(np.float64)
    for name, arr in ("phys", phys), ("ubeam", ubeam), ("projected", projected):
        if arr.shape != (n,):
            raise RuntimeError(f"{name} shape {arr.shape} != {n}")

    nested = np.full((5, n), np.nan, np.float64)
    weight_rows = []
    for outer in range(5):
        nested[outer, folds == outer] = projected[folds == outer]
        for inner in range(5):
            if inner == outer:
                continue
            train = (folds != outer) & (folds != inner)
            valid = folds == inner
            wp, wu = fit_weights(y, phys, ubeam, train)
            nested[outer, valid] = wp * phys[valid] + wu * ubeam[valid]
            weight_rows.append(
                {
                    "outer": outer,
                    "inner": inner,
                    "weight_physical": wp,
                    "weight_u_beam": wu,
                    "train_rmse": float(
                        np.sqrt(np.mean((y[train] - (wp * phys[train] + wu * ubeam[train])) ** 2))
                    ),
                    "valid_rmse": float(
                        np.sqrt(np.mean((y[valid] - (wp * phys[valid] + wu * ubeam[valid])) ** 2))
                    ),
                }
            )
        if not np.isfinite(nested[outer]).all():
            raise RuntimeError(f"outer{outer}: NaNs in nested stride")

    np.save(out / "stride_nested_by_outer.npy", nested.astype(np.float32))
    pd.DataFrame(weight_rows).to_csv(out / "stride_nested_weights.csv", index=False)
    report = {
        "protocol": "nested_outer5_inner4_stride_weights",
        "warning": (
            "Physical / U-beam base vectors are stacked outer OOF (or nested physical "
            "assembly if available); only fusion weights are double-held nested."
        ),
        "physical_source": phys_src,
        "u_beam_source": str(U_BEAM),
        "projected_source": str(PROJECTED),
        "artifact": str(out / "stride_nested_by_outer.npy"),
        "sha256": sha256(out / "stride_nested_by_outer.npy"),
        "fold_sha256": sha256(FOLD_MAP),
        "weights": weight_rows,
    }
    (out / "SUMMARY_stride_nested.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("protocol", "warning", "artifact", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
