#!/usr/bin/env python3
"""Train one geo5 fold of FG2-NUPF-A2 with nested M2 path/cross features."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from full249_fg1_fold0 import BASE, FG1_FEATURES
from full249_fg234_fold0 import CONSISTENCY_FEATURES
from train_full249_fg2_nestedupf_a2_onefold import attach_block, train_variant
from train_full249_fg2_upf_a2_onefold import attach_well_features, fg2_well_features


ROOT = Path("/root/rogii")
XY = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache/Xy.parquet"
UPF_ROOT = ROOT / "OOF/upf10_nested_geo5_20260726"
A2_ROOT = ROOT / "OOF/full249_whs_a2_nested_geo5_20260724"
M2_ROOT = ROOT / "OOF/cv62_m2_bc_ablation_geo5_20260729/m2_nested"
DEFAULT_OUT = ROOT / "OOF/cv62_m2_bc_ablation_geo5_20260729/c_model"

M2_FEATURES = [
    "m2_path_d",
    "m2_minus_full249", "abs_m2_minus_full249",
    "m2_minus_warp", "abs_m2_minus_warp",
    "m2_minus_hmm", "abs_m2_minus_hmm",
    "m2_minus_stride", "abs_m2_minus_stride",
    "m2_minus_upf_path", "abs_m2_minus_upf_path",
    "m2_minus_cons_whs_mean", "abs_m2_minus_cons_whs_mean",
    "m2_minus_cons_all_mean", "abs_m2_minus_cons_all_mean",
    "blend035_full249_m2", "blend035_minus_full249",
    "blend035_minus_cons_whs_mean", "src_stack_m2_std", "src_stack_m2_range",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def add_m2_features(frame: pd.DataFrame, m2: np.ndarray) -> pd.DataFrame:
    values: dict[str, np.ndarray] = {"m2_path_d": m2.astype(np.float32)}
    pairs = {
        "full249": "path_full249_d",
        "warp": "path_warp_d",
        "hmm": "path_hmm_d",
        "stride": "path_stride_d",
        "upf_path": "upf_path_d",
        "cons_whs_mean": "cons_whs_mean",
        "cons_all_mean": "cons_all_mean",
    }
    for short, source in pairs.items():
        delta = values["m2_path_d"] - frame[source].to_numpy(np.float32)
        values[f"m2_minus_{short}"] = delta
        values[f"abs_m2_minus_{short}"] = np.abs(delta)
    blend = (
        0.65 * frame["path_full249_d"].to_numpy(np.float32)
        + 0.35 * values["m2_path_d"]
    )
    values["blend035_full249_m2"] = blend
    values["blend035_minus_full249"] = blend - frame["path_full249_d"].to_numpy(np.float32)
    values["blend035_minus_cons_whs_mean"] = blend - frame["cons_whs_mean"].to_numpy(np.float32)
    stack = np.column_stack([
        frame["path_full249_d"].to_numpy(np.float32),
        frame["path_warp_d"].to_numpy(np.float32),
        frame["path_hmm_d"].to_numpy(np.float32),
        frame["path_stride_d"].to_numpy(np.float32),
        values["m2_path_d"],
    ])
    values["src_stack_m2_std"] = np.std(stack, axis=1)
    values["src_stack_m2_range"] = np.max(stack, axis=1) - np.min(stack, axis=1)
    if list(values) != M2_FEATURES:
        raise RuntimeError("M2 feature order drifted")
    return pd.concat([frame, pd.DataFrame(values, index=frame.index)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--upf-root", type=Path, default=UPF_ROOT)
    parser.add_argument("--a2-root", type=Path, default=A2_ROOT)
    parser.add_argument("--m2-root", type=Path, default=M2_ROOT)
    parser.add_argument("--threads", type=int, default=25)
    parser.add_argument("--n-estimators", type=int, default=8000)
    parser.add_argument("--early-stopping", type=int, default=200)
    args = parser.parse_args()
    fold_out = args.out_root / f"fold_{args.fold}"
    fold_out.mkdir(parents=True, exist_ok=False)
    started = time.time()

    base_names = json.loads((BASE / "features.json").read_text())
    upf_names = json.loads((args.upf_root / "upf_features.json").read_text())
    a2_names = json.loads((args.a2_root / "a2_features.json").read_text())
    if (len(base_names), len(upf_names), len(a2_names), len(M2_FEATURES)) != (249, 10, 49, 20):
        raise RuntimeError("feature count mismatch")

    marker, consistency = fg2_well_features(args.fold)
    fold_features = BASE / "features" / f"fold_{args.fold}"
    train = attach_well_features(pd.read_parquet(fold_features / "Xy_train.parquet"), marker, consistency)
    val = attach_well_features(pd.read_parquet(fold_features / "Xy_val.parquet"), marker, consistency)
    ids = pd.read_parquet(XY, columns=["id"]).id.astype(str)
    positions = pd.Series(np.arange(len(ids), dtype=np.int64), index=ids.to_numpy())

    upf_path = args.upf_root / f"upf10_sidecar_outer{args.fold}.npy"
    a2_path = args.a2_root / "sidecars" / f"a2_sidecar_outer{args.fold}.npy"
    m2_path = args.m2_root / "m2_nested_by_outer.npy"
    upf = np.load(upf_path, mmap_mode="r")
    a2 = np.load(a2_path, mmap_mode="r")
    m2 = np.load(m2_path, mmap_mode="r")[args.fold]
    train = attach_block(train, positions, upf, upf_names)
    val = attach_block(val, positions, upf, upf_names)
    train = attach_block(train, positions, a2, a2_names)
    val = attach_block(val, positions, a2, a2_names)
    train_pos = positions.reindex(train.id.astype(str)).to_numpy(np.int64)
    val_pos = positions.reindex(val.id.astype(str)).to_numpy(np.int64)
    train = add_m2_features(train, np.asarray(m2[train_pos]))
    val = add_m2_features(val, np.asarray(m2[val_pos]))

    features = base_names + FG1_FEATURES + CONSISTENCY_FEATURES + upf_names + a2_names + M2_FEATURES
    if len(features) != 354 or len(set(features)) != 354:
        raise RuntimeError("expected 354 unique features")
    result = train_variant(
        "FG2_NUPF_A2_M2", args.fold, train, val, features, args.out_root,
        args.threads, args.n_estimators, args.early_stopping,
        oof_status=(
            "STRICT_GEO5: complete outer fold excluded from UPF donors; "
            "A2 validation WARP from deploy-identical Geo5 checkpoint and "
            "training rows retain outer5xinner4 double-held WARP"
        ),
    )
    protocol = {
        "fold": args.fold,
        "definition": "FG2_NUPF_A2 334 + strict nested M2 path/cross 20 = 354",
        "inputs": {
            "upf_sidecar": str(upf_path),
            "upf_sidecar_sha256": sha256(upf_path),
            "a2_sidecar": str(a2_path),
            "a2_sidecar_sha256": sha256(a2_path),
            "m2_nested": str(m2_path),
            "m2_nested_sha256": sha256(m2_path),
        },
        "m2_features": M2_FEATURES,
        "result": result,
        "total_runtime_seconds": time.time() - started,
        "private_safe": True,
        "target_oof": True,
    }
    (fold_out / "SUMMARY.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
