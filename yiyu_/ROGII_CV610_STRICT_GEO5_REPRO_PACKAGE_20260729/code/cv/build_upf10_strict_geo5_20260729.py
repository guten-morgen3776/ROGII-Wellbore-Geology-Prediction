#!/usr/bin/env python3
"""Build exact UPF9/10 sidecars with the complete outer Geo5 fold excluded.

For outer k, every structural formation donor from fold k is removed before
packing or predicting any well. The same fold-excluded cloud is used for both
outer-train and outer-validation rows, so downstream training features cannot
carry information derived from outer-validation formation surfaces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
CANONICAL = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
NESTED_FULL249 = OOF / "full249_whs_a2_nested_paths_geo5_20260724/full249_nested_by_outer.npy"
ASSET = OOF / "kaggle_datasets/rogii-fg2-nupf-geo5-deploy-assets-v001"
DEFAULT_OUT = OOF / "cv609_strict_geo5_rebuild_20260729/upf10_outer_excluded"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"

os.environ.setdefault("ROGII_ROOT", str(DATA))
os.environ.setdefault("DATA_DIR", str(DATA))
sys.path.insert(0, str(ASSET))
import cv_runner  # noqa: E402
import pf_torch_motion_prior_exact as motion  # noqa: E402
from cv_runner import WellStore  # noqa: E402
from upf_online_legacy import _cluster_modes  # noqa: E402


FAMILIES = (
    ("struct_hybrid_revert", 16, 120, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs055_revert", 32, 300, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs060_rate075_revert", 16, 120, "pf_scale_8", 1.0 / 3.0),
    ("struct_hybrid_softobs060_rate075_starttight_revert", 16, 120, "pf_scale_8", 1.0 / 3.0),
)
FEATURES = [
    "upf_path_d", "upf_level_d", "upf_level_vs_full249_base",
    "upf_level_vs_pf_ancc", "upf_mode_std", "upf_mode_range",
    "upf_entropy", "upf_top_prob", "upf_top2_gap_ft", "upf_neartie_10_25",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_strict_cloud(allowed_wells: set[str]) -> dict[str, dict[str, object]]:
    rows: dict[str, list[np.ndarray]] = {name: [] for name in motion.FORMATION_COLS}
    well_rows: dict[str, list[np.ndarray]] = {name: [] for name in motion.FORMATION_COLS}
    for wid in sorted(allowed_wells):
        path = DATA / "train" / f"{wid}__horizontal_well.csv"
        frame = pd.read_csv(path, usecols=["X", "Y", *motion.FORMATION_COLS])
        take = np.linspace(0, len(frame) - 1, min(motion.SUBW, len(frame))).astype(int)
        xy = frame[["X", "Y"]].to_numpy(np.float64)[take]
        for formation in motion.FORMATION_COLS:
            surface = frame[formation].interpolate(limit_direction="both").to_numpy(np.float64)
            block = np.column_stack([xy, surface[take]])
            valid = np.isfinite(block).all(axis=1)
            if valid.any():
                rows[formation].append(block[valid])
                well_rows[formation].append(np.full(int(valid.sum()), wid, dtype="U16"))
    cloud: dict[str, dict[str, object]] = {}
    for formation in motion.FORMATION_COLS:
        values = np.vstack(rows[formation]).astype(np.float64)
        wells = np.concatenate(well_rows[formation]).astype(str)
        cloud[formation] = {
            "xy": values[:, :2],
            "s": values[:, 2],
            "well": wells,
            "tree": cKDTree(values[:, :2]),
        }
    return cloud


def family_sources(store: WellStore) -> tuple[list[object], np.ndarray]:
    wells = [store.wells[wid] for wid in store.ids()]
    all_rows = []
    for variant, seeds, particles, column, _prior in FAMILIES:
        started = time.time()
        packs = [motion.pack_well(well, store, variant) for well in wells]
        if any(pack is None for pack in packs):
            missing = [well.well_id for well, pack in zip(wells, packs) if pack is None]
            raise RuntimeError(f"{variant}: failed packs {missing[:10]}")
        outputs = motion.pf_by_scale_for_wells(packs, seeds, particles, chunk=32)
        rows = [
            (output[column][well.ps_idx:].astype(np.float64) - float(well.last_known)).astype(np.float32)
            for well, output in zip(wells, outputs)
        ]
        all_rows.append(np.concatenate(rows).astype(np.float32))
        print(
            f"[outer UPF] {variant} seeds={seeds} particles={particles} "
            f"rows={sum(map(len, rows))} elapsed={time.time()-started:.1f}s device={motion.DEV}",
            flush=True,
        )
    return wells, np.vstack(all_rows).astype(np.float32)


def make_sidecar(
    canonical: pd.DataFrame,
    wells: list[object],
    sources: np.ndarray,
    base_pred: np.ndarray,
) -> np.ndarray:
    expected_ids: list[str] = []
    for well in wells:
        expected_ids.extend(
            f"{well.well_id}_{row}" for row in range(well.ps_idx, len(well.md))
        )
    source_pos = pd.Series(np.arange(len(expected_ids), dtype=np.int64), index=np.asarray(expected_ids))
    take = source_pos.reindex(canonical.id.astype(str)).to_numpy()
    if pd.isna(take).any():
        raise RuntimeError("UPF canonical ID coverage failure")
    source = sources[:, take.astype(np.int64)].astype(np.float64)
    priors = np.asarray([family[4] for family in FAMILIES], dtype=np.float64)
    priors /= priors.sum()
    result = np.zeros((len(canonical), len(FEATURES)), dtype=np.float32)
    result[:, 0] = (priors @ source).astype(np.float32)
    pf = canonical.pf_ancc_d.to_numpy(np.float64)
    for _well, group in canonical.groupby(canonical.well.astype(str), sort=False):
        pos = group.index.to_numpy(np.int64)
        paths = source[:, pos]
        levels = paths.mean(axis=1)
        upf_level = float(priors @ levels)
        mode_levels, mode_probs = _cluster_modes(levels, priors, 6.0)
        order = np.argsort(mode_probs)[::-1]
        mode_levels, mode_probs = mode_levels[order], mode_probs[order]
        if len(mode_probs) > 1:
            top2_gap = float(abs(mode_levels[0] - mode_levels[1]))
            near_tie = float(
                10.0 <= top2_gap <= 25.0
                and mode_probs[1] >= 0.60 * mode_probs[0]
                and mode_probs[1] >= 0.20
            )
        else:
            top2_gap, near_tie = 0.0, 0.0
        mode_std = float(np.sqrt(np.sum(mode_probs * (mode_levels - upf_level) ** 2)))
        entropy = 0.0 if len(mode_probs) <= 1 else float(
            -np.sum(mode_probs * np.log(np.maximum(mode_probs, 1e-12))) / np.log(len(mode_probs))
        )
        cumulative = np.cumsum(mode_probs)
        keep = (mode_probs > 0.03) | (cumulative <= 0.95)
        if len(keep):
            keep[0] = True
        kept = mode_levels[keep] if np.any(keep) else mode_levels[:1]
        mode_range = float(np.max(kept) - np.min(kept)) if len(kept) else 0.0
        values = np.asarray(
            [
                upf_level,
                upf_level - float(np.mean(base_pred[pos])),
                upf_level - float(np.mean(pf[pos])),
                mode_std,
                mode_range,
                entropy,
                mode_probs[0] if len(mode_probs) else 1.0,
                top2_gap,
                near_tie,
            ],
            dtype=np.float32,
        )
        result[pos, 1:] = values[None, :]
    if not np.isfinite(result).all():
        raise RuntimeError("strict UPF sidecar contains non-finite values")
    return result


def run_outer(outer: int, out: Path) -> None:
    started = time.time()
    fold_map = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(fold_map.well_id.astype(str), fold_map.fold.astype(int)))
    allowed = {well for well, fold in fold_of.items() if fold != outer}
    held = {well for well, fold in fold_of.items() if fold == outer}
    if len(allowed) + len(held) != 773 or allowed & held:
        raise RuntimeError("fold donor partition failure")
    cv_runner.DATA_ROOT = DATA
    motion._STRUCT_CLOUD = build_strict_cloud(allowed)
    donor_wells = set()
    for formation in motion.FORMATION_COLS:
        donor_wells.update(np.asarray(motion._STRUCT_CLOUD[formation]["well"]).astype(str))
    if donor_wells != allowed or donor_wells & held:
        raise RuntimeError("strict structural cloud contains held-fold donors")
    store = WellStore(DATA)
    wells, sources = family_sources(store)
    canonical = pd.read_parquet(CANONICAL, columns=["id", "well", "pf_ancc_d", "fold"])
    nested = np.load(NESTED_FULL249, mmap_mode="r")
    if nested.shape != (5, len(canonical)):
        raise RuntimeError("nested full249 shape mismatch")
    sidecar = make_sidecar(canonical, wells, sources, np.asarray(nested[outer]))
    out.mkdir(parents=True, exist_ok=True)
    side_path = out / f"upf10_sidecar_outer{outer}.npy"
    source_path = out / f"upf_family_paths_outer{outer}.npy"
    np.save(side_path, sidecar)
    np.save(source_path, sources)
    record = {
        "outer": outer,
        "protocol": "complete outer Geo5 fold excluded from structural donor cloud",
        "fold_csv": str(FOLD_CSV),
        "fold_sha256": sha256(FOLD_CSV),
        "allowed_donor_wells": len(allowed),
        "held_wells": len(held),
        "held_donor_overlap": 0,
        "sidecar": str(side_path),
        "sidecar_sha256": sha256(side_path),
        "family_paths": str(source_path),
        "family_paths_sha256": sha256(source_path),
        "rows": len(canonical),
        "features": FEATURES,
        "elapsed_s": time.time() - started,
        "private_safe": True,
        "strict_geo5_oof": True,
    }
    (out / f"OUTER{outer}_METADATA.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


def assemble(out: Path) -> None:
    records = []
    for outer in range(5):
        path = out / f"OUTER{outer}_METADATA.json"
        if not path.exists():
            raise FileNotFoundError(path)
        record = json.loads(path.read_text())
        sidecar = out / f"upf10_sidecar_outer{outer}.npy"
        if record["sidecar_sha256"] != sha256(sidecar):
            raise RuntimeError(f"outer{outer} sidecar checksum mismatch")
        records.append(record)
    (out / "upf_features.json").write_text(json.dumps(FEATURES, indent=2) + "\n")
    summary = {
        "protocol": "strict outer-fold-excluded UPF9 + nested full249 comparator UPF10",
        "fold_csv": str(FOLD_CSV),
        "fold_sha256": sha256(FOLD_CSV),
        "outers": records,
        "private_safe": True,
        "strict_geo5_oof": True,
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer", type=int, default=-1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    if sha256(FOLD_CSV) != EXPECTED_FOLD_SHA:
        raise RuntimeError("canonical fold checksum mismatch")
    np.random.seed(42)
    import torch

    torch.manual_seed(42)
    if args.assemble:
        assemble(args.out)
    elif 0 <= args.outer < 5:
        run_outer(args.outer, args.out)
    else:
        raise SystemExit("provide --outer 0..4 or --assemble")


if __name__ == "__main__":
    main()
