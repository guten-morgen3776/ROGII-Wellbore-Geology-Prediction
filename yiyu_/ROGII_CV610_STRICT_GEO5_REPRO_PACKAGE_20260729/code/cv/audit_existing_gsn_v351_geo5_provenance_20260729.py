#!/usr/bin/env python3
"""Build non-fabricated provenance for the existing v3.51 Geo5 OOF asset."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
OOF_ROOT = OOF / "gsn_v351_honest_oof_geo5_20260728"
PACKAGE = OOF / "_teammate_assets/kaggle_infer_v3.51/kaggle_infer_v3.51"
V31_PACKAGE = ROOT / "teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1"
ENSEMBLE_ROOT = OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728"
OUT = OOF / "cv609_strict_geo5_rebuild_20260729/gsn_v351_existing_provenance"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if sha256(FOLD_CSV) != EXPECTED_FOLD_SHA:
        raise RuntimeError("canonical Geo5 checksum mismatch")
    summary = json.loads((OOF_ROOT / "SUMMARY.json").read_text())
    manifest = json.loads((PACKAGE / "manifest.json").read_text())
    if summary.get("fold_sha256") != EXPECTED_FOLD_SHA or not summary.get("fully_oof"):
        raise RuntimeError("v3.51 OOF summary is not canonical strict Geo5")
    if summary.get("manifest") != manifest:
        raise RuntimeError("OOF embedded manifest differs from checkpoint package manifest")

    fold_map = pd.read_csv(FOLD_CSV, dtype={"well_id": str}).set_index("well_id").fold
    checkpoint_records = []
    fold_oof_records = []
    manifest_by_name = {item["file"]: item for item in manifest["weights"]}
    for fold in range(5):
        name = f"fold_{fold}_best.pth"
        checkpoint = PACKAGE / "weights" / name
        expected = manifest_by_name[name]
        if sha256(checkpoint) != expected["sha256"] or checkpoint.stat().st_size != expected["bytes"]:
            raise RuntimeError(f"fold{fold} checkpoint manifest mismatch")
        checkpoint_records.append({
            "fold": fold,
            "path": str(checkpoint),
            "sha256": sha256(checkpoint),
            "bytes": checkpoint.stat().st_size,
        })

        pred_path = OOF_ROOT / f"fold_{fold}_pred.parquet"
        part = pd.read_parquet(pred_path, columns=["id", "fold"])
        wells = part.id.astype(str).str.rsplit("_", n=1).str[0]
        if not part.fold.eq(fold).all() or not wells.map(fold_map).eq(fold).all():
            raise RuntimeError(f"fold{fold} OOF row membership mismatch")
        fold_oof_records.append({
            "fold": fold,
            "path": str(pred_path),
            "sha256": sha256(pred_path),
            "rows": len(part),
            "wells": int(wells.nunique()),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    fold_copy = OUT / "geo_kmeans_5fold.csv"
    shutil.copy2(FOLD_CSV, fold_copy)
    oof_outputs = {}
    for name, result in summary["results"].items():
        path = Path(result["path"])
        if sha256(path) != result["sha256"]:
            raise RuntimeError(f"{name} OOF checksum mismatch")
        oof_outputs[name] = {
            "path": str(path), "sha256": sha256(path), "rmse": result["rmse"]
        }

    provenance = {
        "asset": "existing GSN v3.51 canonical Geo5 OOF and inference checkpoints",
        "source_archive": summary["archive"],
        "source_archive_sha256": summary["archive_sha256"],
        "fold_csv": str(fold_copy),
        "fold_csv_sha256": sha256(fold_copy),
        "checkpoints": checkpoint_records,
        "fold_oof_membership": fold_oof_records,
        "oof_outputs": oof_outputs,
        "training_logs": {
            "available": False,
            "status": "NOT_SUPPLIED_BY_SOURCE_ARCHIVE",
            "reason": (
                "The original v3.51 RAR contains code, best checkpoints, README, and manifest only. "
                "Other local GeoSteerNet logs have non-matching checkpoint hashes and are not attributed."
            ),
            "fabricated_or_inferred": False,
        },
        "strict_geo5_oof_verified": True,
        "checkpoint_driven_oof_verified": True,
        "private_safe": True,
    }
    (OUT / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    v31_manifest = json.loads((V31_PACKAGE / "manifest.json").read_text())
    v31_checkpoints = []
    for item in v31_manifest["weights"]:
        checkpoint = V31_PACKAGE / "weights" / item["file"]
        if sha256(checkpoint) != item["sha256"] or checkpoint.stat().st_size != item["bytes"]:
            raise RuntimeError(f"v3.1 checkpoint mismatch: {item['file']}")
        v31_checkpoints.append({
            "file": item["file"], "path": str(checkpoint),
            "sha256": sha256(checkpoint), "bytes": checkpoint.stat().st_size,
        })
    ensemble_summary = json.loads((ENSEMBLE_ROOT / "SUMMARY.json").read_text())
    if ensemble_summary.get("fold_sha256") != EXPECTED_FOLD_SHA or not ensemble_summary.get("fully_oof"):
        raise RuntimeError("GSN ensemble is not canonical Geo5 OOF")
    ensemble_folds = []
    for fold in range(5):
        pred_path = ENSEMBLE_ROOT / f"fold_{fold}_pred.parquet"
        part = pd.read_parquet(pred_path, columns=["id", "fold"])
        wells = part.id.astype(str).str.rsplit("_", n=1).str[0]
        if not part.fold.eq(fold).all() or not wells.map(fold_map).eq(fold).all():
            raise RuntimeError(f"ensemble fold{fold} membership mismatch")
        ensemble_folds.append({
            "fold": fold, "path": str(pred_path), "sha256": sha256(pred_path),
            "rows": len(part), "wells": int(wells.nunique()),
        })
    dual_path = Path(ensemble_summary["results"]["dual"]["path"])
    if sha256(dual_path) != ensemble_summary["results"]["dual"]["sha256"]:
        raise RuntimeError("GSN ensemble dual OOF checksum mismatch")
    ensemble_provenance = {
        "asset": "existing v3.1 + v3.51 map-average dual-decode GSN ensemble",
        "fold_csv_sha256": EXPECTED_FOLD_SHA,
        "v31_manifest": str(V31_PACKAGE / "manifest.json"),
        "v31_manifest_sha256": sha256(V31_PACKAGE / "manifest.json"),
        "v31_checkpoints": v31_checkpoints,
        "v351_provenance": str(OUT / "PROVENANCE.json"),
        "v351_provenance_sha256": sha256(OUT / "PROVENANCE.json"),
        "fold_oof_membership": ensemble_folds,
        "dual_oof": str(dual_path),
        "dual_oof_sha256": sha256(dual_path),
        "dual_oof_rmse": ensemble_summary["results"]["dual"]["rmse"],
        "strict_geo5_oof_verified": True,
        "private_safe": True,
    }
    (OUT / "GSN_ENSEMBLE_PROVENANCE.json").write_text(
        json.dumps(ensemble_provenance, indent=2) + "\n"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
