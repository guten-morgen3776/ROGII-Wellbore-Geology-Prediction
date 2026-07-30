#!/usr/bin/env python3
"""Stage local Kaggle datasets for the strict Geo5 D pipeline (no upload)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
STRICT = OOF / "cv609_strict_geo5_rebuild_20260729"
DATASETS = STRICT / "deployment_datasets"
WARP_SOURCE = STRICT / "warp_final_geo5_checkpoint_replay"
WARP_CODE_SOURCE = ROOT / "datasets_upload/rogii-physical5fold-warp-arm-v001/deploy_warp.py"
V31_SOURCE = ROOT / "teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1"
D_HELPER_SOURCE = OOF / "kaggle_datasets/rogii-cv609-d-geo5-deploy-assets-v001"
D_MODEL_SOURCE = STRICT / "D_354_strict_v2/c_model"
D_SUMMARY = STRICT / "D_354_strict_v2/D_m2_feature_and_direct/SUMMARY.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    DATASETS.mkdir(parents=True, exist_ok=False)

    warp_out = DATASETS / "rogii-warp-geo5-final-v002"
    warp_out.mkdir()
    shutil.copy2(WARP_CODE_SOURCE, warp_out / "deploy_warp.py")
    bundle = WARP_SOURCE / "warp_final_geo5_bundle.pt"
    shutil.copy2(bundle, warp_out / "warp_raw_bundle.pt")
    shutil.copy2(WARP_SOURCE / "SUMMARY.json", warp_out / "WARP_PROVENANCE.json")
    write_json(warp_out / "dataset-metadata.json", {
        "title": "ROGII WARP Geo5 Final v002",
        "id": "yiyu0716/rogii-warp-geo5-final-v002",
        "licenses": [{"name": "CC0-1.0"}],
    })

    v31_out = DATASETS / "rogii-gsn-v31-geo5-local-v002"
    shutil.copytree(V31_SOURCE, v31_out)
    write_json(v31_out / "dataset-metadata.json", {
        "title": "ROGII GSN v31 Geo5 Local v002",
        "id": "yiyu0716/rogii-gsn-v31-geo5-local-v002",
        "licenses": [{"name": "CC0-1.0"}],
    })

    d_out = DATASETS / "rogii-cv610-strict-d-geo5-assets-v002"
    d_out.mkdir()
    for name in ("fg2_nupf_a2_m2_deploy.py", "m2_arm.py", "m2_features.json"):
        shutil.copy2(D_HELPER_SOURCE / name, d_out / name)
    model_out = d_out / "fg2_nupf_a2_m2_models"
    model_out.mkdir()
    model_records = []
    for fold in range(5):
        source = D_MODEL_SOURCE / f"fold_{fold}/FG2_NUPF_A2_M2/model_fold{fold}.txt"
        target = model_out / f"model_fold{fold}.txt"
        shutil.copy2(source, target)
        model_records.append({
            "fold": fold, "source": str(source), "sha256": sha256(target),
            "bytes": target.stat().st_size,
        })
    summary = json.loads(D_SUMMARY.read_text())
    write_json(d_out / "DEPLOYMENT_PROVENANCE.json", {
        "strict_geo5_formal_cv": summary["formal_outer"]["metrics"]["rmse"],
        "fold_sha256": summary["fold_sha256"],
        "models": model_records,
        "fullfit_weights": summary["fullfit_diagnostic"]["weights"],
        "fullfit_cubic_coef": summary["fullfit_diagnostic"]["cubic_coef"],
        "source_summary": str(D_SUMMARY),
        "source_summary_sha256": sha256(D_SUMMARY),
    })
    write_json(d_out / "dataset-metadata.json", {
        "title": "ROGII CV610 Strict D Geo5 Assets v002",
        "id": "yiyu0716/rogii-cv610-strict-d-geo5-assets-v002",
        "licenses": [{"name": "CC0-1.0"}],
    })

    manifest = {
        "status": "LOCAL_STAGED_NOT_UPLOADED",
        "datasets": {
            "warp": str(warp_out),
            "gsn_v31": str(v31_out),
            "d": str(d_out),
            "gsn_v351_reused": str(OOF / "kaggle_datasets/rogii-gsn-v351-infer-v001"),
        },
        "hashes": {
            "warp_bundle": sha256(warp_out / "warp_raw_bundle.pt"),
            "gsn_v31_manifest": sha256(v31_out / "manifest.json"),
            "d_provenance": sha256(d_out / "DEPLOYMENT_PROVENANCE.json"),
        },
    }
    write_json(STRICT / "DEPLOYMENT_STAGING.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
