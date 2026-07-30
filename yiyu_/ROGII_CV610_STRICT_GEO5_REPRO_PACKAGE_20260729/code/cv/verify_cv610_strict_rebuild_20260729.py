#!/usr/bin/env python3
"""Final integrity gates for the strict-Geo5 CV6.10 rebuild."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import lightgbm as lgb


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
STRICT = OOF / "cv609_strict_geo5_rebuild_20260729"
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"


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
    require(sha256(OOF / "geo_kmeans_5fold.csv") == EXPECTED_FOLD_SHA, "fold hash")

    upf = json.loads((STRICT / "upf10_outer_excluded/SUMMARY.json").read_text())
    require(upf["fold_sha256"] == EXPECTED_FOLD_SHA and len(upf["outers"]) == 5, "UPF summary")
    for record in upf["outers"]:
        require(record["held_donor_overlap"] == 0, f"UPF outer{record['outer']} donor overlap")
        require(sha256(Path(record["sidecar"])) == record["sidecar_sha256"], "UPF sidecar hash")

    warp = json.loads((STRICT / "warp_final_geo5_checkpoint_replay/SUMMARY.json").read_text())
    require(warp["fold_sha256"] == EXPECTED_FOLD_SHA, "WARP fold hash")
    require(warp["deployment_checkpoint_identical"], "WARP deployment identity")
    require(abs(warp["oof_rmse"] - 10.824097581037773) < 1e-9, "WARP CV")
    require(sha256(Path(warp["oof"])) == warp["oof_sha256"], "WARP OOF hash")
    require(sha256(Path(warp["deploy_bundle"])) == warp["deploy_bundle_sha256"], "WARP bundle hash")

    gsn = json.loads((STRICT / "gsn_v351_existing_provenance/GSN_ENSEMBLE_PROVENANCE.json").read_text())
    require(gsn["fold_csv_sha256"] == EXPECTED_FOLD_SHA, "GSN fold hash")
    require(abs(gsn["dual_oof_rmse"] - 7.447391891910711) < 1e-9, "GSN ensemble CV")
    require(sha256(Path(gsn["dual_oof"])) == gsn["dual_oof_sha256"], "GSN OOF hash")

    d_summary_path = STRICT / "D_354_strict_v2/D_m2_feature_and_direct/SUMMARY.json"
    d_summary = json.loads(d_summary_path.read_text())
    require(d_summary["fold_sha256"] == EXPECTED_FOLD_SHA, "D fold hash")
    require(abs(d_summary["formal_outer"]["metrics"]["rmse"] - 6.101265172372747) < 1e-9, "D CV")
    for _name, arm in d_summary["arms"].items():
        require(sha256(Path(arm["path"])) == arm["sha256"], f"arm hash: {_name}")

    model_root = STRICT / "deployment_datasets/rogii-cv610-strict-d-geo5-assets-v002/fg2_nupf_a2_m2_models"
    feature_names = []
    for fold in range(5):
        model = lgb.Booster(model_file=str(model_root / f"model_fold{fold}.txt"))
        names = model.feature_name()
        require(len(names) == 354 and len(set(names)) == 354, f"D fold{fold} schema")
        feature_names.append(names)
    require(all(names == feature_names[0] for names in feature_names), "D feature order drift")

    kernel = OOF / "kaggle_kernels/rogii-cv610-strict-d-geo5-v002/rogii-cv610-strict-d-geo5-v002.py"
    text = kernel.read_text()
    expected_weights = d_summary["fullfit_diagnostic"]["weights"]
    constants = {
        "W_FG2_M2": expected_weights["fg2_nupf_a2_m2"],
        "W_SDF": expected_weights["gsn_ensemble"],
        "W_WARP": expected_weights["warp"],
        "W_HMM": expected_weights["hmm"],
        "W_M2": expected_weights["m2"],
    }
    for name, expected in constants.items():
        match = re.search(rf"^{name}\s*=\s*([^\n]+)$", text, flags=re.MULTILINE)
        require(match is not None and abs(float(match.group(1)) - expected) < 1e-15, f"kernel {name}")
    for value in d_summary["fullfit_diagnostic"]["cubic_coef"]:
        require(repr(value) in text, f"kernel cubic coefficient {value}")

    result = {
        "status": "PASS",
        "fold_sha256": EXPECTED_FOLD_SHA,
        "strict_formal_cv": d_summary["formal_outer"]["metrics"]["rmse"],
        "fullfit_diagnostic_cv": d_summary["fullfit_diagnostic"]["metrics"]["rmse"],
        "kernel": str(kernel),
        "kernel_sha256": sha256(kernel),
        "d_summary_sha256": sha256(d_summary_path),
        "private_safe": True,
        "kaggle_upload_status": "NOT_UPLOADED",
    }
    (STRICT / "FINAL_VERIFICATION.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
