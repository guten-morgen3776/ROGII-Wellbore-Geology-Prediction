#!/usr/bin/env python3
"""Build the portable code + frozen-OOF package for strict CV6.101265."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
STRICT = OOF / "cv609_strict_geo5_rebuild_20260729"
OUT = OOF / "ROGII_CV610_STRICT_GEO5_REPRO_PACKAGE_20260729"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_tree_code(source: Path, target: Path) -> None:
    for path in source.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".md", ".json", ".txt", ".csv", ".sh"}:
            copy(path, target / path.relative_to(source))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)

    cv_files = [
        "full249_reference_bundle.py",
        "rebuild_full249_geo_kmeans_fold_oof.py",
        "formcoord_standalone_geo5.py",
        "full249_fg1_fold0.py",
        "full249_fg234_fold0.py",
        "build_full249_a2_nested_paths_geo5_20260724.py",
        "build_full249_a2_nested_warp_geo5_20260724.py",
        "build_full249_a2_nested_stride_weights_geo5_20260724.py",
        "train_full249_whs_a2_nested_geo5_20260724.py",
        "build_upf10_strict_geo5_20260729.py",
        "assemble_a2_warp_paths_strict_geo5_20260729.py",
        "build_m2_nested_geo5_20260729.py",
        "train_full249_fg2_upf_a2_onefold.py",
        "train_full249_fg2_nestedupf_a2_onefold.py",
        "train_fg2_nupf_a2_m2_onefold_20260729.py",
        "summarize_full249_fg2_nestedupf_a2_geo5.py",
        "blend_sweep_stride1086_5arm_geo5.py",
        "cv62_m2_bc_postprocess_geo5_20260729.py",
        "replay_final_warp_geo5_checkpoints_20260729.py",
        "gsn_v31_honest_oof_20260726.py",
        "gsn_v351_honest_oof_geo5_20260728.py",
        "gsn_v31_v351_map_ensemble_oof_geo5_20260728.py",
        "audit_existing_gsn_v351_geo5_provenance_20260729.py",
        "build_full249_a2_deploy_caches_20260725.py",
        "build_fg2_nupf_deploy_assets_20260726.py",
        "stage_cv610_strict_kernel_assets_20260729.py",
        "verify_cv610_strict_rebuild_20260729.py",
        "train_warp_raw_strict_geo5_20260729.py",
    ]
    for name in cv_files:
        copy(ROOT / "cv" / name, OUT / "code/cv" / name)

    public_asset = ROOT / "datasets_upload/rogii-public-train19-lgb5fold-assets"
    for name in ("public_xgb_train19_source.py", "feature_columns.json", "manifest.json"):
        copy(public_asset / name, OUT / "code/full249_source" / name)

    fg2_asset = OOF / "kaggle_datasets/rogii-fg2-nupf-geo5-deploy-assets-v001"
    for name in (
        "cv_runner.py", "err_diag.py", "fg2_nupf_deploy.py", "pf_exact_legacy.py",
        "pf_torch_motion_prior_exact.py", "upf_online_legacy.py", "upf_torch_deploy.py",
        "base_features.json", "fg2_features.json", "upf_features.json", "all_features.json",
    ):
        copy(fg2_asset / name, OUT / "code/upf_fg2_deploy" / name)

    a2_asset = OOF / "kaggle_datasets/rogii-full249-a2-geo5-deploy-assets-v001"
    for path in a2_asset.iterdir():
        if path.is_file() and path.suffix in {".py", ".json"}:
            copy(path, OUT / "code/a2_deploy" / path.name)

    d_asset = STRICT / "deployment_datasets/rogii-cv610-strict-d-geo5-assets-v002"
    for name in ("fg2_nupf_a2_m2_deploy.py", "m2_arm.py", "m2_features.json", "DEPLOYMENT_PROVENANCE.json"):
        copy(d_asset / name, OUT / "code/d_deploy" / name)

    warp_asset = STRICT / "deployment_datasets/rogii-warp-geo5-final-v002"
    copy(warp_asset / "deploy_warp.py", OUT / "code/warp/deploy_warp.py")
    copy_tree_code(
        ROOT / "teammate_warp_exp207/exp207_warp_raw_train/EXP/exp204",
        OUT / "code/warp/train_exp204",
    )
    copy_tree_code(
        ROOT / "teammate_warp_exp207/exp207_warp_raw_train/EXP/exp207",
        OUT / "code/warp/train_exp207",
    )
    copy(ROOT / "teammate_warp_exp207/exp207_warp_raw_train/README.md", OUT / "code/warp/README_ORIGINAL.md")

    copy_tree_code(
        ROOT / "teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1/code",
        OUT / "code/gsn/v31/code",
    )
    copy(ROOT / "teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1/manifest.json", OUT / "code/gsn/v31/manifest.json")
    copy_tree_code(
        OOF / "_teammate_assets/kaggle_infer_v3.51/kaggle_infer_v3.51/code",
        OUT / "code/gsn/v351/code",
    )
    copy(OOF / "_teammate_assets/kaggle_infer_v3.51/kaggle_infer_v3.51/manifest.json", OUT / "code/gsn/v351/manifest.json")

    kernel_root = OOF / "kaggle_kernels/rogii-cv610-strict-d-geo5-v002"
    for path in kernel_root.iterdir():
        if path.is_file():
            copy(path, OUT / "deployment/kernel" / path.name)

    copy(OOF / "geo_kmeans_5fold.csv", OUT / "protocol/geo_kmeans_5fold.csv")
    copy(ROOT / "AGENT.md", OUT / "protocol/AGENT.md")
    copy(ROOT / "HANDOFF_20260729_CV610_STRICT_GEO5_REBUILD.md", OUT / "results/HANDOFF.md")
    result_files = {
        "FINAL_VERIFICATION.json": STRICT / "FINAL_VERIFICATION.json",
        "D_SUMMARY.json": STRICT / "D_354_strict_v2/D_m2_feature_and_direct/SUMMARY.json",
        "D_FOLD_WEIGHTS.csv": STRICT / "D_354_strict_v2/D_m2_feature_and_direct/fold_weights.csv",
        "D_CHAIN_SUMMARY.json": STRICT / "D_354_strict_v2/BC_SUMMARY.json",
        "UPF_SUMMARY.json": STRICT / "upf10_outer_excluded/SUMMARY.json",
        "WARP_SUMMARY.json": STRICT / "warp_final_geo5_checkpoint_replay/SUMMARY.json",
        "GSN_V351_PROVENANCE.json": STRICT / "gsn_v351_existing_provenance/PROVENANCE.json",
        "GSN_ENSEMBLE_PROVENANCE.json": STRICT / "gsn_v351_existing_provenance/GSN_ENSEMBLE_PROVENANCE.json",
        "A2_PATH_SUMMARY.json": STRICT / "a2_paths_strict_warp_geo5_v2/SUMMARY.json",
        "A2_SIDECAR_META.json": STRICT / "a2_sidecar_strict_warp_geo5_v2/SIDECAR_META.json",
        "DEPLOYMENT_STAGING.json": STRICT / "DEPLOYMENT_STAGING.json",
    }
    for name, source in result_files.items():
        copy(source, OUT / "results" / name)
    for fold in range(5):
        copy(STRICT / f"upf10_outer_excluded/OUTER{fold}_METADATA.json", OUT / f"results/upf/OUTER{fold}_METADATA.json")
        copy(STRICT / f"D_354_strict_v2/logs/fold{fold}.log", OUT / f"results/d_logs/fold{fold}.log")
        copy(STRICT / f"D_354_strict_v2/c_model/fold_{fold}/SUMMARY.json", OUT / f"results/d_folds/fold{fold}_INPUT_PROVENANCE.json")

    frozen = OUT / "frozen_oof"
    frozen.mkdir()
    source_arrays = {
        "d_strict_oof.npy": STRICT / "D_354_strict_v2/c_model/oof/oof.npy",
        "gsn_ensemble_oof.npy": OOF / "gsn_v31_v351_map_ensemble_oof_geo5_20260728/gsn_v31_v351_map_dual_d.npy",
        "warp_final_geo5_oof.npy": STRICT / "warp_final_geo5_checkpoint_replay/oof_final_geo5_checkpoint_replay_d.npy",
        "hmm_oof.npy": OOF / "hmm_exp224/oof.npy",
        "m2_foldout_oof.npy": OOF / "cv62_m2_bc_ablation_geo5_20260729/m2_nested/foldout.npy",
        "expected_strict_outer_oof.npy": STRICT / "D_354_strict_v2/D_m2_feature_and_direct/joint_weight_cubic_outer_oof.npy",
    }
    for name, source in source_arrays.items():
        copy(source, frozen / name)
    np.savez_compressed(
        frozen / "canonical_compact.npz",
        truth=np.load(ROOT / "experiments/repro_1086/truth.npy").astype(np.float32),
        folds=np.load(ROOT / "experiments/repro_1086/folds.npy").astype(np.int8),
        wells=np.load(ROOT / "experiments/repro_1086/wells.npy", allow_pickle=True).astype(str),
    )

    external = [
        OOF / "full249_geo5fold_20260723_094041",
        OOF / "full249_whs_a2_nested_paths_geo5_20260724",
        OOF / "cv62_m2_bc_ablation_geo5_20260729/m2_nested/m2_nested_by_outer.npy",
        OOF / "warp_exp207/gr_features_cache.pkl",
        *[OOF / f"warp_exp207/warp_raw_fold{fold}.pt" for fold in range(5)],
        *[OOF / f"_teammate_assets/kaggle_infer_v3.51/kaggle_infer_v3.51/weights/fold_{fold}_best.pth" for fold in range(5)],
        *[ROOT / f"teammate_wody/kaggle_infer_v3.1/kaggle_infer_v3.1/weights/fold_{fold}_best.pth" for fold in range(5)],
    ]
    manifest_entries = []
    for path in external:
        if path.is_file():
            manifest_entries.append({"path": str(path), "type": "file", "bytes": path.stat().st_size, "sha256": sha256(path)})
        else:
            manifest_entries.append({"path": str(path), "type": "directory", "included": False})
    manifest = {
        "package": OUT.name,
        "scope": "complete strict Geo5 pipeline code plus frozen OOF; large training data/caches/checkpoints referenced by hash",
        "formal_cv": 6.101265172372747,
        "fold_csv_sha256": "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da",
        "external_assets": manifest_entries,
    }
    (OUT / "ASSET_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "external_assets": len(manifest_entries)}, indent=2))


if __name__ == "__main__":
    main()
