#!/usr/bin/env python3
"""Verify FG2-NUPF-A2 334 reproduction package integrity (in-package files)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"
REQUIRED = [
    "docs/TECHNICAL_SPEC.md",
    "README.md",
    "BUILD_ORDER.md",
    "ASSET_MANIFEST.json",
    "protocol/geo_kmeans_5fold.csv",
    "protocol/FOLD_SHA256.txt",
    "protocol/full249_features_249.json",
    "protocol/fg2_features_26.json",
    "protocol/upf_features_10.json",
    "protocol/a2_features_49.json",
    "protocol/fg2_nupf_a2_features_334.json",
    "code/cv/train_full249_fg2_nestedupf_a2_onefold.py",
    "code/cv/build_nested_upf10_geo5.py",
    "code/cv/build_full249_a2_nested_paths_geo5_20260724.py",
    "code/cv/train_full249_whs_a2_nested_geo5_20260724.py",
    "code/cv/full249_fg2_onefold.py",
    "code/cv/run_hmm_h_oof_geo_kmeans.py",
    "code/cv/build_full249_a2_nested_warp_geo5_20260724.py",
    "code/cv/build_full249_a2_nested_stride_weights_geo5_20260724.py",
    "code/full249_source/public_xgb_train19_source.py",
    "frozen_oof/fg2_nupf_a2_334_oof.npy",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_list(path: Path) -> list:
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        return obj
    raise TypeError(path)


def main() -> int:
    errors: list[str] = []
    for rel in REQUIRED:
        if not (PKG / rel).exists():
            errors.append(f"missing: {rel}")

    fold_sha = (PKG / "protocol/FOLD_SHA256.txt").read_text().strip()
    if fold_sha != EXPECTED_FOLD_SHA:
        errors.append(f"fold sha mismatch: {fold_sha}")
    actual = sha256_file(PKG / "protocol/geo_kmeans_5fold.csv")
    if actual != EXPECTED_FOLD_SHA:
        errors.append(f"geo_kmeans_5fold.csv sha mismatch: {actual}")

    dims = {
        "full249": 249,
        "fg2": 26,
        "upf": 10,
        "a2": 49,
        "all": 334,
    }
    f249 = load_list(PKG / "protocol/full249_features_249.json")
    fg2 = load_list(PKG / "protocol/fg2_features_26.json")
    upf = load_list(PKG / "protocol/upf_features_10.json")
    a2 = load_list(PKG / "protocol/a2_features_49.json")
    all334 = load_list(PKG / "protocol/fg2_nupf_a2_features_334.json")
    for name, n, arr in (
        ("full249", dims["full249"], f249),
        ("fg2", dims["fg2"], fg2),
        ("upf", dims["upf"], upf),
        ("a2", dims["a2"], a2),
        ("all", dims["all"], all334),
    ):
        if len(arr) != n:
            errors.append(f"{name}: expected {n} features, got {len(arr)}")
    if all334 != f249 + fg2 + upf + a2:
        errors.append("334 list is not exact concat 249||26||10||49")
    if len(set(all334)) != 334:
        errors.append("334 feature names are not unique")

    models = list((PKG / "frozen_models/canonical_334").glob("model_fold*.txt"))
    if len(models) != 5:
        errors.append(f"expected 5 frozen models, found {len(models)}")

    manifest = json.loads((PKG / "ASSET_MANIFEST.json").read_text())
    if manifest.get("feature_count") != 334:
        errors.append("ASSET_MANIFEST feature_count != 334")
    if abs(float(manifest.get("canonical_pooled_rmse", -1)) - 7.071852) > 1e-6:
        errors.append("ASSET_MANIFEST canonical_pooled_rmse mismatch")

    external = manifest.get("external_assets", {})
    missing_ext = [k for k, v in external.items() if isinstance(v, dict) and not v.get("exists", True)]
    # nested dicts (sidecars / ckpts)
    for k, v in external.items():
        if isinstance(v, dict) and "path" not in v:
            for sk, sv in v.items():
                if isinstance(sv, dict) and sv.get("exists") is False:
                    missing_ext.append(f"{k}.{sk}")

    print(
        json.dumps(
            {
                "status": "ok" if not errors else "error",
                "package": str(PKG),
                "errors": errors,
                "external_assets_missing_on_host": missing_ext,
                "n_required_ok": len(REQUIRED) - sum(1 for e in errors if e.startswith("missing:")),
            },
            indent=2,
        )
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
