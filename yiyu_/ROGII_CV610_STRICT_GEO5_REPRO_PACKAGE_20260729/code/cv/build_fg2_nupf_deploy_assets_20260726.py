#!/usr/bin/env python3
"""Build fold-specific deploy assets for full249+FG2+nested-UPF10."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from formcoord_standalone_geo5 import (
    DATA, FOLD_CSV, SEED, FormationPlaneKNN, geology_states,
    make_classifier, marker_truth, typewell_features,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "OOF/full249_fg2_nestedupf_a2_geo5_20260726"
OUT = ROOT / "OOF/kaggle_datasets/rogii-fg2-nupf-geo5-deploy-assets-v001"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--trees", type=int, default=450)
    parser.add_argument("--row-stride", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "fg2_nupf_models").mkdir()
    (args.out / "marker_models").mkdir()
    (args.out / "surface_models").mkdir()

    fold_df = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(fold_df.well_id, fold_df.fold))
    wells = [w for w in fold_df.well_id if (DATA / f"{w}__horizontal_well.csv").exists()]
    cache = {}
    t0 = time.time()
    for i, wid in enumerate(wells, 1):
        hw = pd.read_csv(DATA / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(DATA / f"{wid}__typewell.csv").sort_values("TVT").reset_index(drop=True)
        missing = np.flatnonzero(~np.isfinite(hw.TVT_input.to_numpy(float)))
        if not len(missing) or missing[0] <= 0:
            raise RuntimeError(f"invalid hidden tail: {wid}")
        ps = int(missing[0])
        x = typewell_features(tw, float(hw.X.iloc[ps - 1]), float(hw.Y.iloc[ps - 1]))
        cache[wid] = (tw, x, geology_states(tw))
        if i % 100 == 0:
            print(f"[cache] {i}/{len(wells)}", flush=True)

    rows = []
    for fold in range(5):
        start = time.time()
        train_wells = [w for w in wells if int(fold_of[w]) != fold]
        x_parts, y_parts = [], []
        for wid in train_wells:
            x, y = cache[wid][1], cache[wid][2]
            idx = np.arange(0, len(y), args.row_stride)
            x_parts.append(x[idx]); y_parts.append(y[idx])
        x_train = np.vstack(x_parts); y_train = np.concatenate(y_parts)
        classifier = make_classifier(SEED + fold, args.threads)
        classifier.set_params(n_estimators=args.trees)
        print(f"[marker fold{fold}] rows={len(y_train):,} wells={len(train_wells)}", flush=True)
        classifier.fit(x_train, y_train)
        marker_path = args.out / "marker_models" / f"marker_fold{fold}.txt"
        classifier.booster_.save_model(str(marker_path))
        median_tau = np.nanmedian(np.vstack([marker_truth(cache[w][0]) for w in train_wells]), axis=0)
        np.save(args.out / "marker_models" / f"median_tau_fold{fold}.npy", median_tau.astype(np.float64))

        surface = FormationPlaneKNN(train_wells)
        surface_path = args.out / "surface_models" / f"surface_fold{fold}.npz"
        np.savez_compressed(surface_path, wids=surface.wids.astype(str), xy=surface.xy,
                            formations=surface.f, scale=surface.scale,
                            k=np.asarray([surface.k], dtype=np.int16))

        src_model = MODEL_ROOT / f"fold_{fold}/FG2_NUPF/model_fold{fold}.txt"
        dst_model = args.out / "fg2_nupf_models" / f"model_fold{fold}.txt"
        shutil.copy2(src_model, dst_model)
        rows.append({
            "fold": fold, "train_wells": len(train_wells), "marker_rows": len(y_train),
            "marker_model": str(marker_path), "marker_sha256": sha256(marker_path),
            "surface_model": str(surface_path), "surface_sha256": sha256(surface_path),
            "fg2_model": str(dst_model), "fg2_model_sha256": sha256(dst_model),
            "runtime_seconds": time.time() - start,
        })
        del classifier, x_train, y_train, x_parts, y_parts

    base_features = json.loads((ROOT / "OOF/full249_geo5fold_20260723_094041/features.json").read_text())
    fg2_names = [
        "tm_tau_ANCC_d", "tm_tau_ASTNU_d", "tm_tau_ASTNL_d", "tm_tau_EGFDU_d",
        "tm_tau_EGFDL_d", "tm_tau_BUDA_d", "tm_thick_ANCC_ASTNU",
        "tm_thick_ASTNU_ASTNL", "tm_thick_ASTNL_EGFDU", "tm_thick_EGFDU_EGFDL",
        "tm_thick_EGFDL_BUDA",
        "tm_surface_gap_ANCC", "tm_surface_gap_ASTNU", "tm_surface_gap_ASTNL",
        "tm_surface_gap_EGFDU", "tm_surface_gap_EGFDL", "tm_surface_gap_BUDA",
        "tm_surface_gap_mean", "tm_surface_gap_std", "tm_surface_gap_range",
        "tm_surface_gap_maxabs", "tm_surface_thick_resid_ANCC_ASTNU",
        "tm_surface_thick_resid_ASTNU_ASTNL", "tm_surface_thick_resid_ASTNL_EGFDU",
        "tm_surface_thick_resid_EGFDU_EGFDL", "tm_surface_thick_resid_EGFDL_BUDA",
    ]
    upf_names = json.loads((ROOT / "OOF/upf10_nested_geo5_20260726/upf_features.json").read_text())
    (args.out / "base_features.json").write_text(json.dumps(base_features, indent=2) + "\n")
    (args.out / "fg2_features.json").write_text(json.dumps(fg2_names, indent=2) + "\n")
    (args.out / "upf_features.json").write_text(json.dumps(upf_names, indent=2) + "\n")
    (args.out / "all_features.json").write_text(json.dumps(base_features + fg2_names + upf_names, indent=2) + "\n")
    metadata = {
        "recipe": "full249_249+FG2_26+nested_UPF10",
        "fold_map": str(FOLD_CSV), "fold_sha256": sha256(FOLD_CSV),
        "marker_seed": SEED, "marker_trees": args.trees,
        "marker_row_stride": args.row_stride, "rows": rows,
        "features": {"base": 249, "fg2": 26, "upf": 10, "total": 285},
        "source_model_root": str(MODEL_ROOT), "private_safe": True,
        "runtime_seconds": time.time() - t0,
    }
    (args.out / "METADATA.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.out / "dataset-metadata.json").write_text(json.dumps({
        "title": "ROGII FG2 NUPF Geo5 Deploy Assets v001",
        "id": "yiyu0716/rogii-fg2-nupf-geo5-deploy-assets-v001",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
