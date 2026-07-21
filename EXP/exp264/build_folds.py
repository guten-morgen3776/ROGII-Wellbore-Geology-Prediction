"""exp264 / STEP 1 — wody_wody の geo-kmeans fold 分割をローカルで再構成し、
本人ノート実測の fingerprint と一致するか検証する。

fingerprint (notebook/cnn_sdf.ipynb cell4 の出力, v3.22 学習時):
     fold  n_train  n_val  n_typewell_groups_val  n_geo_clusters_val
        0      619    154                    144                   5
        1      618    155                    152                   5
        2      618    155                    152                   5
        3      618    155                    152                   5
        4      619    154                    152                   5

一致しなければ fold_k_best.pth の val 井を誤認する = OOF にリークが混じるため、
ここが通らない限り先へ進んではいけない。

出力: EXP/exp264/folds.json  {well_id: fold}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
sys.path.insert(0, str(EXP_DIR / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config.cnn_sdf_config import Config  # noqa: E402
from src.dataset import (  # noqa: E402
    describe_well_cv_splits,
    list_well_cv_splits,
)

EXPECTED = pd.DataFrame(
    [
        {"fold": 0, "n_train": 619, "n_val": 154, "n_typewell_groups_val": 144, "n_geo_clusters_val": 5},
        {"fold": 1, "n_train": 618, "n_val": 155, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
        {"fold": 2, "n_train": 618, "n_val": 155, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
        {"fold": 3, "n_train": 618, "n_val": 155, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
        {"fold": 4, "n_train": 619, "n_val": 154, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
    ]
)


def main() -> int:
    train_dir = Path(Config.TRAIN_DIR)
    print(f"TRAIN_DIR = {train_dir}  (exists={train_dir.is_dir()})")
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    print(f"wells = {len(well_files)}  cv_strategy = {Config.CV_SPLIT_STRATEGY}")
    assert len(well_files) == 773, f"expected 773 train wells, got {len(well_files)}"

    splits = list_well_cv_splits(well_files, train_dir=train_dir)
    desc = describe_well_cv_splits(well_files, splits, train_dir=train_dir)
    print("\n── reconstructed ──")
    print(desc.to_string(index=False))
    print("\n── expected (本人ノート実測) ──")
    print(EXPECTED.to_string(index=False))

    cols = ["n_train", "n_val", "n_typewell_groups_val", "n_geo_clusters_val"]
    ok = bool((desc[cols].values == EXPECTED[cols].values).all())
    print(f"\nFINGERPRINT MATCH: {ok}")

    fold_of: dict[str, int] = {}
    for fold, (_tr, va) in enumerate(splits):
        for i in va:
            fold_of[well_files[i].name.split("__")[0]] = fold
    assert len(fold_of) == len(well_files), "val sets do not partition the wells"

    out = EXP_DIR / "folds.json"
    out.write_text(json.dumps({"match": ok, "fold_of": fold_of}, indent=1))
    print(f"wrote {out}  ({len(fold_of)} wells)")

    counts = np.bincount(list(fold_of.values()), minlength=5)
    print("val counts per fold:", counts.tolist())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
