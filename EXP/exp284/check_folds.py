"""exp284 / STEP 0 — ★リーク・ゲート。

wody_wody の ensemble_submit.ipynb は **v3.1 と v3.51 の OOF マップを井ごとに平均**する。
これが honest であるためには、両版の fold 割当が **完全に一致**していなければならない
(食い違えば、ある井について片方の版はその井を train で見ている = リーク)。

  v3.1  : Config.CV_SPLIT_STRATEGY = "geo_kmeans"  → 実行時に KMeans(seed=5) + StratifiedGroupKFold
  v3.51 : Config.CV_SPLIT_STRATEGY = "fixed_csv"   → wody_wody/geo_kmeans_5fold.csv を読むだけ

ここでは 3 者を突き合わせる:
  (a) v3.51 port の fixed_csv 分割(= CSV そのもの)
  (b) v3.1 の geo_kmeans をこの環境で再計算したもの
  (c) exp264/folds.json (本人ノート fingerprint と一致検証済みの v3.1 分割)

さらに (b) を本人ノートの fingerprint(fold サイズ / typewell group 数 / geo cluster 数)
と照合する。1 つでもズレたら以降の 2 版アンサンブル評価は無効。

出力: EXP/exp284/artifacts/fold_gate.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
SPLIT_CSV = REPO / "wody_wody" / "geo_kmeans_5fold.csv"
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
os.environ.setdefault("ROGII_SPLIT_CSV", str(SPLIT_CSV))
sys.path.insert(0, str(EXP_DIR / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config.cnn_sdf_config import Config  # noqa: E402
from src.dataset import describe_well_cv_splits, list_well_cv_splits  # noqa: E402

# 本人ノート(notebook/cnn_sdf.ipynb cell4, v3.22 学習時)の実測 fingerprint
EXPECTED = pd.DataFrame(
    [
        {"fold": 0, "n_train": 619, "n_val": 154, "n_typewell_groups_val": 144, "n_geo_clusters_val": 5},
        {"fold": 1, "n_train": 618, "n_val": 155, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
        {"fold": 2, "n_train": 618, "n_val": 155, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
        {"fold": 3, "n_train": 618, "n_val": 155, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
        {"fold": 4, "n_train": 619, "n_val": 154, "n_typewell_groups_val": 152, "n_geo_clusters_val": 5},
    ]
)


def fold_of_from_splits(well_files, splits) -> dict[str, int]:
    out: dict[str, int] = {}
    for fold, (_tr, va) in enumerate(splits):
        for i in va:
            out[well_files[int(i)].name.split("__")[0]] = fold
    return out


def main() -> int:
    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    print(f"TRAIN_DIR = {train_dir}  wells = {len(well_files)}")
    assert len(well_files) == 773, f"expected 773 train wells, got {len(well_files)}"
    assert SPLIT_CSV.is_file(), f"missing {SPLIT_CSV}"

    # (a) v3.51 = fixed_csv
    sp_fixed = list_well_cv_splits(well_files, train_dir=train_dir, strategy="fixed_csv")
    fold_fixed = fold_of_from_splits(well_files, sp_fixed)

    # (b) v3.1 = geo_kmeans を再計算
    sp_geo = list_well_cv_splits(well_files, train_dir=train_dir, strategy="geo_kmeans")
    fold_geo = fold_of_from_splits(well_files, sp_geo)
    desc = describe_well_cv_splits(well_files, sp_geo, train_dir=train_dir, strategy="geo_kmeans")
    print("\n── (b) v3.1 geo_kmeans 再計算 ──")
    print(desc.to_string(index=False))
    fingerprint_ok = bool(
        desc[EXPECTED.columns].reset_index(drop=True).equals(EXPECTED.reset_index(drop=True))
    )
    print(f"fingerprint match (本人ノート実測) = {fingerprint_ok}")

    # (c) exp264 folds.json
    fold_264 = json.loads((EXP_DIR.parent / "exp264" / "folds.json").read_text())["fold_of"]

    def cmp(a: dict, b: dict) -> dict:
        keys_ok = set(a) == set(b)
        mism = sorted(w for w in a if keys_ok and a[w] != b[w])
        return {"keys_equal": keys_ok, "n_mismatch": len(mism), "examples": mism[:10]}

    res = {
        "n_wells": len(well_files),
        "fingerprint_v31_geokmeans_ok": fingerprint_ok,
        "fixed_csv_vs_geokmeans": cmp(fold_fixed, fold_geo),
        "fixed_csv_vs_exp264": cmp(fold_fixed, fold_264),
        "geokmeans_vs_exp264": cmp(fold_geo, fold_264),
        "fold_sizes_fixed": {str(k): int(v) for k, v in
                             pd.Series(list(fold_fixed.values())).value_counts().sort_index().items()},
    }
    res["GATE_PASS"] = bool(
        fingerprint_ok
        and res["fixed_csv_vs_geokmeans"]["n_mismatch"] == 0
        and res["fixed_csv_vs_exp264"]["n_mismatch"] == 0
    )

    print("\n── 突き合わせ ──")
    for k in ("fixed_csv_vs_geokmeans", "fixed_csv_vs_exp264", "geokmeans_vs_exp264"):
        print(f"  {k:26s}: keys_equal={res[k]['keys_equal']}  mismatch={res[k]['n_mismatch']}")
    print(f"\nGATE_PASS = {res['GATE_PASS']}")

    out_dir = EXP_DIR / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fold_gate.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    (out_dir / "folds.json").write_text(json.dumps({"fold_of": fold_fixed}, indent=0))
    print(f"wrote {out_dir/'fold_gate.json'}")
    return 0 if res["GATE_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
