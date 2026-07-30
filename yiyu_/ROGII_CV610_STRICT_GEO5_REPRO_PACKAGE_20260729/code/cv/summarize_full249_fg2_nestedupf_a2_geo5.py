#!/usr/bin/env python3
"""Merge and diagnose honest nested-UPF FG2 geo5 OOF shards."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "OOF/full249_fg2_nestedupf_a2_geo5_20260726"
XY = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache/Xy.parquet"
FOLD_CSV = ROOT / "OOF/geo_kmeans_5fold.csv"
REFERENCES = {
    "full249": ROOT / "OOF/full249_geo5fold_20260723_094041/oof/oof.npy",
    "FG2": ROOT / "OOF/full249_fg2_geo5_20260726/oof/oof.npy",
    "nested_A2": ROOT / "OOF/full249_whs_a2_nested_geo5_20260724/oof.npy",
    "quarantine_FG2_UPF": ROOT / "OOF/full249_fg2_upf_a2_geo5_20260726/FG2_UPF/oof/oof.npy",
    "quarantine_FG2_UPF_A2": ROOT / "OOF/full249_fg2_upf_a2_geo5_20260726/FG2_UPF_A2/oof/oof.npy",
}
VARIANTS = ["FG2_NUPF", "FG2_NUPF_A2"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def metrics(y: np.ndarray, pred: np.ndarray, wells: np.ndarray) -> dict[str, float]:
    e = pred - y
    pw = pd.DataFrame({"well": wells, "e2": e * e}).groupby("well", sort=False).e2.mean().pow(.5)
    return {"rmse": float(np.sqrt(np.mean(e * e))), "mean_per_well_rmse": float(pw.mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=EXP)
    args = parser.parse_args()
    exp = args.root
    ref = pd.read_parquet(XY, columns=["id", "well", "target"])
    y = ref.target.to_numpy(float)
    wells = ref.well.astype(str).to_numpy()
    baseline = np.load(REFERENCES["full249"]).astype(float)
    base_pw = pd.DataFrame({"well": wells, "e2": (baseline - y) ** 2}).groupby("well").e2.mean().pow(.5)
    report: dict[str, object] = {
        "experiment": "full249+FG2+nested-UPF10 and +nested-A2 geo5",
        "fold_csv": str(FOLD_CSV), "fold_sha256": sha256(FOLD_CSV),
        "upf_status": "UPF9 deterministic; full249 comparator outer5xinner4 target-OOF",
        "a2_status": "nested outer5xinner4", "overall_status": "HONEST TARGET-OOF",
        "known_boundary": "nested full249 inner preprocessing uses outer-train imputer approximation",
        "references": {}, "variants": {},
    }
    for name, path in REFERENCES.items():
        p = np.load(path).astype(float)
        report["references"][name] = {**metrics(y, p, wells), "path": str(path)}

    fold_table = []
    for variant in VARIANTS:
        shards, fold_rows = [], []
        for fold in range(5):
            path = exp / f"fold_{fold}" / variant / f"oof_fold{fold}.parquet"
            frame = pd.read_parquet(path, columns=["id", "well", "target", "pred", "fold"])
            rmse = float(np.sqrt(np.mean((frame.pred - frame.target) ** 2)))
            fold_rows.append({"variant": variant, "fold": fold, "n": len(frame), "rmse": rmse})
            shards.append(frame)
        pred_df = pd.concat(shards, ignore_index=True)
        if pred_df.id.duplicated().any():
            raise RuntimeError(f"{variant}: duplicate id")
        merged = ref.merge(pred_df[["id", "pred", "fold"]], on="id", how="left",
                           validate="one_to_one", sort=False)
        if merged.pred.isna().any():
            raise RuntimeError(f"{variant}: incomplete OOF")
        pred = merged.pred.to_numpy(float)
        out = exp / variant / "oof"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "oof.npy", pred.astype(np.float32))
        merged[["id", "well", "target", "pred", "fold"]].to_parquet(out / "oof.parquet", index=False)
        pw = merged.assign(e2=(pred - y) ** 2).groupby("well", sort=False).e2.mean().pow(.5).rename("rmse").to_frame()
        pw["rmse_full249"] = base_pw.reindex(pw.index)
        pw["delta"] = pw.rmse - pw.rmse_full249
        pw["bucket"] = pd.cut(pw.rmse_full249, [-np.inf, 6, 10, np.inf],
                              labels=["good<=6", "medium6-10", "hard>10"])
        pw.reset_index().to_csv(exp / variant / "per_well_metrics.csv", index=False)
        bucket = pw.groupby("bucket", observed=True).agg(
            wells=("rmse", "size"), full249_mean=("rmse_full249", "mean"),
            variant_mean=("rmse", "mean"), delta_mean=("delta", "mean"),
            improved=("delta", lambda x: int((x < 0).sum())),
            worsened=("delta", lambda x: int((x > 0).sum())),
        ).reset_index()
        bucket.to_csv(exp / variant / "bucket_diagnostics.csv", index=False)
        m = metrics(y, pred, wells)
        m.update({
            "delta_vs_full249": m["rmse"] - report["references"]["full249"]["rmse"],
            "wells_improved": int((pw.delta < 0).sum()),
            "wells_worsened": int((pw.delta > 0).sum()),
            "oof_path": str(out / "oof.npy"), "oof_sha256": sha256(out / "oof.npy"),
            "fold_results": fold_rows, "buckets": bucket.to_dict("records"),
        })
        report["variants"][variant] = m
        fold_table.extend(fold_rows)
    pd.DataFrame(fold_table).to_csv(exp / "fold_summary.csv", index=False)
    (exp / "SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
