#!/usr/bin/env python3
"""Merge strict full249-FG2 fold shards into canonical geo5 OOF order."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "OOF" / "full249_fg2_geo5_20260726"
BASE = ROOT / "OOF" / "full249_geo5fold_20260723_094041"
FOLD0 = ROOT / "OOF" / "full249_fg234_fold0_geo5_20260726" / "FG2"
XY = ROOT / "cv" / "artifacts" / "public_train19_lgb5fold_20260709" / "full_train19_cache" / "Xy.parquet"
FOLD_CSV = ROOT / "OOF" / "geo_kmeans_5fold.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    shards = []
    fold_rows = []
    for fold in range(5):
        p = FOLD0 / "oof_fold0.parquet" if fold == 0 else EXP / f"fold_{fold}" / f"oof_fold{fold}.parquet"
        d = pd.read_parquet(p, columns=["id", "well", "target", "pred"])
        d["fold"] = fold
        rmse = float(np.sqrt(np.mean((d.pred - d.target) ** 2)))
        fold_rows.append({"fold": fold, "n": len(d), "rmse_fg2": rmse})
        shards.append(d)
    pred = pd.concat(shards, ignore_index=True)
    if pred.id.duplicated().any():
        raise RuntimeError("duplicate OOF id")
    ref = pd.read_parquet(XY, columns=["id", "well", "target"])
    merged = ref.merge(pred[["id", "pred", "fold"]], on="id", how="left", validate="one_to_one", sort=False)
    if merged.pred.isna().any() or len(merged) != len(ref):
        raise RuntimeError("incomplete canonical OOF merge")
    base_pred = np.load(BASE / "oof" / "oof.npy").astype(float)
    if len(base_pred) != len(merged):
        raise RuntimeError("baseline OOF length mismatch")
    merged["pred_full249"] = base_pred
    for row in fold_rows:
        mask = merged.fold.eq(row["fold"])
        row["rmse_full249"] = float(np.sqrt(np.mean((merged.loc[mask, "pred_full249"] - merged.loc[mask, "target"]) ** 2)))
        row["delta"] = row["rmse_fg2"] - row["rmse_full249"]
    fold_summary = pd.DataFrame(fold_rows)
    fold_summary.to_csv(EXP / "fold_summary.csv", index=False)

    err = merged.pred - merged.target
    err0 = merged.pred_full249 - merged.target
    overall = float(np.sqrt(np.mean(err * err)))
    overall0 = float(np.sqrt(np.mean(err0 * err0)))
    perwell = merged.groupby("well").apply(
        lambda g: pd.Series({
            "n": len(g),
            "rmse_full249": float(np.sqrt(np.mean((g.pred_full249 - g.target) ** 2))),
            "rmse_fg2": float(np.sqrt(np.mean((g.pred - g.target) ** 2))),
        }), include_groups=False,
    ).reset_index()
    perwell["delta"] = perwell.rmse_fg2 - perwell.rmse_full249
    perwell["bucket"] = pd.cut(perwell.rmse_full249, [-np.inf, 6, 10, np.inf], labels=["good<=6", "medium6-10", "hard>10"])
    perwell.to_csv(EXP / "per_well_metrics.csv", index=False)
    bucket = perwell.groupby("bucket", observed=True).agg(
        wells=("well", "nunique"), full249_mean=("rmse_full249", "mean"),
        fg2_mean=("rmse_fg2", "mean"), delta_mean=("delta", "mean"),
        improved=("delta", lambda x: int((x < 0).sum())),
        worsened=("delta", lambda x: int((x > 0).sum())),
    ).reset_index()
    bucket.to_csv(EXP / "bucket_diagnostics.csv", index=False)
    out_dir = EXP / "oof"
    out_dir.mkdir(exist_ok=True)
    np.save(out_dir / "oof.npy", merged.pred.to_numpy(np.float32))
    merged[["id", "well", "target", "pred", "fold"]].to_parquet(out_dir / "oof.parquet", index=False)
    summary = {
        "experiment": "full249-FG2 strict nested geo5",
        "overall_rmse": overall,
        "baseline_full249_rmse": overall0,
        "delta": overall - overall0,
        "mean_per_well_rmse": float(perwell.rmse_fg2.mean()),
        "baseline_mean_per_well_rmse": float(perwell.rmse_full249.mean()),
        "mean_per_well_delta": float(perwell.rmse_fg2.mean() - perwell.rmse_full249.mean()),
        "wells_improved": int((perwell.delta < 0).sum()),
        "wells_worsened": int((perwell.delta > 0).sum()),
        "improved_ge_0p5": int((perwell.delta <= -0.5).sum()),
        "worsened_ge_0p5": int((perwell.delta >= 0.5).sum()),
        "folds_improved": int((fold_summary.delta < 0).sum()),
        "folds_worsened": int((fold_summary.delta > 0).sum()),
        "fold_csv": str(FOLD_CSV),
        "fold_sha256": sha256(FOLD_CSV),
        "private_safe": True,
        "fold0_source": str(FOLD0),
        "fold1_4_source": str(EXP),
        "fold_results": fold_rows,
    }
    (EXP / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\nfolds:\n" + fold_summary.to_string(index=False))
    print("\nbuckets:\n" + bucket.to_string(index=False))


if __name__ == "__main__":
    main()
