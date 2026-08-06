#!/usr/bin/env python3
"""Train one geo5 fold of full249+FG2+UPF and optional nested A2."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from full249_fg1_fold0 import BASE, FG1_FEATURES
from full249_fg234_fold0 import CONSISTENCY_FEATURES

ROOT = Path(__file__).resolve().parents[1]
XY = ROOT / "cv" / "artifacts" / "public_train19_lgb5fold_20260709" / "full_train19_cache" / "Xy.parquet"
UPF_ROOT = ROOT / "cv" / "artifacts" / "public_train19_lgb5fold_20260709" / "upf_level_fold1_v1"
UPF_PATH = UPF_ROOT / "upf_level_cached_gap6_features.parquet"
UPF_NAMES_PATH = UPF_ROOT / "upf_level_cached_gap6_features.features.json"
A2_ROOT = ROOT / "OOF" / "full249_whs_a2_nested_geo5_20260724"
OUT_DEFAULT = ROOT / "OOF" / "full249_fg2_upf_a2_geo5_20260726"
FG2_ROOT = ROOT / "OOF" / "full249_fg2_geo5_20260726"
FG2_FOLD0_MARKER = ROOT / "OOF" / "full249_fg1_fold0_geo5_20260726" / "nested_marker_well_features.csv"
FG2_FOLD0_CONS = ROOT / "OOF" / "full249_fg234_fold0_geo5_20260726" / "consistency_well_features.csv"


def fg2_well_features(fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if fold == 0:
        marker_path, cons_path = FG2_FOLD0_MARKER, FG2_FOLD0_CONS
    else:
        marker_path = FG2_ROOT / f"fold_{fold}" / "nested_marker_well_features.csv"
        cons_path = FG2_ROOT / f"fold_{fold}" / "consistency_well_features.csv"
    marker = pd.read_csv(marker_path, dtype={"well": str})
    cons = pd.read_csv(cons_path, dtype={"well": str})
    return marker, cons


def attach_well_features(frame: pd.DataFrame, marker: pd.DataFrame, cons: pd.DataFrame) -> pd.DataFrame:
    m = marker.set_index("well")[FG1_FEATURES]
    c = cons.set_index("well")[CONSISTENCY_FEATURES]
    wells = frame.well.astype(str)
    for name in FG1_FEATURES:
        frame[name] = wells.map(m[name]).astype(np.float32)
    for name in CONSISTENCY_FEATURES:
        frame[name] = wells.map(c[name]).astype(np.float32)
    if frame[FG1_FEATURES + CONSISTENCY_FEATURES].isna().any().any():
        raise RuntimeError("FG2 feature attachment produced NaN")
    return frame


def attach_row_assets(frame: pd.DataFrame, positions: pd.Series, upf: pd.DataFrame,
                      upf_names: list[str], a2: np.ndarray | None, a2_names: list[str]) -> pd.DataFrame:
    pos = positions.reindex(frame.id.astype(str)).to_numpy()
    if np.any(pd.isna(pos)):
        raise RuntimeError("canonical id position missing")
    pos = pos.astype(np.int64)
    for name in upf_names:
        frame[name] = upf[name].to_numpy(np.float32)[pos]
    if a2 is not None:
        block = np.asarray(a2[pos], dtype=np.float32)
        for j, name in enumerate(a2_names):
            frame[name] = block[:, j]
    return frame


def train_variant(name: str, fold: int, train: pd.DataFrame, val: pd.DataFrame,
                  features: list[str], out_root: Path, threads: int,
                  n_estimators: int, early_stopping: int,
                  oof_status: str = "QUARANTINED: cached UPF10 not rebuilt outer5xinner4") -> dict[str, object]:
    out = out_root / f"fold_{fold}" / name
    out.mkdir(parents=True, exist_ok=False)
    print(f"[fold{fold} {name}] train={len(train):,} val={len(val):,} features={len(features)} threads={threads}", flush=True)
    xtr = train[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    ytr = train.target.to_numpy(np.float32)
    xva = val[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    yva = val.target.to_numpy(np.float32)
    model = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.02,
        n_estimators=n_estimators, num_leaves=127, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.0, reg_lambda=10.0, max_bin=256,
        random_state=43 + fold, n_jobs=threads, verbosity=-1,
    )
    t0 = time.time()
    model.fit(xtr, ytr, eval_set=[(xva, yva)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(early_stopping), lgb.log_evaluation(100)])
    pred = model.predict(xva, num_iteration=model.best_iteration_).astype(np.float32)
    rmse = float(np.sqrt(np.mean((pred - yva) ** 2)))
    model.booster_.save_model(str(out / f"model_fold{fold}.txt"), num_iteration=model.best_iteration_)
    pd.DataFrame({"id": val.id.astype(str), "well": val.well.astype(str),
                  "target": yva, "pred": pred, "fold": fold}).to_parquet(out / f"oof_fold{fold}.parquet", index=False)
    np.save(out / f"oof_fold{fold}.npy", pred)
    importance = pd.DataFrame({"feature": model.booster_.feature_name(),
                               "gain": model.booster_.feature_importance("gain"),
                               "split": model.booster_.feature_importance("split")})
    importance["gain_pct"] = 100 * importance.gain / importance.gain.sum()
    importance["rank_gain"] = importance.gain.rank(method="min", ascending=False).astype(int)
    importance.sort_values("gain", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    summary = {"variant": name, "fold": fold, "rmse": rmse,
               "best_iteration": int(model.best_iteration_ or 0),
               "n_train": len(train), "n_val": len(val), "n_features": len(features),
               "threads": threads, "runtime_seconds": time.time() - t0,
               "private_safe_feature_semantics": True,
               "oof_status": oof_status}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[fold{fold} {name} result] {json.dumps(summary, indent=2)}", flush=True)
    del xtr, xva, model, pred
    gc.collect()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out-root", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--threads", type=int, default=25)
    ap.add_argument("--n-estimators", type=int, default=8000)
    ap.add_argument("--early-stopping", type=int, default=200)
    args = ap.parse_args()
    fold_out = args.out_root / f"fold_{args.fold}"
    fold_out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    base_names = json.loads((BASE / "features.json").read_text())
    upf_names = json.loads(UPF_NAMES_PATH.read_text())
    a2_names = json.loads((A2_ROOT / "a2_features.json").read_text())
    if len(base_names) != 249 or len(upf_names) != 10 or len(a2_names) != 49:
        raise RuntimeError("feature count mismatch")
    marker, cons = fg2_well_features(args.fold)
    fdir = BASE / "features" / f"fold_{args.fold}"
    tr = attach_well_features(pd.read_parquet(fdir / "Xy_train.parquet"), marker, cons)
    va = attach_well_features(pd.read_parquet(fdir / "Xy_val.parquet"), marker, cons)
    xy_ids = pd.read_parquet(XY, columns=["id"]).id.astype(str)
    positions = pd.Series(np.arange(len(xy_ids), dtype=np.int64), index=xy_ids.to_numpy())
    upf = pd.read_parquet(UPF_PATH, columns=upf_names)
    if len(upf) != len(xy_ids):
        raise RuntimeError("UPF/canonical row count mismatch")
    tr = attach_row_assets(tr, positions, upf, upf_names, None, a2_names)
    va = attach_row_assets(va, positions, upf, upf_names, None, a2_names)
    fg2_names = FG1_FEATURES + CONSISTENCY_FEATURES
    features_upf = base_names + fg2_names + upf_names
    summaries = [train_variant("FG2_UPF", args.fold, tr, va, features_upf,
                               args.out_root, args.threads, args.n_estimators, args.early_stopping)]

    a2 = np.load(A2_ROOT / "sidecars" / f"a2_sidecar_outer{args.fold}.npy", mmap_mode="r")
    tr = attach_row_assets(tr, positions, upf, upf_names, a2, a2_names)
    va = attach_row_assets(va, positions, upf, upf_names, a2, a2_names)
    features_a2 = features_upf + a2_names
    summaries.append(train_variant("FG2_UPF_A2", args.fold, tr, va, features_a2,
                                   args.out_root, args.threads, args.n_estimators, args.early_stopping))
    protocol = {
        "fold": args.fold,
        "definitions": {"FG2_UPF": "base249+FG2_26+cached_UPF10=285",
                        "FG2_UPF_A2": "FG2_UPF+nested_A2_49=334"},
        "upf_source": str(UPF_PATH),
        "upf_status": "QUARANTINED: cached UPF10 not outer5xinner4 rebuilt",
        "a2_source": str(A2_ROOT / "sidecars" / f"a2_sidecar_outer{args.fold}.npy"),
        "a2_status": "nested outer5xinner4",
        "threads": args.threads,
        "total_runtime_seconds": time.time() - t0,
        "results": summaries,
    }
    (fold_out / "SUMMARY.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
