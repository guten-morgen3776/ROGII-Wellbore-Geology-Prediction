#!/usr/bin/env python3
"""Train and save the full249 + UPF-level 5fold LGB model.

The earlier UPF-level experiment measured CV but did not persist boosters. This
script reloads the cached public train19/full249 table plus the cached UPF gap6
sidecar, trains the same 5 GroupKFold models, and writes a compact asset bundle
for Kaggle inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from public_train19_lgb5fold_repro import diagnose_level_shape, lgb_params, rmse


ROOT = Path("/root/rogii")
ART_ROOT = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
DEFAULT_XY = ART_ROOT / "full_train19_cache/Xy.parquet"
DEFAULT_FEATURES = ART_ROOT / "full_train19_cache/features.json"
DEFAULT_SIDE = ART_ROOT / "upf_level_fold1_v1/upf_level_cached_gap6_features.parquet"
DEFAULT_UPF_FEATURES = ART_ROOT / "upf_level_fold1_v1/upf_level_cached_gap6_features.features.json"
DEFAULT_OUT = ART_ROOT / "upf_level_fold1_v1/full249_upf_level10_cached_gap6_saved5fold_20260712"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xy", type=Path, default=DEFAULT_XY)
    ap.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--sidecar", type=Path, default=DEFAULT_SIDE)
    ap.add_argument("--upf-features", type=Path, default=DEFAULT_UPF_FEATURES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-estimators", type=int, default=2000)
    ap.add_argument("--learning-rate", type=float, default=0.02)
    ap.add_argument("--num-leaves", type=int, default=127)
    ap.add_argument("--min-child-samples", type=int, default=80)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample-bytree", type=float, default=0.6)
    ap.add_argument("--reg-lambda", type=float, default=10.0)
    ap.add_argument("--reg-alpha", type=float, default=1.0)
    ap.add_argument("--max-bin", type=int, default=256)
    ap.add_argument("--early-stopping", type=int, default=200)
    ap.add_argument("--log-period", type=int, default=200)
    ap.add_argument("--lgb-jobs", type=int, default=96)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_features = json.loads(Path(args.features).read_text(encoding="utf-8"))
    upf_features = json.loads(Path(args.upf_features).read_text(encoding="utf-8"))
    cols = sorted(set(["well", "id", "target"] + base_features))
    print(f"[load] Xy columns={len(cols)} from {args.xy}", flush=True)
    df = pd.read_parquet(args.xy, columns=cols)
    print(f"[load] Xy={df.shape} elapsed={time.time()-t0:.1f}s", flush=True)
    side = pd.read_parquet(args.sidecar, columns=upf_features)
    print(f"[load] sidecar={side.shape} elapsed={time.time()-t0:.1f}s", flush=True)
    if len(side) != len(df):
        raise RuntimeError(f"sidecar rows {len(side)} != Xy rows {len(df)}")

    work = pd.concat([df.reset_index(drop=True), side.reset_index(drop=True)], axis=1)
    features = base_features + upf_features
    x = work[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    y = work["target"].to_numpy(np.float32)
    groups = work["well"].astype(str).to_numpy()
    print(
        f"[train] rows={len(work)} wells={pd.Series(groups).nunique()} features={len(features)} "
        f"lgb_jobs={args.lgb_jobs}",
        flush=True,
    )

    oof = np.full(len(work), np.nan, dtype=np.float32)
    rows: list[dict[str, object]] = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=int(args.n_splits)).split(x, y, groups), 1):
        import lightgbm as lgb

        print(
            f"[fold {fold}] train_rows={len(tr)} val_rows={len(va)} "
            f"train_wells={pd.Series(groups[tr]).nunique()} val_wells={pd.Series(groups[va]).nunique()}",
            flush=True,
        )
        model = lgb.LGBMRegressor(**lgb_params(int(args.seed) + fold, args))
        tf = time.time()
        model.fit(
            x.iloc[tr],
            y[tr],
            eval_set=[(x.iloc[va], y[va])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(int(args.early_stopping)), lgb.log_evaluation(int(args.log_period))],
        )
        pred = model.predict(x.iloc[va], num_iteration=model.best_iteration_).astype(np.float32)
        oof[va] = pred
        model_path = out_dir / f"model_fold{fold}.txt"
        model.booster_.save_model(str(model_path), num_iteration=model.best_iteration_)
        diag = diagnose_level_shape(work.iloc[va], pred, y[va])
        row = {
            "fold": int(fold),
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "n_features": int(len(features)),
            "best_iteration": int(model.best_iteration_ or 0),
            "rmse": rmse(y[va], pred),
            **diag,
            "elapsed_sec": float(time.time() - tf),
            "model_path": str(model_path),
        }
        rows.append(row)
        print(pd.DataFrame([row]).to_string(index=False), flush=True)

    summary = pd.DataFrame(rows)
    total = {
        "fold": 0,
        "n_train": int(len(work) * (int(args.n_splits) - 1)),
        "n_val": int(len(work)),
        "n_features": int(len(features)),
        "best_iteration": 0,
        "rmse": rmse(y, oof),
        **diagnose_level_shape(work, oof, y),
        "elapsed_sec": float(time.time() - t0),
        "model_path": "weighted_aggregate",
    }
    summary = pd.concat([summary, pd.DataFrame([total])], ignore_index=True)
    summary.to_csv(out_dir / "summary_5fold.csv", index=False)
    np.save(out_dir / "oof.npy", oof)
    (out_dir / "feature_columns.json").write_text(json.dumps(features, indent=2) + "\n", encoding="utf-8")
    (out_dir / "base_feature_columns.json").write_text(json.dumps(base_features, indent=2) + "\n", encoding="utf-8")
    (out_dir / "upf_features.json").write_text(json.dumps(upf_features, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "recipe": "full249_plus_upf_level10_cached_gap6_lgb5fold",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cv_rmse": float(total["rmse"]),
        "cv_level_resid": float(total["level_resid"]),
        "cv_swing_resid": float(total["swing_resid"]),
        "n_features": int(len(features)),
        "base_features": int(len(base_features)),
        "upf_features": upf_features,
        "source_xy": str(args.xy),
        "source_sidecar": str(args.sidecar),
        "lgb_args": vars(args),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print("\n=== summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"[done] out_dir={out_dir} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
