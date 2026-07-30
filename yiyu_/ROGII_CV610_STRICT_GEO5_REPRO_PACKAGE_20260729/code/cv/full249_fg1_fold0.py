#!/usr/bin/env python3
"""Fold0 ablation: full249 + 11 nested-OOF TopMarker features (FG1)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from formcoord_standalone_geo5 import (
    DATA,
    FOLD_CSV,
    FORMATIONS,
    SEED,
    decode_markers,
    geology_states,
    make_classifier,
    marker_truth,
    typewell_features,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "OOF" / "full249_geo5fold_20260723_094041"
FORMCOORD = ROOT / "OOF" / "formcoord_standalone_geo5_20260726_v1"
OUT_DEFAULT = ROOT / "OOF" / "full249_fg1_fold0_geo5_20260726"
OUTER_FOLD = 0
FG1_FEATURES = [f"tm_tau_{name}_d" for name in FORMATIONS] + [
    f"tm_thick_{FORMATIONS[k]}_{FORMATIONS[k + 1]}" for k in range(5)
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ps_context(wid: str) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    hw = pd.read_csv(DATA / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(DATA / f"{wid}__typewell.csv").sort_values("TVT").reset_index(drop=True)
    tvti = hw.TVT_input.to_numpy(float)
    idx = np.flatnonzero(~np.isfinite(tvti))
    if not len(idx) or idx[0] <= 0:
        raise ValueError(f"invalid prediction start: {wid}")
    ps = int(idx[0])
    return hw, tw, ps, float(tvti[ps - 1])


def tau_to_record(wid: str, fold: int, tau: np.ndarray, last_tvt: float, source: str) -> dict[str, object]:
    rec: dict[str, object] = {"well": wid, "fold": fold, "source": source, "last_tvt": last_tvt}
    for k, name in enumerate(FORMATIONS):
        rec[f"tau_{name}"] = float(tau[k])
        rec[f"tm_tau_{name}_d"] = float(tau[k] - last_tvt)
    for k in range(5):
        rec[f"tm_thick_{FORMATIONS[k]}_{FORMATIONS[k + 1]}"] = float(tau[k + 1] - tau[k])
    return rec


def build_nested_markers(*, threads: int, trees: int, row_stride: int, out: Path) -> pd.DataFrame:
    fold_df = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(fold_df.well_id, fold_df.fold))
    outer_train = [w for w in fold_df.well_id if int(fold_of[w]) != OUTER_FOLD]
    outer_val = [w for w in fold_df.well_id if int(fold_of[w]) == OUTER_FOLD]
    cache: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray, float]] = {}
    print(f"[marker] cache outer-train wells={len(outer_train)}", flush=True)
    for wid in outer_train:
        hw, tw, ps, last_tvt = ps_context(wid)
        X = typewell_features(tw, float(hw.X.iloc[ps - 1]), float(hw.Y.iloc[ps - 1]))
        cache[wid] = (tw, X, geology_states(tw), last_tvt)

    records: list[dict[str, object]] = []
    marker_diag: list[dict[str, object]] = []
    for inner_hold in (1, 2, 3, 4):
        fit_wells = [w for w in outer_train if int(fold_of[w]) != inner_hold]
        hold_wells = [w for w in outer_train if int(fold_of[w]) == inner_hold]
        Xtr, ytr = [], []
        for wid in fit_wells:
            X, y = cache[wid][1], cache[wid][2]
            idx = np.arange(0, len(y), row_stride)
            Xtr.append(X[idx]); ytr.append(y[idx])
        Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
        clf = make_classifier(SEED + 100 + inner_hold, threads)
        clf.set_params(n_estimators=trees)
        print(f"[marker inner{inner_hold}] fit_wells={len(fit_wells)} rows={len(ytr):,} hold={len(hold_wells)}", flush=True)
        clf.fit(Xtr, ytr)
        del Xtr, ytr
        tr_tau = np.vstack([marker_truth(cache[w][0]) for w in fit_wells])
        median_tau = np.nanmedian(tr_tau, axis=0)
        for wid in hold_wells:
            tw, X, _y, last_tvt = cache[wid]
            p0 = clf.predict_proba(X)
            prob = np.full((len(X), 8), 1e-8)
            prob[:, clf.classes_.astype(int)] = p0
            prob /= prob.sum(1, keepdims=True)
            fallback = median_tau + float(np.median(tw.TVT) - np.nanmedian(median_tau))
            tau = decode_markers(tw, prob, fallback)
            records.append(tau_to_record(wid, int(fold_of[wid]), tau, last_tvt, f"inner_hold{inner_hold}"))
            truth = marker_truth(tw)
            for k, name in enumerate(FORMATIONS):
                marker_diag.append({"well": wid, "fold": int(fold_of[wid]), "formation": name,
                                    "tau_true": truth[k], "tau_pred": tau[k],
                                    "abs_error": abs(tau[k] - truth[k]) if np.isfinite(truth[k]) else np.nan})
        del clf
        gc.collect()

    # Fold0 validation markers come from the already completed formal model
    # trained only on folds1-4.
    formal = pd.read_csv(FORMCOORD / "marker_oof.csv")
    formal = formal[formal.fold.eq(OUTER_FOLD)].pivot(index="well_id", columns="formation", values="tau_pred")
    for wid in outer_val:
        _hw, _tw, _ps, last_tvt = ps_context(wid)
        tau = formal.loc[wid, FORMATIONS].to_numpy(float)
        records.append(tau_to_record(wid, OUTER_FOLD, tau, last_tvt, "outer_train_folds1_4"))

    result = pd.DataFrame(records).sort_values("well").reset_index(drop=True)
    if len(result) != len(fold_df) or result.well.nunique() != len(fold_df):
        raise RuntimeError(f"marker coverage mismatch rows={len(result)} unique={result.well.nunique()}")
    if not np.isfinite(result[FG1_FEATURES].to_numpy(float)).all():
        raise RuntimeError("non-finite FG1 marker feature")
    result.to_csv(out / "nested_marker_well_features.csv", index=False)
    pd.DataFrame(marker_diag).to_csv(out / "nested_train_marker_diagnostics.csv", index=False)
    return result


def add_fg1(frame: pd.DataFrame, well_feat: pd.DataFrame) -> pd.DataFrame:
    lookup = well_feat.set_index("well")[FG1_FEATURES]
    wells = frame["well"].astype(str)
    for name in FG1_FEATURES:
        frame[name] = wells.map(lookup[name]).astype(np.float32)
    if frame[FG1_FEATURES].isna().any().any():
        raise RuntimeError("FG1 row alignment produced NaN")
    return frame


def per_well_metrics(val: pd.DataFrame, pred: np.ndarray, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cur = pd.DataFrame({"id": val.id.astype(str), "well": val.well.astype(str),
                        "target": val.target.to_numpy(float), "pred_fg1": pred})
    cur = cur.merge(base[["id", "pred"]].rename(columns={"pred": "pred_full249"}), on="id", validate="one_to_one")
    rows = []
    for wid, g in cur.groupby("well"):
        e0 = g.pred_full249 - g.target
        e1 = g.pred_fg1 - g.target
        rows.append({"well": wid, "n": len(g),
                     "rmse_full249": float(np.sqrt(np.mean(e0 * e0))),
                     "rmse_fg1": float(np.sqrt(np.mean(e1 * e1)))})
    pw = pd.DataFrame(rows)
    pw["delta"] = pw.rmse_fg1 - pw.rmse_full249
    pw["bucket"] = pd.cut(pw.rmse_full249, [-np.inf, 6, 10, np.inf], labels=["good<=6", "medium6-10", "hard>10"])
    bucket = pw.groupby("bucket", observed=True).agg(
        wells=("well", "nunique"), full249_mean=("rmse_full249", "mean"),
        fg1_mean=("rmse_fg1", "mean"), delta_mean=("delta", "mean"),
        improved=("delta", lambda x: int((x < 0).sum())),
    ).reset_index()
    return cur, pw.merge(bucket[["bucket", "wells"]], on="bucket", how="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--marker-trees", type=int, default=450)
    ap.add_argument("--marker-row-stride", type=int, default=2)
    ap.add_argument("--n-estimators", type=int, default=8000)
    ap.add_argument("--early-stopping", type=int, default=200)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    marker = build_nested_markers(threads=args.threads, trees=args.marker_trees,
                                  row_stride=args.marker_row_stride, out=args.out)
    print(f"[frame] read full249 fold0 cache elapsed={time.time()-t0:.1f}s", flush=True)
    fdir = BASE / "features" / "fold_0"
    train = pd.read_parquet(fdir / "Xy_train.parquet")
    val = pd.read_parquet(fdir / "Xy_val.parquet")
    train = add_fg1(train, marker)
    val = add_fg1(val, marker)
    base_features = json.loads((BASE / "features.json").read_text())
    features = base_features + FG1_FEATURES
    (args.out / "features.json").write_text(json.dumps(features, indent=2) + "\n")
    print(f"[train] rows={len(train):,} val={len(val):,} features={len(features)} threads={args.threads}", flush=True)
    xtr = train[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    ytr = train.target.to_numpy(np.float32)
    xva = val[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    yva = val.target.to_numpy(np.float32)
    model = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.02,
        n_estimators=args.n_estimators, num_leaves=127, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.0, reg_lambda=10.0, max_bin=256,
        random_state=43, n_jobs=args.threads, verbosity=-1,
    )
    model.fit(xtr, ytr, eval_set=[(xva, yva)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(args.early_stopping), lgb.log_evaluation(100)])
    pred = model.predict(xva, num_iteration=model.best_iteration_).astype(np.float32)
    rmse = float(np.sqrt(np.mean((pred - yva) ** 2)))
    model.booster_.save_model(str(args.out / "model_fold0.txt"), num_iteration=model.best_iteration_)
    base = pd.read_parquet(BASE / "oof" / "oof_fold0.parquet")
    aligned, pw = per_well_metrics(val, pred, base)
    aligned.to_parquet(args.out / "oof_fold0.parquet", index=False)
    np.save(args.out / "oof_fold0.npy", pred)
    pw.to_csv(args.out / "per_well_metrics.csv", index=False)
    buckets = pw.groupby("bucket", observed=True).agg(
        wells=("well", "nunique"), full249_mean=("rmse_full249", "mean"),
        fg1_mean=("rmse_fg1", "mean"), delta_mean=("delta", "mean"),
        improved=("delta", lambda x: int((x < 0).sum())),
    ).reset_index()
    buckets.to_csv(args.out / "bucket_diagnostics.csv", index=False)
    summary = {
        "experiment": "FG1 full249 + nested TopMarker-6 coordinates/thickness fold0",
        "fold": 0, "rmse": rmse, "baseline_full249_rmse": 8.981633186340332,
        "delta": rmse - 8.981633186340332,
        "best_iteration": int(model.best_iteration_ or 0),
        "n_train": len(train), "n_val": len(val), "n_features": len(features),
        "new_features": FG1_FEATURES, "threads": args.threads,
        "fold_csv": str(FOLD_CSV), "fold_sha256": sha256(FOLD_CSV),
        "base_exp": str(BASE), "base_feature_sha256": sha256(BASE / "features.json"),
        "marker_protocol": "outer0 train rows use inner-held folds1-4; val fold0 uses marker trained folds1-4",
        "private_safe": True, "runtime_seconds": time.time() - t0,
        "wells_improved": int((pw.delta < 0).sum()),
        "wells_worse": int((pw.delta > 0).sum()),
    }
    (args.out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[result] " + json.dumps(summary, indent=2), flush=True)
    print("[buckets]\n" + buckets.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
