#!/usr/bin/env python3
"""Train one strict outer fold of full249-FG2 with nested marker features."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from formcoord_standalone_geo5 import (
    DATA, FOLD_CSV, FORMATIONS, SEED, decode_markers, geology_states,
    make_classifier, marker_truth, typewell_features,
)
from full249_fg1_fold0 import BASE, FG1_FEATURES
from full249_fg234_fold0 import FormationPlaneKNN, CONSISTENCY_FEATURES, GAP_FEATURES, GAP_STATS, THICK_RESID

ROOT = Path(__file__).resolve().parents[1]
FORMCOORD = ROOT / "OOF" / "formcoord_standalone_geo5_20260726_v1"
OUT_ROOT = ROOT / "OOF" / "full249_fg2_geo5_20260726"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_context(wid: str) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    hw = pd.read_csv(DATA / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(DATA / f"{wid}__typewell.csv").sort_values("TVT").reset_index(drop=True)
    tvti = hw.TVT_input.to_numpy(float)
    missing = np.flatnonzero(~np.isfinite(tvti))
    if not len(missing) or missing[0] <= 0:
        raise ValueError(f"invalid prediction start: {wid}")
    ps = int(missing[0])
    return hw, tw, ps, float(tvti[ps - 1])


def marker_record(wid: str, fold: int, tau: np.ndarray, last_tvt: float, source: str) -> dict[str, object]:
    rec: dict[str, object] = {"well": wid, "fold": fold, "source": source, "last_tvt": last_tvt}
    for k, name in enumerate(FORMATIONS):
        rec[f"tau_{name}"] = float(tau[k])
        rec[f"tm_tau_{name}_d"] = float(tau[k] - last_tvt)
    for k in range(5):
        rec[f"tm_thick_{FORMATIONS[k]}_{FORMATIONS[k + 1]}"] = float(tau[k + 1] - tau[k])
    return rec


def build_nested_marker(outer_fold: int, threads: int, trees: int, row_stride: int, out: Path) -> pd.DataFrame:
    folds = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(folds.well_id, folds.fold))
    train_wells = [w for w in folds.well_id if int(fold_of[w]) != outer_fold]
    val_wells = [w for w in folds.well_id if int(fold_of[w]) == outer_fold]
    cache: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray, float]] = {}
    print(f"[fold{outer_fold} marker] cache train={len(train_wells)}", flush=True)
    for wid in train_wells:
        hw, tw, ps, last = load_context(wid)
        cache[wid] = (tw, typewell_features(tw, float(hw.X.iloc[ps - 1]), float(hw.Y.iloc[ps - 1])),
                      geology_states(tw), last)
    records, diag = [], []
    for inner_hold in sorted(set(range(5)) - {outer_fold}):
        fit_wells = [w for w in train_wells if int(fold_of[w]) != inner_hold]
        hold_wells = [w for w in train_wells if int(fold_of[w]) == inner_hold]
        Xtr, ytr = [], []
        for wid in fit_wells:
            X, y = cache[wid][1], cache[wid][2]
            idx = np.arange(0, len(y), row_stride)
            Xtr.append(X[idx]); ytr.append(y[idx])
        Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
        model = make_classifier(SEED + 1000 * outer_fold + 100 + inner_hold, threads)
        model.set_params(n_estimators=trees)
        print(f"[fold{outer_fold} inner{inner_hold}] fit={len(fit_wells)} rows={len(ytr):,} hold={len(hold_wells)}", flush=True)
        model.fit(Xtr, ytr)
        del Xtr, ytr
        fit_tau = np.vstack([marker_truth(cache[w][0]) for w in fit_wells])
        median_tau = np.nanmedian(fit_tau, axis=0)
        for wid in hold_wells:
            tw, X, _y, last = cache[wid]
            p0 = model.predict_proba(X)
            prob = np.full((len(X), 8), 1e-8)
            prob[:, model.classes_.astype(int)] = p0
            prob /= prob.sum(1, keepdims=True)
            fallback = median_tau + float(np.median(tw.TVT) - np.nanmedian(median_tau))
            tau = decode_markers(tw, prob, fallback)
            records.append(marker_record(wid, int(fold_of[wid]), tau, last, f"outer{outer_fold}_inner{inner_hold}"))
            truth = marker_truth(tw)
            for k, name in enumerate(FORMATIONS):
                diag.append({"well": wid, "fold": int(fold_of[wid]), "formation": name,
                             "tau_true": truth[k], "tau_pred": tau[k],
                             "abs_error": abs(tau[k] - truth[k]) if np.isfinite(truth[k]) else np.nan})
        del model
        gc.collect()

    formal = pd.read_csv(FORMCOORD / "marker_oof.csv")
    formal = formal[formal.fold.eq(outer_fold)].pivot(index="well_id", columns="formation", values="tau_pred")
    for wid in val_wells:
        _hw, _tw, _ps, last = load_context(wid)
        tau = formal.loc[wid, FORMATIONS].to_numpy(float)
        records.append(marker_record(wid, outer_fold, tau, last, f"outer{outer_fold}_formal"))
    result = pd.DataFrame(records).sort_values("well").reset_index(drop=True)
    if len(result) != len(folds) or result.well.nunique() != len(folds):
        raise RuntimeError(f"fold{outer_fold} marker coverage mismatch")
    result.to_csv(out / "nested_marker_well_features.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "nested_train_marker_diagnostics.csv", index=False)
    return result


def add_consistency(outer_fold: int, marker: pd.DataFrame, out: Path) -> pd.DataFrame:
    folds = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(folds.well_id, folds.fold))
    train_wells = sorted([w for w in folds.well_id if int(fold_of[w]) != outer_fold])
    val_wells = sorted([w for w in folds.well_id if int(fold_of[w]) == outer_fold])
    fi = FormationPlaneKNN(train_wells)
    marker = marker.set_index("well")
    rows = []
    for split, wells in (("train", train_wells), ("val", val_wells)):
        for j, wid in enumerate(wells):
            hw, _tw, ps, _last = load_context(wid)
            tau = marker.loc[wid, [f"tau_{x}" for x in FORMATIONS]].to_numpy(float)
            surf = fi.predict(hw[["X", "Y"]].iloc[:ps].to_numpy(float), self_wid=wid if split == "train" else None)
            u = hw.TVT_input.to_numpy(float)[:ps] + hw.Z.to_numpy(float)[:ps]
            b = np.nanmedian(u[:, None] - surf, axis=0)
            gap = tau - b
            rec: dict[str, object] = {"well": wid, "split": split}
            rec.update({name: float(gap[k]) for k, name in enumerate(GAP_FEATURES)})
            rec.update({"tm_surface_gap_mean": float(np.mean(gap)),
                        "tm_surface_gap_std": float(np.std(gap)),
                        "tm_surface_gap_range": float(np.ptp(gap)),
                        "tm_surface_gap_maxabs": float(np.max(np.abs(gap)))})
            thick = np.diff(tau) - np.diff(b)
            rec.update({name: float(thick[k]) for k, name in enumerate(THICK_RESID)})
            rows.append(rec)
            if (j + 1) % 150 == 0:
                print(f"[fold{outer_fold} surface] {split} {j+1}/{len(wells)}", flush=True)
    result = pd.DataFrame(rows).sort_values("well").reset_index(drop=True)
    if not np.isfinite(result[CONSISTENCY_FEATURES].to_numpy(float)).all():
        raise RuntimeError("non-finite consistency feature")
    result.to_csv(out / "consistency_well_features.csv", index=False)
    return result


def attach(frame: pd.DataFrame, marker: pd.DataFrame, consistency: pd.DataFrame) -> pd.DataFrame:
    m = marker.set_index("well")[FG1_FEATURES]
    c = consistency.set_index("well")[CONSISTENCY_FEATURES]
    wells = frame.well.astype(str)
    for name in FG1_FEATURES:
        frame[name] = wells.map(m[name]).astype(np.float32)
    for name in CONSISTENCY_FEATURES:
        frame[name] = wells.map(c[name]).astype(np.float32)
    if frame[FG1_FEATURES + CONSISTENCY_FEATURES].isna().any().any():
        raise RuntimeError("row attachment produced NaN")
    return frame


def train(outer_fold: int, marker: pd.DataFrame, consistency: pd.DataFrame, out: Path,
          threads: int, n_estimators: int, early_stopping: int) -> dict[str, object]:
    fdir = BASE / "features" / f"fold_{outer_fold}"
    print(f"[fold{outer_fold}] load full249 cache", flush=True)
    tr = attach(pd.read_parquet(fdir / "Xy_train.parquet"), marker, consistency)
    va = attach(pd.read_parquet(fdir / "Xy_val.parquet"), marker, consistency)
    base_features = json.loads((BASE / "features.json").read_text())
    features = base_features + FG1_FEATURES + CONSISTENCY_FEATURES
    xtr = tr[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    ytr = tr.target.to_numpy(np.float32)
    xva = va[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    yva = va.target.to_numpy(np.float32)
    model = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.02,
        n_estimators=n_estimators, num_leaves=127, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.0, reg_lambda=10.0, max_bin=256,
        random_state=43 + outer_fold, n_jobs=threads, verbosity=-1,
    )
    start = time.time()
    model.fit(xtr, ytr, eval_set=[(xva, yva)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(early_stopping), lgb.log_evaluation(100)])
    pred = model.predict(xva, num_iteration=model.best_iteration_).astype(np.float32)
    rmse = float(np.sqrt(np.mean((pred - yva) ** 2)))
    model.booster_.save_model(str(out / f"model_fold{outer_fold}.txt"), num_iteration=model.best_iteration_)
    shard = pd.DataFrame({"id": va.id.astype(str), "well": va.well.astype(str),
                          "target": yva, "pred": pred, "fold": outer_fold})
    shard.to_parquet(out / f"oof_fold{outer_fold}.parquet", index=False)
    np.save(out / f"oof_fold{outer_fold}.npy", pred)
    importance = pd.DataFrame({"feature": model.booster_.feature_name(),
                               "gain": model.booster_.feature_importance("gain"),
                               "split": model.booster_.feature_importance("split")})
    importance["gain_pct"] = 100 * importance.gain / importance.gain.sum()
    importance["rank_gain"] = importance.gain.rank(method="min", ascending=False).astype(int)
    importance.sort_values("gain", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    summary = {"fold": outer_fold, "rmse": rmse, "best_iteration": int(model.best_iteration_ or 0),
               "n_train": len(tr), "n_val": len(va), "n_features": len(features),
               "threads": threads, "train_runtime_seconds": time.time() - start,
               "private_safe": True}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[fold{outer_fold} result] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--marker-trees", type=int, default=450)
    ap.add_argument("--marker-row-stride", type=int, default=2)
    ap.add_argument("--n-estimators", type=int, default=8000)
    ap.add_argument("--early-stopping", type=int, default=200)
    args = ap.parse_args()
    out = args.out_root / f"fold_{args.fold}"
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    marker = build_nested_marker(args.fold, args.threads, args.marker_trees, args.marker_row_stride, out)
    consistency = add_consistency(args.fold, marker, out)
    summary = train(args.fold, marker, consistency, out, args.threads, args.n_estimators, args.early_stopping)
    summary["total_runtime_seconds"] = time.time() - start
    summary["fold_csv"] = str(FOLD_CSV)
    summary["fold_sha256"] = sha256(FOLD_CSV)
    summary["marker_protocol"] = "outer validation uses formal outer-OOF marker; outer train uses 3-fold inner-held marker"
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
