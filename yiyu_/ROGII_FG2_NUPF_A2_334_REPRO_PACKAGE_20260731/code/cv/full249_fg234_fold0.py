#!/usr/bin/env python3
"""Fold0 FG2/FG3/FG4 ablations above nested TopMarker FG1."""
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
from scipy.spatial import cKDTree

from formcoord_standalone_geo5 import DATA, FOLD_CSV, FORMATIONS, formcoord, ordered_surfaces, robust_joint
from full249_fg1_fold0 import BASE, FG1_FEATURES

ROOT = Path(__file__).resolve().parents[1]
FG1_ROOT = ROOT / "OOF" / "full249_fg1_fold0_geo5_20260726"
OUT_DEFAULT = ROOT / "OOF" / "full249_fg234_fold0_geo5_20260726"

GAP_FEATURES = [f"tm_surface_gap_{name}" for name in FORMATIONS]
GAP_STATS = ["tm_surface_gap_mean", "tm_surface_gap_std", "tm_surface_gap_range", "tm_surface_gap_maxabs"]
THICK_RESID = [f"tm_surface_thick_resid_{FORMATIONS[k]}_{FORMATIONS[k + 1]}" for k in range(5)]
CONSISTENCY_FEATURES = GAP_FEATURES + GAP_STATS + THICK_RESID
FORMCOORD_FEATURES = [
    "fg_formcoord_c1_d",
    "fg_formcoord_minus_tvtF_ANCC",
    "fg_formcoord_minus_form_mean",
    "fg_interval_id",
    "fg_within_layer_coord",
    "fg_dist_upper",
    "fg_dist_lower",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FormationPlaneKNN:
    """Exact full249 local-plane semantics with train-well self exclusion."""

    def __init__(self, well_ids: list[str], k: int = 10):
        rows = []
        for wid in well_ids:
            df = pd.read_csv(DATA / f"{wid}__horizontal_well.csv", usecols=["X", "Y"] + FORMATIONS).dropna()
            if df.empty:
                continue
            rows.append([wid, float(df.X.median()), float(df.Y.median())]
                        + [float(df[c].median()) for c in FORMATIONS])
        self.wids = np.asarray([r[0] for r in rows])
        self.wmap = {w: i for i, w in enumerate(self.wids)}
        self.xy = np.asarray([r[1:3] for r in rows], float)
        self.f = np.asarray([r[3:] for r in rows], float)
        self.scale = np.where(self.xy.std(0) < 1e-3, 1.0, self.xy.std(0))
        self.tree = cKDTree(self.xy / self.scale)
        self.k = k

    def predict(self, qxy: np.ndarray, self_wid: str | None = None) -> np.ndarray:
        qxy = np.atleast_2d(qxy).astype(float)
        nf = min(self.k + 5, len(self.xy))
        dist, idx = self.tree.query(qxy / self.scale, k=nf, workers=-1)
        dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
        if self_wid in self.wmap:
            dist = np.where(idx == self.wmap[self_wid], np.inf, dist)
        order = np.argpartition(dist, min(self.k - 1, nf - 1), axis=1)[:, : self.k]
        d = np.take_along_axis(dist, order, axis=1)
        ii = np.take_along_axis(idx, order, axis=1)
        valid = np.isfinite(d)
        w = np.where(valid, 1.0 / (d + 1e-3), 0.0)
        xn, yn, fn = self.xy[ii, 0], self.xy[ii, 1], self.f[ii]
        A = np.zeros((len(qxy), 3, 3), float)
        A[:, 0, 0] = (w * xn * xn).sum(1)
        A[:, 0, 1] = A[:, 1, 0] = (w * xn * yn).sum(1)
        A[:, 0, 2] = A[:, 2, 0] = (w * xn).sum(1)
        A[:, 1, 1] = (w * yn * yn).sum(1)
        A[:, 1, 2] = A[:, 2, 1] = (w * yn).sum(1)
        A[:, 2, 2] = w.sum(1)
        A += np.eye(3)[None] * 1e-9
        rhs = np.stack([
            (w[:, :, None] * xn[:, :, None] * fn).sum(1),
            (w[:, :, None] * yn[:, :, None] * fn).sum(1),
            (w[:, :, None] * fn).sum(1),
        ], axis=1)
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.stack([np.linalg.pinv(A[i], rcond=1e-10) @ rhs[i] for i in range(len(A))])
        return qxy[:, 0, None] * coef[:, 0] + qxy[:, 1, None] * coef[:, 1] + coef[:, 2]


def first_missing(x: np.ndarray) -> int:
    idx = np.flatnonzero(~np.isfinite(x))
    if not len(idx) or idx[0] <= 0:
        raise ValueError("invalid hidden tail")
    return int(idx[0])


def row_features(hw: pd.DataFrame, surf: np.ndarray, tau: np.ndarray) -> tuple[dict[str, float], pd.DataFrame]:
    tvti = hw.TVT_input.to_numpy(float)
    ps = first_missing(tvti)
    z = hw.Z.to_numpy(float)
    u = tvti[:ps] + z[:ps]
    b = np.nanmedian(u[:, None] - surf[:ps], axis=0)
    gap = tau - b
    const: dict[str, float] = {name: float(gap[k]) for k, name in enumerate(GAP_FEATURES)}
    const.update({
        "tm_surface_gap_mean": float(np.mean(gap)),
        "tm_surface_gap_std": float(np.std(gap)),
        "tm_surface_gap_range": float(np.ptp(gap)),
        "tm_surface_gap_maxabs": float(np.max(np.abs(gap))),
    })
    thick_resid = np.diff(tau) - np.diff(b)
    const.update({name: float(thick_resid[k]) for k, name in enumerate(THICK_RESID)})

    e = u[:, None] - tau[None] - surf[:ps]
    s = (hw.MD.to_numpy(float)[:ps] - float(hw.MD.iloc[ps - 1])) / 1000.0
    c0, _cs, _delta = robust_joint(e, s, "c1")
    sf = ordered_surfaces(surf + c0)
    pred_all = formcoord(z, sf, tau)
    replay = tvti[max(0, ps - 50):ps] - pred_all[max(0, ps - 50):ps]
    shift = float(np.nanmedian(replay)) if np.isfinite(replay).any() else 0.0
    pred = pred_all[ps:] + np.clip(shift, -30.0, 30.0)
    count = (z[ps:, None] < sf[ps:]).sum(1)
    layer = np.clip(count - 1, 0, 4)
    rr = np.arange(len(layer))
    upper = sf[ps:][rr, layer]
    lower = sf[ps:][rr, layer + 1]
    within = np.clip((z[ps:] - upper) / np.minimum(lower - upper, -1.0), -1.0, 2.0)
    last_tvt = float(tvti[ps - 1])
    rows = pd.DataFrame({
        "id": [f"{str(hw.attrs['well_id'])}_{i}" for i in range(ps, len(hw))],
        "fg_formcoord_c1_d": pred - last_tvt,
        "fg_interval_id": layer.astype(float),
        "fg_within_layer_coord": within,
        "fg_dist_upper": z[ps:] - upper,
        "fg_dist_lower": z[ps:] - lower,
    })
    return const, rows


def build_feature_cache(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_df = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_of = dict(zip(fold_df.well_id, fold_df.fold))
    train_wells = sorted([w for w in fold_df.well_id if int(fold_of[w]) != 0])
    val_wells = sorted([w for w in fold_df.well_id if int(fold_of[w]) == 0])
    marker = pd.read_csv(FG1_ROOT / "nested_marker_well_features.csv", dtype={"well": str}).set_index("well")
    fi = FormationPlaneKNN(train_wells)
    constants = []
    row_parts = {"train": [], "val": []}
    for split, wells in (("train", train_wells), ("val", val_wells)):
        for j, wid in enumerate(wells):
            hw = pd.read_csv(DATA / f"{wid}__horizontal_well.csv")
            hw.attrs["well_id"] = wid
            tau = marker.loc[wid, [f"tau_{x}" for x in FORMATIONS]].to_numpy(float)
            surf = fi.predict(hw[["X", "Y"]].to_numpy(float), self_wid=wid if split == "train" else None)
            const, rows = row_features(hw, surf, tau)
            const.update({"well": wid, "split": split})
            constants.append(const)
            row_parts[split].append(rows)
            if (j + 1) % 100 == 0:
                print(f"[surface] {split} {j+1}/{len(wells)}", flush=True)
    const_df = pd.DataFrame(constants)
    const_df.to_csv(out / "consistency_well_features.csv", index=False)
    result = {}
    for split in ("train", "val"):
        row = pd.concat(row_parts[split], ignore_index=True)
        base_path = BASE / "features" / "fold_0" / f"Xy_{split}.parquet"
        base_small = pd.read_parquet(base_path, columns=["id", "well", "last_tvt", "tvtF_ANCC_d", "form_mean_d"])
        if len(row) != len(base_small) or not np.array_equal(row.id.to_numpy(str), base_small.id.to_numpy(str)):
            raise RuntimeError(f"{split} row id alignment mismatch")
        lookup = const_df.set_index("well")[CONSISTENCY_FEATURES]
        for name in CONSISTENCY_FEATURES:
            row[name] = base_small.well.astype(str).map(lookup[name]).to_numpy(np.float32)
        row["fg_formcoord_minus_tvtF_ANCC"] = row.fg_formcoord_c1_d - base_small.tvtF_ANCC_d.to_numpy(float)
        row["fg_formcoord_minus_form_mean"] = row.fg_formcoord_c1_d - base_small.form_mean_d.to_numpy(float)
        for name in CONSISTENCY_FEATURES + FORMCOORD_FEATURES:
            row[name] = row[name].astype(np.float32)
        if not np.isfinite(row[CONSISTENCY_FEATURES + FORMCOORD_FEATURES].to_numpy(float)).all():
            raise RuntimeError(f"{split} non-finite generated feature")
        row.to_parquet(out / f"generated_{split}.parquet", index=False)
        result[split] = row
    return result["train"], result["val"]


def add_generated(base: pd.DataFrame, generated: pd.DataFrame, marker: pd.DataFrame) -> pd.DataFrame:
    if not np.array_equal(base.id.astype(str).to_numpy(), generated.id.astype(str).to_numpy()):
        raise RuntimeError("generated/base id mismatch")
    lookup = marker.set_index("well")[FG1_FEATURES]
    wells = base.well.astype(str)
    for name in FG1_FEATURES:
        base[name] = wells.map(lookup[name]).astype(np.float32)
    for name in CONSISTENCY_FEATURES + FORMCOORD_FEATURES:
        base[name] = generated[name].to_numpy(np.float32)
    return base


def evaluate_per_well(val: pd.DataFrame, pred: np.ndarray, variant: str, out: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    base = pd.read_parquet(BASE / "oof" / "oof_fold0.parquet", columns=["id", "pred"])
    cur = pd.DataFrame({"id": val.id.astype(str), "well": val.well.astype(str),
                        "target": val.target.to_numpy(float), "pred_variant": pred})
    cur = cur.merge(base.rename(columns={"pred": "pred_full249"}), on="id", validate="one_to_one")
    rows = []
    for wid, g in cur.groupby("well"):
        e0, e1 = g.pred_full249 - g.target, g.pred_variant - g.target
        rows.append({"well": wid, "n": len(g),
                     "rmse_full249": float(np.sqrt(np.mean(e0 * e0))),
                     "rmse_variant": float(np.sqrt(np.mean(e1 * e1)))})
    pw = pd.DataFrame(rows)
    pw["delta"] = pw.rmse_variant - pw.rmse_full249
    pw["bucket"] = pd.cut(pw.rmse_full249, [-np.inf, 6, 10, np.inf], labels=["good<=6", "medium6-10", "hard>10"])
    pw.to_csv(out / "per_well_metrics.csv", index=False)
    bucket = pw.groupby("bucket", observed=True).agg(
        wells=("well", "nunique"), full249_mean=("rmse_full249", "mean"),
        variant_mean=("rmse_variant", "mean"), delta_mean=("delta", "mean"),
        improved=("delta", lambda x: int((x < 0).sum())),
    ).reset_index()
    bucket.to_csv(out / "bucket_diagnostics.csv", index=False)
    return bucket, {"wells_improved": int((pw.delta < 0).sum()), "wells_worse": int((pw.delta > 0).sum()),
                    "improved_ge_0p5": int((pw.delta <= -0.5).sum()), "worse_ge_0p5": int((pw.delta >= 0.5).sum()),
                    "median_well_delta": float(pw.delta.median())}


def train_variant(name: str, features: list[str], train: pd.DataFrame, val: pd.DataFrame,
                  out_root: Path, threads: int, n_estimators: int, early_stopping: int) -> dict[str, object]:
    out = out_root / name
    out.mkdir(parents=True, exist_ok=False)
    print(f"[{name}] train features={len(features)}", flush=True)
    xtr = train[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    ytr = train.target.to_numpy(np.float32)
    xva = val[features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    yva = val.target.to_numpy(np.float32)
    model = lgb.LGBMRegressor(
        objective="regression", metric="rmse", learning_rate=0.02,
        n_estimators=n_estimators, num_leaves=127, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=1.0, reg_lambda=10.0, max_bin=256,
        random_state=43, n_jobs=threads, verbosity=-1,
    )
    start = time.time()
    model.fit(xtr, ytr, eval_set=[(xva, yva)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(early_stopping), lgb.log_evaluation(100)])
    pred = model.predict(xva, num_iteration=model.best_iteration_).astype(np.float32)
    rmse = float(np.sqrt(np.mean((pred - yva) ** 2)))
    model.booster_.save_model(str(out / "model_fold0.txt"), num_iteration=model.best_iteration_)
    np.save(out / "oof_fold0.npy", pred)
    pd.DataFrame({"id": val.id.astype(str), "well": val.well.astype(str),
                  "target": yva, "pred": pred}).to_parquet(out / "oof_fold0.parquet", index=False)
    bucket, well_stats = evaluate_per_well(val, pred, name, out)
    importance = pd.DataFrame({"feature": model.booster_.feature_name(),
                               "gain": model.booster_.feature_importance("gain"),
                               "split": model.booster_.feature_importance("split")})
    importance["gain_pct"] = 100 * importance.gain / importance.gain.sum()
    importance["rank_gain"] = importance.gain.rank(method="min", ascending=False).astype(int)
    importance.sort_values("gain", ascending=False).to_csv(out / "feature_importance.csv", index=False)
    summary: dict[str, object] = {
        "variant": name, "fold": 0, "rmse": rmse,
        "baseline_full249_rmse": 8.981633186340332,
        "fg1_rmse": 8.80592155456543,
        "delta_vs_full249": rmse - 8.981633186340332,
        "delta_vs_fg1": rmse - 8.80592155456543,
        "best_iteration": int(model.best_iteration_ or 0), "n_features": len(features),
        "new_features": [x for x in features if x not in json.loads((BASE / "features.json").read_text())],
        "runtime_seconds": time.time() - start, "threads": threads, "private_safe": True,
        **well_stats,
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{name}] {json.dumps(summary, indent=2)}\n{bucket.to_string(index=False)}", flush=True)
    del xtr, xva, model, pred
    gc.collect()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--n-estimators", type=int, default=8000)
    ap.add_argument("--early-stopping", type=int, default=200)
    ap.add_argument("--variants", default="FG2,FG3,FG4")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    generated_train, generated_val = build_feature_cache(args.out)
    print(f"[frame] load base elapsed={time.time()-start:.1f}s", flush=True)
    fdir = BASE / "features" / "fold_0"
    train = pd.read_parquet(fdir / "Xy_train.parquet")
    val = pd.read_parquet(fdir / "Xy_val.parquet")
    marker = pd.read_csv(FG1_ROOT / "nested_marker_well_features.csv", dtype={"well": str})
    train = add_generated(train, generated_train, marker)
    val = add_generated(val, generated_val, marker)
    base_features = json.loads((BASE / "features.json").read_text())
    feature_sets = {
        "FG2": base_features + FG1_FEATURES + CONSISTENCY_FEATURES,
        "FG3": base_features + FG1_FEATURES + CONSISTENCY_FEATURES + FORMCOORD_FEATURES,
        "FG4": base_features + CONSISTENCY_FEATURES,
    }
    requested = [x.strip().upper() for x in args.variants.split(",") if x.strip()]
    summaries = []
    for name in requested:
        summaries.append(train_variant(name, feature_sets[name], train, val, args.out,
                                       args.threads, args.n_estimators, args.early_stopping))
    protocol = {
        "experiment": "full249 FG2/FG3/FG4 fold0 ablation",
        "fold_csv": str(FOLD_CSV), "fold_sha256": sha256(FOLD_CSV),
        "base_exp": str(BASE), "fg1_root": str(FG1_ROOT),
        "consistency_features": CONSISTENCY_FEATURES,
        "formcoord_features": FORMCOORD_FEATURES,
        "definitions": {
            "FG2": "base249 + FG1 marker11 + consistency15",
            "FG3": "FG2 + FormCoord7",
            "FG4": "base249 + consistency15 only",
        },
        "private_safe": True, "threads": args.threads,
        "total_runtime_seconds": time.time() - start, "results": summaries,
    }
    (args.out / "SUMMARY.json").write_text(json.dumps(protocol, indent=2) + "\n")
    pd.DataFrame(summaries).to_csv(args.out / "SUMMARY.csv", index=False)
    print("[done] " + json.dumps(protocol, indent=2), flush=True)


if __name__ == "__main__":
    main()
