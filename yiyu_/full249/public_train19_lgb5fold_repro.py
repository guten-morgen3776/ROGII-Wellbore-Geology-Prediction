#!/usr/bin/env python3
"""Reproduce the public train19 feature construction, then train 5-fold LGB.

The public notebook in this workspace trains XGBoost on the train19 feature
pipeline.  This wrapper keeps that feature builder intact and swaps only the
regressor to LightGBM so we can measure a comparable 5-fold LGB CV.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold


ROOT = Path("/root/rogii")
DATA_ROOT = ROOT / "datasets" / "rogii-wellbore-geology-prediction"
SOURCE_PATH = ROOT / "cv" / "public_xgb_train19_source.py"
OUT_ROOT = ROOT / "cv" / "artifacts" / "public_train19_lgb5fold_20260709"
ID_COLS = {"well", "id", "target"}


def load_ablation_helpers():
    helper_path = ROOT / "cv" / "public_train19_feature_ablation.py"
    spec = importlib.util.spec_from_file_location("public_train19_feature_ablation", helper_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def configure_public_train19_env(args: argparse.Namespace) -> None:
    defaults = {
        "MODE": "train",
        "DATA_DIR": str(Path(args.data_root)),
        "ART_DIR": str(Path(args.out_dir) / "unused_xgb_art"),
        "TRAIN_XGB_DEVICE": "cpu",
        "XGB_GPU_FALLBACK": "1",
        "N_JOBS": str(args.n_jobs),
        "LOG_WELL_EVERY": "25",
        "LIKPF_MSEED": "8",
        "MULTISCALE": "0",
        "POSTERIOR": "0",
        "DIPFUSE": "0",
        "TRAJ": "0",
        "LINMDZ": "0",
        "GRFEATS2": "0",
        "PMF": "1",
        "REPSECTION": "0",
        "SELFCORR": "0",
        "GEOSPECTRUM": "0",
        "RATEFEAT": "0",
        "DETERMINISTIC": "0",
        "EVALCAL": "0",
        "GLOBALDECODE": "0",
        "GEOPEARSON": "0",
        "NMODES": "3",
        "MODESK": "1",
        "MODECONF": "1",
        "PNS": str(args.pns),
        "PNP": str(args.pnp),
    }
    if int(args.max_wells) > 0:
        defaults["SMOKE_WELLS"] = str(args.max_wells)
    else:
        os.environ.pop("SMOKE_WELLS", None)
    for key, value in defaults.items():
        os.environ[key] = str(value)


def load_public_module(args: argparse.Namespace):
    configure_public_train19_env(args)
    spec = importlib.util.spec_from_file_location("public_xgb_train19_source", SOURCE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def install_max_well_patch(pub, max_wells: int) -> None:
    if int(max_wells) <= 0:
        return
    limit = int(max_wells)

    def build_dataset_limited(d, is_train):
        paths = sorted(Path(d).glob("*__horizontal_well.csv"))
        if is_train:
            paths = paths[:limit]
        parts = [pub.build_well(p, is_train) for p in paths]
        return pd.concat([r for r in parts if r is not None], ignore_index=True)

    def limited_paths(d, is_train):
        paths = sorted(Path(d).glob("*__horizontal_well.csv"))
        if is_train:
            paths = paths[:limit]
        return paths

    def add_surface_limited(base_df, d, SI, is_train):
        parts = [pub.build_surface_feats(p, SI, is_train) for p in limited_paths(d, is_train)]
        sf = pd.concat([p for p in parts if p is not None], ignore_index=True)
        return base_df.merge(sf, on="id", how="left")

    def add_meta_limited(base_df, d):
        is_train = "train" in str(d)
        parts = [pub.build_feats_meta(p) for p in limited_paths(d, is_train)]
        mf = pd.concat([p for p in parts if p is not None], ignore_index=True)
        return base_df.merge(mf, on="id", how="left")

    def add_dip_limited(base_df, d, DF, is_train):
        parts = [pub.build_feats_dip(p, DF, is_train) for p in limited_paths(d, is_train)]
        df = pd.concat([p for p in parts if p is not None], ignore_index=True)
        return base_df.merge(df, on="id", how="left")

    def build_all_limited(d, is_train, SI, DFIELD):
        tag = "train" if is_train else "test"
        t0 = time.time()
        print(f"[{tag}] limited build_all start: {d} max_wells={limit}", flush=True)
        df = build_dataset_limited(d, is_train)
        print(f"[{tag}] limited base/PF/beam/NCC/spatial done: {df.shape} ({time.time() - t0:.0f}s)", flush=True)
        df = add_surface_limited(df, d, SI, is_train)
        print(f"[{tag}] limited after surface: {df.shape} ({time.time() - t0:.0f}s)", flush=True)
        df = add_meta_limited(df, d)
        print(f"[{tag}] limited after meta: {df.shape} ({time.time() - t0:.0f}s)", flush=True)
        df = add_dip_limited(df, d, DFIELD, is_train)
        out = df.drop(columns=[c for c in ("m_curv", "m_dxy_dmd") if c in df.columns])
        print(f"[{tag}] limited build_all done: {out.shape} ({time.time() - t0:.0f}s)", flush=True)
        return out

    def add_phys_limited(base_df, d, DF=None, is_train=False):
        from joblib import Parallel, delayed

        paths = sorted(Path(d).glob("*__horizontal_well.csv"))
        if "train" in str(d):
            paths = paths[:limit]
        sdip_map = {}
        if os.environ.get("DIPFUSE", "0") == "1" and DF is not None:
            for p in paths:
                wid, sd = pub._sdip_one(str(p), DF, is_train)
                if sd is not None:
                    sdip_map[wid] = sd

        def wid_of(path: Path) -> str:
            return Path(path).stem.replace("__horizontal_well", "")

        parts = Parallel(n_jobs=int(os.environ.get("N_JOBS", "4")), prefer="processes")(
            delayed(pub.genphys_one)(str(p), sdip_map.get(wid_of(p))) for p in paths
        )
        pf = pd.concat([p for p in parts if p is not None], ignore_index=True)
        merged = base_df.merge(pf, on="id", how="left")
        assert len(merged) == len(base_df), f"{len(merged)} vs {len(base_df)}"
        return pub._add_modeconf_features(merged)

    pub.build_dataset = build_dataset_limited
    pub.build_all = build_all_limited
    pub.add_phys_feats = add_phys_limited


def lgb_params(seed: int, args: argparse.Namespace) -> dict:
    return {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": float(args.learning_rate),
        "n_estimators": int(args.n_estimators),
        "num_leaves": int(args.num_leaves),
        "min_child_samples": int(args.min_child_samples),
        "subsample": float(args.subsample),
        "subsample_freq": 1,
        "colsample_bytree": float(args.colsample_bytree),
        "reg_alpha": float(args.reg_alpha),
        "reg_lambda": float(args.reg_lambda),
        "max_bin": int(args.max_bin),
        "random_state": int(seed),
        "n_jobs": int(args.lgb_jobs),
        "verbosity": -1,
    }


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c not in ID_COLS]
    leaks = [c for c in cols if any(s in c.lower() for s in ("truth", "oracle", "target"))]
    if leaks:
        raise ValueError(f"leaky public feature columns detected: {leaks[:20]}")
    return cols


def build_or_load_xy(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    cache_dir = Path(args.cache_dir)
    xy_path = cache_dir / "Xy.parquet"
    feat_path = cache_dir / "features.json"
    if xy_path.exists() and feat_path.exists() and not bool(args.force_rebuild):
        df = pd.read_parquet(xy_path)
        feats = json.loads(feat_path.read_text())
        print(f"loaded cached public train19 Xy={df.shape} features={len(feats)} from {cache_dir}", flush=True)
        return df, feats

    pub = load_public_module(args)
    install_max_well_patch(pub, int(args.max_wells))
    t0 = time.time()
    si, dfield = pub._build_imputers(t0)
    df = pub._build_full(Path(args.data_root) / "train", True, si, dfield, t0, "train")
    feats = feature_columns(df)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df[feats + ["target", "well", "id"]].to_parquet(xy_path, index=False)
    feat_path.write_text(json.dumps(feats, indent=2) + "\n", encoding="utf-8")
    print(f"saved cached public train19 Xy={df.shape} features={len(feats)} to {cache_dir}", flush=True)
    return df, feats


def diagnose_level_shape(df: pd.DataFrame, pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    work = pd.DataFrame({"well": df["well"].astype(str).to_numpy(), "pred": pred, "target": y})
    mean = work.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    level_resid = float(np.sqrt(np.mean((mean["pred"].to_numpy() - mean["target"].to_numpy()) ** 2)))
    swing_resid = float(
        np.sqrt(
            np.mean(
                (
                    (work["pred"].to_numpy() - mean["pred"].to_numpy())
                    - (work["target"].to_numpy() - mean["target"].to_numpy())
                )
                ** 2
            )
        )
    )
    return {"level_resid": level_resid, "swing_resid": swing_resid}


def train_lgb_5fold(df: pd.DataFrame, feats: list[str], args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    import lightgbm as lgb

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = df[feats].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    y = df["target"].to_numpy(np.float32)
    groups = df["well"].astype(str).to_numpy()
    oof = np.full(len(df), np.nan, dtype=np.float32)
    rows: list[dict[str, object]] = []
    imps: list[pd.DataFrame] = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=int(args.n_splits)).split(x, y, groups), 1):
        model = lgb.LGBMRegressor(**lgb_params(int(args.seed) + fold, args))
        model.fit(
            x.iloc[tr],
            y[tr],
            eval_set=[(x.iloc[va], y[va])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(int(args.early_stopping)), lgb.log_evaluation(int(args.log_period))],
        )
        pred = model.predict(x.iloc[va], num_iteration=model.best_iteration_).astype(np.float32)
        oof[va] = pred
        model.booster_.save_model(str(Path(args.out_dir) / f"model_fold{fold}.txt"), num_iteration=model.best_iteration_)
        diag = diagnose_level_shape(df.iloc[va], pred, y[va])
        row = {
            "fold": fold,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "n_features": int(len(feats)),
            "best_iteration": int(model.best_iteration_ or 0),
            "rmse": rmse(y[va], pred),
            **diag,
        }
        rows.append(row)
        imps.append(pd.DataFrame({"feature": feats, "importance": model.feature_importances_, "fold": fold}))
        print(f"fold {fold}: rmse={row['rmse']:.6f} level={row['level_resid']:.6f} swing={row['swing_resid']:.6f}", flush=True)
    if not np.isfinite(oof).all():
        raise RuntimeError("OOF contains NaN")
    diag = diagnose_level_shape(df, oof, y)
    rows.append(
        {
            "fold": 0,
            "n_train": int(len(df)),
            "n_val": int(len(df)),
            "n_features": int(len(feats)),
            "best_iteration": 0,
            "rmse": rmse(y, oof),
            **diag,
        }
    )
    np.save(out_dir / "oof.npy", oof)
    summary = pd.DataFrame(rows)
    imp = pd.concat(imps, ignore_index=True).sort_values("importance", ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    imp.to_csv(out_dir / "feature_importances.csv", index=False)
    (out_dir / "features.json").write_text(json.dumps(feats, indent=2) + "\n", encoding="utf-8")
    meta = {
        "recipe": "public_train19_features_lgb_5fold",
        "source_path": str(SOURCE_PATH),
        "data_root": str(args.data_root),
        "cache_dir": str(args.cache_dir),
        "args": vars(args),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(f"out_dir={out_dir}", flush=True)
    return summary, imp


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=OUT_ROOT / "train19_feature_cache")
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT / "lgb5fold")
    ap.add_argument("--profile", default="all", help="Feature profile from public_train19_feature_ablation.py, e.g. all or top200")
    ap.add_argument("--importance", type=Path, default=OUT_ROOT / "full_lgb5fold" / "feature_importances.csv")
    ap.add_argument("--force-rebuild", action="store_true")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--lgb-jobs", type=int, default=-1)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pns", type=int, default=48)
    ap.add_argument("--pnp", type=int, default=400)
    ap.add_argument("--n-estimators", type=int, default=8000)
    ap.add_argument("--learning-rate", type=float, default=0.02)
    ap.add_argument("--num-leaves", type=int, default=127)
    ap.add_argument("--min-child-samples", type=int, default=80)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample-bytree", type=float, default=0.6)
    ap.add_argument("--reg-lambda", type=float, default=10.0)
    ap.add_argument("--reg-alpha", type=float, default=1.0)
    ap.add_argument("--max-bin", type=int, default=256)
    ap.add_argument("--early-stopping", type=int, default=200)
    ap.add_argument("--log-period", type=int, default=100)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    df, feats = build_or_load_xy(args)
    if str(args.profile) != "all":
        helper = load_ablation_helpers()
        importance = pd.read_csv(args.importance)
        selected = helper.select_profile(feats, profile=str(args.profile), importance=importance)
        print(f"profile={args.profile} selected {len(selected)} / {len(feats)} features", flush=True)
        feats = selected
    print(f"matrix ready rows={len(df):,} wells={df['well'].nunique()} features={len(feats)} elapsed={time.time()-t0:.1f}s", flush=True)
    train_lgb_5fold(df, feats, args)


if __name__ == "__main__":
    main()
