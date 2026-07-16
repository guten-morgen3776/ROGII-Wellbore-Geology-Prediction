#!/usr/bin/env python3
"""Kaggle inference for full249 + baseline_d_v1 single residual LGB.

Pipeline:

1. Online-generate the public train19 249-row features on the real test set.
2. Online-generate the conservative ``baseline_d_v1`` physical center.
3. Rebuild the same residual feature table used locally:
   candidate_rel = candidate_d - baseline_d, plus baseline diagnostics.
4. Load five residual LightGBM Booster text models.
5. Submit TVT = last_tvt + baseline_d + mean(fold residual predictions).

No public-only override.  Baseline uses only visible prefix geometry.
"""

from __future__ import annotations

import glob
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


os.environ["MODE"] = "infer"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("N_JOBS", os.environ.get("ROGII_N_JOBS", "4"))
os.environ.setdefault("LOG_WELL_EVERY", "25")
os.environ.setdefault("TRAIN_XGB_DEVICE", "cpu")
os.environ.setdefault("XGB_GPU_FALLBACK", "1")
os.environ.setdefault("INFER_LGB_DEVICE", "cpu")


LOCAL_ROOT = Path("/root/rogii")
LOCAL_DATASET = LOCAL_ROOT / "datasets/rogii-wellbore-geology-prediction"
LOCAL_ASSET = LOCAL_ROOT / "datasets_upload/rogii-full249-baseline-residual-single-v001-assets"
KAGGLE_ASSET = Path("/kaggle/input/rogii-full249-baseline-residual-single-v001-assets")
SOURCE_NAME = "public_xgb_train19_source.py"
BASELINE_SOURCE_NAME = "baseline_d_v1_source.py"
SOURCE_PATH = Path(__file__).resolve().with_name(SOURCE_NAME)

if LOCAL_DATASET.exists() and not Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction").exists():
    os.environ.setdefault("DATA_DIR", str(LOCAL_DATASET))


def file_hash(items: list[str]) -> str:
    return hashlib.md5(",".join(items).encode()).hexdigest()[:8]


def find_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_PUBLIC_TRAIN19_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_ASSET, LOCAL_ASSET])
    for root in candidates:
        if (root / "feature_columns.json").exists() and (root / "manifest.json").exists():
            return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        mani = root / "manifest.json"
        if not mani.exists():
            continue
        try:
            recipe = json.loads(mani.read_text(encoding="utf-8")).get("recipe", "")
        except Exception:
            recipe = ""
        if recipe == "full249_baseline_d_v1_single_residual_fix1":
            return root
    raise FileNotFoundError("full249 baseline residual asset root not found")


def ensure_model_dir(asset_root: Path) -> Path:
    direct = asset_root / "lgb_residual_folds"
    if sorted(direct.glob("fold*.txt")):
        return direct
    zpath = asset_root / "lgb_residual_folds.zip"
    if zpath.exists():
        out_dir = Path("/tmp/rogii_full249_baseline_residual_assets")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        for cand in [out_dir / "lgb_residual_folds", out_dir]:
            if sorted(cand.glob("fold*.txt")):
                return cand
    raise FileNotFoundError(f"no fold*.txt models under {asset_root}")


def configure_feature_env(manifest: dict[str, object]) -> None:
    feature_env = manifest.get("public_train19_feature_env", {})
    if not isinstance(feature_env, dict):
        feature_env = {}
    for key, value in feature_env.items():
        os.environ[str(key)] = str(value)
    defaults = {
        "LIKPF_MSEED": 8,
        "MULTISCALE": 0,
        "POSTERIOR": 0,
        "DIPFUSE": 0,
        "TRAJ": 0,
        "LINMDZ": 0,
        "GRFEATS2": 0,
        "PMF": 1,
        "REPSECTION": 0,
        "SELFCORR": 0,
        "GEOSPECTRUM": 0,
        "RATEFEAT": 0,
        "DETERMINISTIC": 0,
        "EVALCAL": 0,
        "GLOBALDECODE": 0,
        "GEOPEARSON": 0,
        "NMODES": 3,
        "MODESK": 1,
        "MODECONF": 1,
        "PNS": 48,
        "PNP": 400,
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, str(value))


def materialize_public_source(asset_root: Path) -> Path:
    candidates = [
        SOURCE_PATH,
        asset_root / SOURCE_NAME,
        LOCAL_ROOT / "cv/public_xgb_train19_source.py",
    ]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_public_train19_source")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / SOURCE_NAME
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{SOURCE_NAME} not found in candidates: {[str(c) for c in candidates]}")


def materialize_baseline_source(asset_root: Path) -> Path:
    candidates = [
        asset_root / BASELINE_SOURCE_NAME,
        LOCAL_ROOT / "cv/build_baseline_d_v1.py",
    ]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_baseline_d_v1_source")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / BASELINE_SOURCE_NAME
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{BASELINE_SOURCE_NAME} not found in candidates: {[str(c) for c in candidates]}")


def load_public_source(asset_root: Path):
    source_path = materialize_public_source(asset_root)
    cache_dir = source_path.parent / "__pycache__"
    if cache_dir.exists():
        for cache_file in cache_dir.glob("public_xgb_train19_source*.nb*"):
            try:
                cache_file.unlink()
            except OSError:
                pass
    numba_cache = Path(os.environ.get("NUMBA_CACHE_DIR", "/tmp/numba_cache"))
    if numba_cache.exists():
        for cache_file in numba_cache.rglob("public_xgb_train19_source*.nb*"):
            try:
                cache_file.unlink()
            except OSError:
                pass
    source_dir = str(source_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    print(f"[source] using {source_path}", flush=True)
    return importlib.import_module("public_xgb_train19_source")


def load_baseline_source(asset_root: Path):
    source_path = materialize_baseline_source(asset_root)
    spec = importlib.util.spec_from_file_location("baseline_d_v1_source", source_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    print(f"[baseline_source] using {source_path}", flush=True)
    return module


def build_baseline_features(data_dir: Path, baseline_module, smooth_window: int = 101) -> pd.DataFrame:
    parts = []
    paths = sorted((data_dir / "test").glob("*__horizontal_well.csv"))
    for i, path in enumerate(paths, 1):
        one = baseline_module.build_one_well(path, int(smooth_window))
        if one is not None:
            parts.append(one)
        if i % 25 == 0:
            print(f"[baseline] built {i}/{len(paths)} wells", flush=True)
    if not parts:
        raise RuntimeError("baseline_d_v1 produced no rows")
    side = pd.concat(parts, ignore_index=True)
    print(
        f"[baseline] rows={len(side)} wells={side['well'].nunique()} "
        f"baseline_mean={float(side['baseline_d'].mean()):.6f} baseline_std={float(side['baseline_d'].std()):.6f}",
        flush=True,
    )
    return side


def add_residual_features(test_df: pd.DataFrame, baseline_df: pd.DataFrame, feature_meta: dict[str, object]) -> pd.DataFrame:
    df = test_df.copy()
    side_cols = [
        c
        for c in baseline_df.columns
        if c not in {"well", "id", "target", "residual_target"} and c not in df.columns
    ]
    side = baseline_df[["well", "id", *side_cols]]
    df = df.merge(side, on=["well", "id"], how="left", validate="one_to_one")
    if df["baseline_d"].isna().any():
        raise RuntimeError(f"missing baseline_d rows after merge: {int(df['baseline_d'].isna().sum())}")

    baseline = df["baseline_d"].to_numpy(np.float32)
    cand_cols = list(feature_meta.get("candidate_drift_columns", []))
    for c in cand_cols:
        if c not in df.columns:
            raise RuntimeError(f"missing candidate column for rel feature: {c}")
        df[f"{c}__rel_base"] = (df[c].to_numpy(np.float32) - baseline).astype(np.float32)
    return df


def predict_lgb(model_dir: Path, features: list[str], test_df: pd.DataFrame) -> np.ndarray:
    import lightgbm as lgb

    models = sorted(model_dir.glob("fold*.txt"))
    if len(models) != 5:
        raise RuntimeError(f"expected 5 fold models, found {len(models)}: {[m.name for m in models]}")
    miss = [c for c in features if c not in test_df.columns]
    if miss:
        raise RuntimeError(f"missing generated features: {miss[:30]}")
    x = test_df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    pred = np.zeros(len(x), dtype=np.float64)
    for idx, model_path in enumerate(models, 1):
        booster = lgb.Booster(model_file=str(model_path))
        p = booster.predict(x)
        pred += np.asarray(p, dtype=np.float64) / len(models)
        print(
            f"[predict] fold={idx}/5 model={model_path.name} "
            f"mean={float(np.mean(p)):.6f} std={float(np.std(p)):.6f}",
            flush=True,
        )
    return pred


def main() -> None:
    t0 = time.time()
    asset_root = find_asset_root()
    manifest = json.loads((asset_root / "manifest.json").read_text(encoding="utf-8"))
    features = json.loads((asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    configure_feature_env(manifest)
    feature_meta = json.loads((asset_root / "feature_meta.json").read_text(encoding="utf-8"))
    print(
        f"[asset] root={asset_root} recipe={manifest.get('recipe')} "
        f"local_cv={manifest.get('local_cv_rmse')} features={len(features)} hash={file_hash(features)}",
        flush=True,
    )
    model_dir = ensure_model_dir(asset_root)
    print(f"[asset] model_dir={model_dir}", flush=True)

    public = load_public_source(asset_root)
    baseline_module = load_baseline_source(asset_root)
    print(f"[data] DATA={public.DATA} KAGGLE={public.KAGGLE}", flush=True)
    si, dfield = public._build_imputers(t0)
    test_df = public._build_full(public.DATA / "test", False, si, dfield, t0, "test")
    baseline_df = build_baseline_features(public.DATA, baseline_module)
    test_df = add_residual_features(test_df, baseline_df, feature_meta)
    print(
        f"[features] test_df={test_df.shape} wells={test_df['well'].nunique()} "
        f"feature_hash_expected={file_hash(features)}",
        flush=True,
    )
    for col in ["last_tvt", "pf_ancc_d", "cal_proj", "noc_proj"]:
        if col in test_df.columns:
            arr = test_df[col].to_numpy(float)
            print(f"[audit] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)

    residual = predict_lgb(model_dir, features, test_df)
    baseline_d = test_df["baseline_d"].to_numpy(np.float64)
    print(
        f"[predict] residual_mean={float(np.mean(residual)):.6f} residual_std={float(np.std(residual)):.6f} "
        f"baseline_mean={float(np.mean(baseline_d)):.6f} baseline_std={float(np.std(baseline_d)):.6f}",
        flush=True,
    )
    drift = baseline_d + residual
    tvt = test_df["last_tvt"].to_numpy(np.float64) + drift
    out_df = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
    sample = pd.read_csv(public.DATA / "sample_submission.csv")
    sub = sample[["id"]].merge(out_df, on="id", how="left")
    n_missing = int(sub["tvt"].isna().sum())
    perwell_std = float(pd.DataFrame({"well": test_df["well"], "tvt": tvt}).groupby("well")["tvt"].std().median())
    print(
        f"[sanity] rows={len(sub)} missing={n_missing} pred_mean={float(np.nanmean(tvt)):.6f} "
        f"pred_std={float(np.nanstd(tvt)):.6f} perwell_std_med={perwell_std:.6f}",
        flush=True,
    )
    if n_missing:
        raise RuntimeError(f"submission has {n_missing} missing predictions")
    if not np.isfinite(sub["tvt"].to_numpy(float)).all():
        raise RuntimeError("submission contains non-finite predictions")
    if perwell_std <= 0.1:
        raise RuntimeError(f"degenerate per-well std: {perwell_std}")
    out_path = Path("/kaggle/working/submission.csv") if public.KAGGLE else Path(__file__).resolve().parent / "submission.csv"
    sub.to_csv(out_path, index=False)
    print(f"[done] wrote {out_path} rows={len(sub)} elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
