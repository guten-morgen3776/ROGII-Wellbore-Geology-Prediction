#!/usr/bin/env python3
"""Competition submission: full249 raw + WARP convex blend (35% WARP).

No PhaseB, no sg/member. Simple and reliable.
"""
from __future__ import annotations
import glob, hashlib, importlib, json, os, shutil, sys, time, warnings, zipfile
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("N_JOBS", os.environ.get("ROGII_N_JOBS", "4"))
# Force fork-based multiprocessing so joblib workers inherit sys.modules
os.environ.setdefault("JOBLIB_START_METHOD", "fork")
import numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
os.environ["MODE"] = "infer"
os.environ.setdefault("LOG_WELL_EVERY", "1")
os.environ.setdefault("TRAIN_XGB_DEVICE", "cpu")
os.environ.setdefault("XGB_GPU_FALLBACK", "1")

LOCAL_ROOT = Path("/root/rogii")
WARP_WEIGHT = 0.35

BASE_ASSET_CANDS = [
    Path("/kaggle/input/rogii-public-train19-lgb5fold-assets"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-public-train19-lgb5fold-assets"),
    LOCAL_ROOT / "datasets_upload/rogii-public-train19-lgb5fold-assets",
]
WARP_CANDS = [
    Path("/kaggle/input/rogii-warp-arm-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-warp-arm-v001"),
    LOCAL_ROOT / "my_explainer_submissions/datasets/exp207-warp",
]
OUT_PATH = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent / "submission.csv"
T0 = time.time()


def find_root(cands, marker, label):
    for root in cands:
        if (root / marker).exists():
            print(f"[asset] {label}={root}", flush=True)
            return root
    # glob fallback
    for root in cands:
        if root.exists() and list(root.rglob(marker)):
            print(f"[asset] {label}={root} via glob", flush=True)
            return root
    raise FileNotFoundError(f"{label} not found marker={marker} cands={cands}")


def materialize_source(asset_root, name):
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name, LOCAL_ROOT / "cv" / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_sources"); dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name; shutil.copy2(src, dst); return dst
            return src
    raise FileNotFoundError(f"{name} not found")


def ensure_fold_dir(root, subdir, zip_name):
    out_dir = root / subdir
    if out_dir.exists() and sorted(out_dir.glob("fold*.txt")): return out_dir
    zip_path = root / zip_name
    if zip_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf: zf.extractall(out_dir)
        for cand in [out_dir, out_dir / subdir]:
            if sorted(cand.glob("fold*.txt")): return cand
    raise FileNotFoundError(f"no fold*.txt in {root}/{subdir}")


def configure_feature_env(manifest):
    fe = manifest.get("public_train19_feature_env", {})
    if not isinstance(fe, dict): fe = {}
    defaults = {"LIKPF_MSEED":8,"MULTISCALE":0,"POSTERIOR":0,"DIPFUSE":0,"TRAJ":0,
        "LINMDZ":0,"GRFEATS2":0,"PMF":1,"REPSECTION":0,"SELFCORR":0,"GEOSPECTRUM":0,
        "RATEFEAT":0,"DETERMINISTIC":0,"EVALCAL":0,"GLOBALDECODE":0,"GEOPEARSON":0,
        "NMODES":3,"MODESK":1,"MODECONF":1,"PNS":48,"PNP":400}
    for key, value in {**defaults, **fe}.items():
        os.environ[str(key)] = str(value)


def predict_lgb(model_dir, features, test_df, label):
    import lightgbm as lgb
    models = sorted(model_dir.glob("fold*.txt"))
    if len(models) != 5: raise RuntimeError(f"{label}: expected 5 folds, found {len(models)}")
    missing = [c for c in features if c not in test_df.columns]
    if missing: raise RuntimeError(f"{label}: missing features: {missing[:30]}")
    x = test_df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    pred = np.zeros(len(x), dtype=np.float64)
    for idx, mp in enumerate(models, 1):
        booster = lgb.Booster(model_file=str(mp))
        p = np.asarray(booster.predict(x), dtype=np.float64)
        pred += p / len(models)
        print(f"[predict:{label}] fold={idx}/5 mean={float(np.mean(p)):.6f}", flush=True)
    return pred


def main():
    base_asset = find_root(BASE_ASSET_CANDS, "public_xgb_train19_source.py", "base_full249")
    warp_asset = find_root(WARP_CANDS, "deploy_warp.py", "warp")
    base_features = json.loads((base_asset / "feature_columns.json").read_text())
    manifest = json.loads((base_asset / "manifest.json").read_text())
    configure_feature_env(manifest)
    print(f"[asset] base_features={len(base_features)} recipe={manifest.get('recipe')}", flush=True)

    # load source module (must register in sys.modules for joblib workers)
    source_path = materialize_source(base_asset, "public_xgb_train19_source.py")
    source_dir = str(source_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    pub = importlib.import_module("public_xgb_train19_source")
    # ensure registered for joblib fork-based workers
    sys.modules["public_xgb_train19_source"] = pub

    # find competition data root
    comp_root = Path("/kaggle/input/rogii-wellbore-geology-prediction")
    if not comp_root.exists():
        comp_root = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
    os.environ["DATA_DIR"] = str(comp_root)
    print(f"[data] root={comp_root}", flush=True)

    # build test features
    si, dfield = pub._build_imputers(T0)
    test_df = pub._build_full(comp_root / "test", False, si, dfield, T0, "test")
    print(f"[features] test_df={test_df.shape}", flush=True)

    # full249 base prediction
    base_model_dir = ensure_fold_dir(base_asset, "lgb_public_train19_folds", "lgb_public_train19_folds.zip")
    drift_f249 = predict_lgb(base_model_dir, base_features, test_df, "base_full249").astype(np.float32)
    print(f"[f249] drift mean={drift_f249.mean():.4f} std={drift_f249.std():.4f}", flush=True)

    # WARP inference
    sys.path.insert(0, str(warp_asset))
    import deploy_warp as warp
    import torch
    # Force CPU for WARP — Kaggle P4/P100 GPUs lack sm8.0 kernels for this model
    device = "cpu"
    print(f"[warp] device={device}", flush=True)
    models = warp.load_bundle(warp_asset / "warp_raw_bundle.pt", device)
    wells = test_df["well"].astype(str).to_numpy()
    last_tvt = test_df["last_tvt"].to_numpy(np.float64)
    drift_warp = np.zeros(len(test_df), dtype=np.float32)
    uw = np.unique(wells)
    for wi, wid in enumerate(uw):
        m = wells == wid
        hw_path = comp_root / "test" / f"{wid}__horizontal_well.csv"
        tw_path = comp_root / "test" / f"{wid}__typewell.csv"
        hw = pd.read_csv(hw_path); tw = pd.read_csv(tw_path)
        S = warp.build_gr_features_one(hw, tw)
        if S is not None:
            pred_tvt = warp.predict_ensemble(models, S, device)
            drift_warp[m] = (pred_tvt - S["last_tvt"]).astype(np.float32)
        if (wi+1) % 20 == 0: print(f"[warp] {wi+1}/{len(uw)} wells", flush=True)
    print(f"[warp] drift mean={drift_warp.mean():.4f} std={drift_warp.std():.4f}", flush=True)

    # convex blend
    drift_final = ((1 - WARP_WEIGHT) * drift_f249 + WARP_WEIGHT * drift_warp).astype(np.float32)
    tvt = last_tvt + drift_final
    out = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
    sample = pd.read_csv(comp_root / "sample_submission.csv")
    out = sample[["id"]].merge(out, on="id", how="left")
    out["tvt"] = out["tvt"].fillna(float(np.nanmedian(tvt)))
    out.to_csv(str(OUT_PATH), index=False)
    print(f"[done] wrote {OUT_PATH} rows={len(out)} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
