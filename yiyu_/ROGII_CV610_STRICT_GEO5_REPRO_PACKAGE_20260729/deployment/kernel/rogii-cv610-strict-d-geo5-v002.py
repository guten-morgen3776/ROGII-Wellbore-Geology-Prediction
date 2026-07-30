#!/usr/bin/env python3
"""Strict-Geo5 CV6.101265 D recipe Kaggle inference.

The online path rebuild uses only competition train data, test-visible inputs,
test typewells, and train-derived model assets. D combines M2-enhanced
FG2-NUPF-A2, GSN-ensemble, WARP, HMM, and M2-direct before Winsor+cubic.
"""
# =========================================================
# 🗂️ パス設定 & 重み  ここだけ直せば全て済む(自動探索なし)
# =========================================================
import os
from pathlib import Path
import shutil
import numpy as np

_comp_cands = [
    Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction"),
    Path("/kaggle/input/rogii-wellbore-geology-prediction"),
    Path("/root/rogii/datasets/rogii-wellbore-geology-prediction"),
]
COMP_DIR = next((p for p in _comp_cands if (p/"test").exists() or (p/"sample_submission.csv").exists()), _comp_cands[0])
# full249: source + feature_columns + manifest(★ローカル yiyu_/full249 と同一構造)
import zipfile

def _first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return Path(paths[0])

def _unzip_member(root: Path, name: str) -> Path:
    """Return root/name, extracting root/name.zip to /tmp if needed."""
    direct = root / name
    if direct.exists():
        return direct
    zpath = root / f"{name}.zip"
    if not zpath.exists():
        return direct
    out = Path("/tmp") / f"{root.name}__{name}"
    marker = out / "_extracted.ok"
    if not marker.exists():
        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out)
        marker.write_text("ok\n")
    nested = out / name
    return nested if nested.exists() else out

A2_SOURCE_ASSET = _first_existing([
    "/kaggle/input/datasets/yiyu0716/rogii-full249-a2-geo5-deploy-assets-v001",
    "/kaggle/input/rogii-full249-a2-geo5-deploy-assets-v001",
    "/root/rogii/OOF/kaggle_datasets/rogii-full249-a2-geo5-deploy-assets-v001",
])


def _materialize_a2_asset(root: Path) -> Path:
    names = ("a2_models", "full249_models", "folds", "stride_models")
    if all((root / name).is_dir() for name in names):
        return root
    out = Path("/tmp/a2_deploy_asset")
    out.mkdir(parents=True, exist_ok=True)
    for src in root.iterdir():
        if src.is_file() and src.suffix != ".zip":
            shutil.copy2(src, out / src.name)
    for name in names:
        resolved = _unzip_member(root, name)
        link = out / name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(resolved, target_is_directory=True)
    return out


A2_ASSET = _materialize_a2_asset(A2_SOURCE_ASSET)
BASE_ASSET = A2_ASSET

FG2_SOURCE_ASSET = _first_existing([
    "/kaggle/input/datasets/yiyu0716/rogii-fg2-nupf-geo5-deploy-assets-v001",
    "/kaggle/input/rogii-fg2-nupf-geo5-deploy-assets-v001",
    "/root/rogii/OOF/kaggle_datasets/rogii-fg2-nupf-geo5-deploy-assets-v001",
])


def _materialize_fg2_asset(root: Path) -> Path:
    names = ("fg2_nupf_models", "marker_models", "surface_models")
    if all((root / name).is_dir() for name in names):
        return root
    out = Path("/tmp/fg2_nupf_deploy_asset")
    out.mkdir(parents=True, exist_ok=True)
    for src in root.iterdir():
        if src.is_file() and src.suffix != ".zip":
            shutil.copy2(src, out / src.name)
    for name in names:
        resolved = _unzip_member(root, name)
        link = out / name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(resolved, target_is_directory=True)
    return out


FG2_ASSET = _materialize_fg2_asset(FG2_SOURCE_ASSET)

D_SOURCE_ASSET = _first_existing([
    "/kaggle/input/datasets/yiyu0716/rogii-cv610-strict-d-geo5-assets-v002",
    "/kaggle/input/rogii-cv610-strict-d-geo5-assets-v002",
    "/root/rogii/OOF/cv609_strict_geo5_rebuild_20260729/deployment_datasets/rogii-cv610-strict-d-geo5-assets-v002",
])


def _materialize_d_asset(root: Path) -> Path:
    if (root / "fg2_nupf_a2_m2_models").is_dir():
        return root
    out = Path("/tmp/cv609_d_deploy_asset")
    out.mkdir(parents=True, exist_ok=True)
    for src in root.iterdir():
        if src.is_file() and src.suffix != ".zip":
            shutil.copy2(src, out / src.name)
    resolved = _unzip_member(root, "fg2_nupf_a2_m2_models")
    link = out / "fg2_nupf_a2_m2_models"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(resolved, target_is_directory=True)
    return out


D_ASSET = _materialize_d_asset(D_SOURCE_ASSET)

WARP_ASSET = _first_existing([
    "/kaggle/input/datasets/yiyu0716/rogii-warp-geo5-final-v002",
    "/kaggle/input/rogii-warp-geo5-final-v002",
    "/root/rogii/OOF/cv609_strict_geo5_rebuild_20260729/deployment_datasets/rogii-warp-geo5-final-v002",
])

def _resolve_sdf_asset() -> Path:
    """Find GSN package root that contains code/ + weights/ (zip-safe)."""
    roots = [
        Path("/kaggle/input/datasets/yiyu0716/rogii-gsn-v31-geo5-local-v002"),
        Path("/kaggle/input/rogii-gsn-v31-geo5-local-v002"),
        Path("/root/rogii/OOF/cv609_strict_geo5_rebuild_20260729/deployment_datasets/rogii-gsn-v31-geo5-local-v002"),
    ]
    cands: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        cands.append(root)
        cands.append(_unzip_member(root, "kaggle_infer_v3.1"))
        # any nested zip at root
        for z in root.glob("*.zip"):
            out = Path("/tmp") / f"sdf_unzip__{z.stem}"
            marker = out / "_extracted.ok"
            if not marker.exists():
                if out.exists():
                    shutil.rmtree(out, ignore_errors=True)
                out.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(out)
                marker.write_text("ok\n")
            cands.append(out)
            nested = out / "kaggle_infer_v3.1"
            if nested.exists():
                cands.append(nested)
        # recursive search for weights
        for w in root.rglob("fold_0_best.pth"):
            cands.append(w.parent.parent)  # .../weights/fold_0 -> package root
    for c in cands:
        if (c / "code" / "config" / "cnn_sdf_config.py").exists() and (c / "weights" / "fold_0_best.pth").exists():
            return c
    return roots[0]

SDF_ASSET = _resolve_sdf_asset()
SDF_CODE   = SDF_ASSET / "code"
SDF_WEIGHT = SDF_ASSET / "weights"

def _resolve_sdf351_asset() -> Path:
    roots = [
        Path("/kaggle/input/datasets/yiyu0716/rogii-gsn-v351-infer-v001"),
        Path("/kaggle/input/rogii-gsn-v351-infer-v001"),
        Path("/root/rogii/OOF/kaggle_datasets/rogii-gsn-v351-infer-v001"),
    ]
    for root in roots:
        if not root.exists():
            continue
        candidates = [root, _unzip_member(root, "kaggle_infer_v3.51")]
        candidates.extend(w.parent.parent for w in root.rglob("fold_0_best.pth"))
        for candidate in candidates:
            if (candidate / "weights" / "fold_0_best.pth").exists():
                return candidate
    return roots[0]

SDF351_ASSET = _resolve_sdf351_asset()
SDF351_CODE = SDF351_ASSET / "code"
SDF351_WEIGHT = SDF351_ASSET / "weights"

MEMBER_ASSET = _first_existing([
    "/kaggle/input/datasets/yiyu0716/rogii-online-common-memberpath-assets-v001",
    "/kaggle/input/rogii-online-common-memberpath-assets-v001",
])
MODELB_ASSET = _first_existing([
    "/kaggle/input/datasets/yiyu0716/rogii-exp265-modelb-keep60-geo5-assets-v001",
    "/kaggle/input/rogii-exp265-modelb-keep60-geo5-assets-v001",
])

W_FG2_M2 = 0.35798565297971185
W_SDF = 0.43485449930185543
W_WARP = 0.06620431900277728
W_HMM = 0.024765765087449307
W_M2 = 0.1161897636282062
WINSOR_KAPPA = 1.25
CUBIC_COEF = np.array([
    1.0801892081380233,
    -0.001947516977184056,
    0.00010013663482112436,
], dtype=np.float64)

# ---- HMM の実行設定 ----
BUDGET_GB = 6.0    # alpha メモリ予算(T4 16GB に余裕)
TPB       = 128    # threads / block

# ---- 環境変数(★ source を import する前に設定すること)----
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("N_JOBS", os.environ.get("ROGII_N_JOBS", "4"))   # Kaggle CPU は 4 コア
os.environ.setdefault("JOBLIB_START_METHOD", "fork")   # worker が sys.modules を継承
os.environ["MODE"] = "infer"
os.environ.setdefault("LOG_WELL_EVERY", "1")
os.environ.setdefault("TRAIN_XGB_DEVICE", "cpu")
os.environ.setdefault("XGB_GPU_FALLBACK", "1")
os.environ.setdefault("ROGII_SGPATH_CAND_WORKERS", "4")
os.environ["ROGII_SGPATH_DIVERSE_TOPK"] = "90"
os.environ["ROGII_SURFACE_PRIOR_EXCLUDE_SELF"] = "1"
os.environ["DATA_DIR"] = str(COMP_DIR)
os.environ["ROGII_ROOT"] = str(COMP_DIR)

assert abs(W_FG2_M2 + W_SDF + W_WARP + W_HMM + W_M2 - 1.0) < 1e-9
print(
    f"weights: FG2-M2={W_FG2_M2} GSN-ensemble={W_SDF} "
    f"WARP={W_WARP} HMM={W_HMM} M2={W_M2}"
)

for _n, _p in [
    ("COMP_DIR",          COMP_DIR),
    ("  test/",           COMP_DIR / "test"),
    ("  sample_submission", COMP_DIR / "sample_submission.csv"),
    ("BASE_ASSET",        BASE_ASSET),
    ("  source.py",       BASE_ASSET / "public_xgb_train19_source.py"),
    ("  feature_columns", BASE_ASSET / "feature_columns.json"),
    ("  manifest",        BASE_ASSET / "manifest.json"),
    ("A2 fold0",          A2_ASSET / "a2_models" / "model_fold0.txt"),
    ("A2 fold4",          A2_ASSET / "a2_models" / "model_fold4.txt"),
    ("FG2_ASSET",         FG2_ASSET),
    ("  FG2 source",      FG2_ASSET / "fg2_nupf_deploy.py"),
    ("  FG2 fold0",       FG2_ASSET / "fg2_nupf_models" / "model_fold0.txt"),
    ("  FG2 fold4",       FG2_ASSET / "fg2_nupf_models" / "model_fold4.txt"),
    ("D_ASSET",           D_ASSET),
    ("  D deploy",        D_ASSET / "fg2_nupf_a2_m2_deploy.py"),
    ("  D M2 source",     D_ASSET / "m2_arm.py"),
    ("  D model0",        D_ASSET / "fg2_nupf_a2_m2_models" / "model_fold0.txt"),
    ("  D model4",        D_ASSET / "fg2_nupf_a2_m2_models" / "model_fold4.txt"),
    ("WARP_ASSET",        WARP_ASSET),
    ("  deploy_warp",     WARP_ASSET / "deploy_warp.py"),
    ("SDF_ASSET",         SDF_ASSET),
    ("  code/config",     SDF_CODE / "config" / "cnn_sdf_config.py"),
    ("  code/src",        SDF_CODE / "src" / "dataset.py"),
    ("  fold_0_best.pth", SDF_WEIGHT / "fold_0_best.pth"),
    ("  fold_4_best.pth", SDF_WEIGHT / "fold_4_best.pth"),
    ("SDF351_ASSET",      SDF351_ASSET),
    ("  v351 code",       SDF351_CODE / "src" / "dataset.py"),
    ("  v351 fold_0",     SDF351_WEIGHT / "fold_0_best.pth"),
    ("  v351 fold_4",     SDF351_WEIGHT / "fold_4_best.pth"),
]:
    print(("OK   " if Path(_p).exists() else "⚠ MISSING ") + f"{_n} = {_p}")

from numba import cuda
print("cuda.is_available():", cuda.is_available())
assert cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"



# ===== アーム1: full249(LGB 5fold 平均) / アーム2: WARP(bundle 5fold 平均) =====
# 土台: exp249 提出NB(= チームメイト rogii-full249-warp-v001.py)。パスは config セルの変数を参照。
import importlib, json, shutil, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

T0 = time.time()


def materialize_source(asset_root, name):
    """/kaggle/input は read-only なので /tmp に写してから import する。"""
    src = Path(asset_root) / name
    assert src.exists(), f"{name} not found: {src}"
    if str(src).startswith("/kaggle/input/"):
        dst_dir = Path("/tmp/rogii_sources"); dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / name; shutil.copy2(src, dst); return dst
    return src


def configure_feature_env(manifest):
    fe = manifest.get("public_train19_feature_env", {})
    if not isinstance(fe, dict):
        fe = {}
    defaults = {"LIKPF_MSEED": 8, "MULTISCALE": 0, "POSTERIOR": 0, "DIPFUSE": 0, "TRAJ": 0,
                "LINMDZ": 0, "GRFEATS2": 0, "PMF": 1, "REPSECTION": 0, "SELFCORR": 0,
                "GEOSPECTRUM": 0, "RATEFEAT": 0, "DETERMINISTIC": 0, "EVALCAL": 0,
                "GLOBALDECODE": 0, "GEOPEARSON": 0, "NMODES": 3, "MODESK": 1, "MODECONF": 1,
                "PNS": 48, "PNP": 400}
    for key, value in {**defaults, **fe}.items():
        os.environ[str(key)] = str(value)


def predict_lgb(model_dir, features, test_df, label):
    import lightgbm as lgb
    models = sorted(Path(model_dir).glob("fold*.txt"))
    if len(models) != 5:
        raise RuntimeError(f"{label}: expected 5 folds, found {len(models)}")
    missing = [c for c in features if c not in test_df.columns]
    if missing:
        raise RuntimeError(f"{label}: missing features: {missing[:30]}")
    x = test_df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    pred = np.zeros(len(x), dtype=np.float64)
    for idx, mp in enumerate(models, 1):
        booster = lgb.Booster(model_file=str(mp))
        p = np.asarray(booster.predict(x), dtype=np.float64)
        pred += p / len(models)
        print(f"[predict:{label}] fold={idx}/5 mean={float(np.mean(p)):.6f}", flush=True)
    return pred


rows = []
for hpath in sorted((COMP_DIR / "test").glob("*__horizontal_well.csv")):
    well = hpath.name.split("__")[0]
    hw = pd.read_csv(hpath, usecols=["TVT_input"])
    values = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(float)
    known = np.isfinite(values)
    last = float(values[known][-1])
    rows.extend(
        {"id": f"{well}_{int(i)}", "well": well, "last_tvt": last}
        for i in np.flatnonzero(~known)
    )
test_df = pd.DataFrame(rows)
wells = test_df["well"].astype(str).to_numpy()
last_tvt = test_df["last_tvt"].to_numpy(np.float64)
ids = test_df["id"].astype(str).to_numpy()
uw = np.unique(wells)
print(f"[visible test index] rows={len(test_df)} wells={len(uw)}", flush=True)

if str(WARP_ASSET) not in sys.path:
    sys.path.insert(0, str(WARP_ASSET))
import deploy_warp as warp
import torch

warp_models = warp.load_bundle(WARP_ASSET / "warp_raw_bundle.pt", "cpu")
drift_warp = np.zeros(len(test_df), dtype=np.float32)
for wi, wid in enumerate(uw):
    mask = wells == wid
    hw = pd.read_csv(COMP_DIR / "test" / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(COMP_DIR / "test" / f"{wid}__typewell.csv")
    state = warp.build_gr_features_one(hw, tw)
    if state is not None:
        pred_tvt = warp.predict_ensemble(warp_models, state, "cpu")
        drift_warp[mask] = (pred_tvt - state["last_tvt"]).astype(np.float32)
    print(f"[warp] {wi + 1}/{len(uw)} {wid}", flush=True)
print(f"[warp] mean={drift_warp.mean():.6f} std={drift_warp.std():.6f}", flush=True)



# ===== アーム4: CNN-SDF(exp264 = wody_wody GeoSteerNet, 5fold の SDF/seg を平均してから復号)=====
# ★実装の要点(exp264 README §6 / 監査で確定したもの):
#   (a) sys.path は SDF_CODE(= code/)を指す。code/src ではない
#   (b) anchor_tvt は **TVT_input の最後の既知値**から取る。
#       ローカル CV 用の run_oof.py は sample["orig_tvt"](= 真値 TVT 列)から取っているが、
#       test には TVT 列が無く 0 埋めされるため、そのまま持ってくると全井が 0ft に固定される 🔴
#   (c) fold 平均は **SDF/seg の場で** 行ってから復号する(復号後の TVT を平均するのは別物)
#   (d) 復号は argmin(CV 8.083)。同梱 infer.py の既定は viterbi(8.195)なので明示指定する
import sys, time
import numpy as np, pandas as pd, torch
from scipy.signal import savgol_filter

t_sdf = time.time()
if str(SDF351_CODE) not in sys.path:
    sys.path.insert(0, str(SDF351_CODE))

from config.cnn_sdf_config import Config as SdfConfig      # noqa: E402
SdfConfig.TEST_DIR = COMP_DIR / "test"                     # ★自動探索に頼らず明示上書き
SdfConfig.TRAIN_DIR = COMP_DIR / "train"
# Kaggle can allocate a P100 (sm_60), while the current PyTorch wheel only
# contains kernels for sm_70+. Keep that GPU available for the numba HMM and
# run only GeoSteerNet on CPU when the torch binary cannot execute on it.
sdf_device = "cpu"
if torch.cuda.is_available() and os.environ.get("ROGII_FORCE_SDF_CPU", "0") != "1":
    sdf_capability = torch.cuda.get_device_capability(0)
    if sdf_capability >= (7, 0):
        sdf_device = "cuda:0"
    else:
        print(
            f"[sdf] CUDA capability sm_{sdf_capability[0]}{sdf_capability[1]} "
            "is unsupported by this PyTorch build; falling back to CPU",
            flush=True,
        )
SdfConfig.DEVICE = sdf_device

from src.dataset import WellboreSDFDataset                 # noqa: E402
from src.model import GeoSteerNet                              # noqa: E402

print(
    f"[gsn-ensemble] device={sdf_device} decode=dual(vit005,argmin-sg) "
    f"T={SdfConfig.T_SIZE} H={SdfConfig.H_SIZE}",
    flush=True,
)

sdf_models = []
for family, weight_root in (("v31", SDF_WEIGHT), ("v351", SDF351_WEIGHT)):
    for f in range(SdfConfig.N_FOLDS):
        mp = weight_root / f"fold_{f}_best.pth"
        assert mp.exists(), f"missing {mp}"
        m = GeoSteerNet().to(sdf_device)
        m.output_type = ["inference"]
        m.load_state_dict(torch.load(mp, map_location=sdf_device, weights_only=True))
        m.eval()
        sdf_models.append(m)
print(f"[gsn-ensemble] loaded {len(sdf_models)} models (v3.1=5, v3.51=5)", flush=True)


_abs_diff_cache = {}


def _abs_diff(size):
    if size not in _abs_diff_cache:
        index = np.arange(size, dtype=np.float32)
        _abs_diff_cache[size] = np.abs(index[:, None] - index[None, :])
    return _abs_diff_cache[size]


def _viterbi(cost, anchor_t_idx, h_h, penalty=0.05):
    rows, cols = cost.shape
    dp = np.full((rows, cols), 1e9, dtype=np.float32)
    pointer = np.zeros((rows, cols), dtype=np.int32)
    dp[anchor_t_idx, h_h - 1] = cost[anchor_t_idx, h_h - 1]
    row_index = np.arange(rows)
    distance = _abs_diff(rows)
    for h in range(h_h, cols):
        transition = dp[:, h - 1][None, :] + penalty * distance
        previous = np.argmin(transition, axis=1)
        dp[:, h] = cost[:, h] + transition[row_index, previous]
        pointer[:, h] = previous
    path = np.zeros(cols, dtype=np.int32)
    path[:h_h] = anchor_t_idx
    path[-1] = np.argmin(dp[:, -1])
    for h in range(cols - 1, h_h - 1, -1):
        path[h - 1] = pointer[path[h], h]
    return path


def _map_h_to_original(pred_h, original_len, true_ps, h_step, h_h, h_f, anchor_tvt):
    hist_k = np.arange(h_h, dtype=np.float64)
    hist_centers = true_ps - hist_k * h_step - (h_step - 1) / 2.0
    hist_idx = (h_h - 1 - hist_k).astype(np.int64)
    future_k = np.arange(h_f, dtype=np.float64)
    future_centers = true_ps + 1.0 + future_k * h_step + (h_step - 1) / 2.0
    future_idx = (h_h + future_k).astype(np.int64)
    centers = np.concatenate([hist_centers, future_centers, [float(true_ps)]])
    values = np.concatenate([
        pred_h[np.concatenate([hist_idx, future_idx])],
        [float(anchor_tvt)],
    ])
    order = np.argsort(centers)
    return np.interp(np.arange(original_len, dtype=np.float64), centers[order], values[order])


def _decode_index_path(sample, path, df_w):
    t_tvt = sample["t_seg_tvt"].numpy()
    h_tvt = sample["h_seg_tvt"].numpy()
    true_ps = int(sample["true_ps"].item())
    h_step = int(sample["h_s"].item()) if "h_s" in sample else int(SdfConfig.H_S)
    pred_h = t_tvt[path].astype(np.float64)
    pred_h[: int(SdfConfig.H_H)] = h_tvt[: int(SdfConfig.H_H)]
    anchor_tvt = float(pd.to_numeric(df_w["TVT_input"], errors="coerce").dropna().iloc[-1])
    return _map_h_to_original(
        pred_h, len(df_w), true_ps, h_step, int(SdfConfig.H_H),
        len(pred_h) - int(SdfConfig.H_H), anchor_tvt,
    )


def _smooth_future(pred, true_ps, window=101, poly=3):
    future = pred[true_ps:]
    width = min(window, len(future) if len(future) % 2 else len(future) - 1)
    if width < 5:
        return pred.copy()
    if width % 2 == 0:
        width -= 1
    smoothed = savgol_filter(future, window_length=width, polyorder=min(poly, width - 1))
    smoothed += pred[true_ps] - smoothed[0]
    result = pred.copy()
    result[true_ps:] = smoothed
    return result

sdf_tvt_map = {}                       # id -> CNN-SDF の絶対 TVT
n_skipped = 0
for wi, wid in enumerate(uw):
    wf = COMP_DIR / "test" / f"{wid}__horizontal_well.csv"
    tf = COMP_DIR / "test" / f"{wid}__typewell.csv"
    if not (wf.exists() and tf.exists()):
        n_skipped += 1
        continue
    df_w = pd.read_csv(wf)
    if "TVT_input" not in df_w.columns or df_w["TVT_input"].notna().sum() == 0:
        n_skipped += 1
        continue

    sample = WellboreSDFDataset(well_files=[wf], is_train=False)[0]
    batch = {k: (v.unsqueeze(0).to(sdf_device) if torch.is_tensor(v) else v)
             for k, v in sample.items()}
    with torch.no_grad():
        outs = [mm(batch) for mm in sdf_models]
    sdf_field = np.mean([o["sdf"][0, 0].float().cpu().numpy() for o in outs], axis=0)   # (c)
    seg_field = np.mean([o["seg"][0, 0].float().cpu().numpy() for o in outs], axis=0)

    # Match the canonical local GSN-ensemble reproduction exactly: average all
    # ten maps, decode abs(SDF) with penalty 0.05, and average that path with
    # a future-only SG-smoothed argmin(abs(SDF)) path. seg is intentionally not
    # used by the selected Viterbi profile (seg_w=0).
    argmin_idx = np.argmin(np.abs(sdf_field), axis=0)
    vit005_idx = _viterbi(
        np.abs(sdf_field).astype(np.float32),
        int(sample["anchor_t_idx"].item()),
        int(SdfConfig.H_H),
        penalty=0.05,
    )
    pred_vit = _decode_index_path(sample, vit005_idx, df_w)
    pred_arg = _decode_index_path(sample, argmin_idx, df_w)
    pred_argsg = _smooth_future(pred_arg, int(sample["true_ps"].item()), 101, 3)
    pred_full = 0.5 * pred_vit + 0.5 * pred_argsg

    ev_idx = np.flatnonzero(df_w["TVT_input"].isna().to_numpy())
    for idx in ev_idx:
        v = float(pred_full[idx])
        if np.isfinite(v):
            sdf_tvt_map[f"{wid}_{int(idx)}"] = v
    if (wi + 1) % 20 == 0:
        print(f"[gsn-ensemble] {wi+1}/{len(uw)} wells ({time.time()-t_sdf:.0f}s)", flush=True)

# ---- drift 空間へ: drift_sdf = TVT_sdf − last_tvt。欠けは persistence(drift=0)----
sdf_tvt = np.array([sdf_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
n_missing_sdf = int(np.isnan(sdf_tvt).sum())
drift_sdf = np.where(np.isnan(sdf_tvt), 0.0, sdf_tvt - last_tvt).astype(np.float32)
print(f"[gsn-ensemble] drift mean={drift_sdf.mean():.4f} std={drift_sdf.std():.4f} "
      f"| persistence 代替 {n_missing_sdf}/{len(ids)} 行 ({100*n_missing_sdf/len(ids):.2f}%) "
      f"| skip井 {n_skipped} | {time.time()-t_sdf:.0f}s", flush=True)
assert n_missing_sdf < 0.25 * len(ids), "🔴 CNN-SDF の欠損が多すぎる(id 形式/パスの不一致を疑う)"

# HMM が GPU を大きく使うので、ここで解放しておく
del sdf_models
if torch.cuda.is_available():
    torch.cuda.empty_cache()



# ===== HMM 実装(exp224: hmm2_gpu の prep/tables + hmm2_cuda 融合カーネル)=====
"""
exp224: exp223 の HMM forward-backward スムーサーを PyTorch でベクトル化(MPS ローカル / CUDA Kaggle 両対応)。

方針(GPU化がPFと同様に可能な理由):
- P(位置格子)は band_pad=150/step0.20 支配で全wellほぼ一定 =1502 → 格子は [B,P,R] で P パディング不要。
- 各時刻の更新は「rate混合(帯行列 log-matmul)」+「位置シフト(5-tap gather+logsumexp)」+ emission の
  密ステンシル演算 → GPUで格子(P×R≈6万セル)を一括並列。時刻Tのみ逐次。
- 遷移テーブル(logM, b0, lp)は格子値に依らず t だけの関数 → 前計算。

v0(このファイル): B=1、alpha[T,P,R] 全保持(1-2.5GB, MPS/T4で可)。CPU hmm2 と CV等価を検証する土台。
数値: メッセージは f32(CPU と同じ)、テーブルは numpy f64 で作り f32 化(CPU=「f32メッセージ+f64スカラ」に一致)。
"""
import numpy as np
import torch

NEG = -1.0e18


def _prep(hw, tw, step=0.20, n_rates=41, rate_span=0.10, sig_r=0.002, sig_p=0.02,
          df=4.0, emission="gauss", lam=1.0, sigma_mode="std", start_sig=0.75,
          r0_sig=0.01, band_pad=150.0, mom=0.998, rate_center="zero"):
    """run_hmm2(hmm2_cpu) の numpy 前処理を逐語再現し、FB に渡す配列/定数を返す。"""
    # ★sigma_mode は "std"(a=1,b=0 の無較正 + gs=std)しか実装していない。
    #   "mad"(affine 較正)を渡しても黙って std で走るため、sweep が「振ったつもりで振れていない」事故になる。
    if sigma_mode != "std":
        raise NotImplementedError(f'_prep は sigma_mode="std" のみ実装(渡された値: {sigma_mode!r})。'
                                  'affine 較正版が要るなら hmm2_cpu.run_hmm2 の mad 分岐を移植すること')
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr = tw["GR"].ffill().bfill().to_numpy(float)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return None

    # --- prefix_stats(GR affine + ir) と gs(sigma_mode="std") ---
    ktvt = kn["TVT_input"].to_numpy(float)
    tw_at_k = np.interp(ktvt, tw_tvt, tw_gr)
    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values); dzz = np.diff(tail["Z"].values); dmm = np.diff(tail["MD"].values)
    m = dmm > 0
    ir = float(np.median((dt + dzz)[m] / dmm[m])) if m.sum() >= 3 else 0.0

    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10., 60.))
    a_use, b_use = 1.0, 0.0

    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"])
    gmin = max(tw_tvt.min() - 40.0, last_tvt - band_pad)
    gmax = min(tw_tvt.max() + 40.0, last_tvt + band_pad)
    grid = np.arange(gmin, gmax + step, step)
    gr_grid = a_use * np.interp(grid, tw_tvt, tw_gr) + b_use

    md = ev["MD"].to_numpy(float)
    z = ev["Z"].to_numpy(float)
    gr = hw["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(float)[ev.index]
    dm = np.maximum(np.diff(np.concatenate([[float(last["MD"])], md])), 1.0)
    dz = np.diff(np.concatenate([[float(last["Z"])], z]))

    zsc = (gr[:, None] - gr_grid[None, :]) / gs
    if emission == "t":
        em = (-0.5 * (df + 1.0) * np.log1p(zsc ** 2 / df)).astype(np.float32)
    else:
        em = (-0.5 * np.minimum(zsc ** 2, 600.0)).astype(np.float32)

    if rate_center == "zero":
        span = max(rate_span, abs(ir) + 0.04)
        rates = np.linspace(-span, span, n_rates)
    else:
        span = rate_span
        rates = ir + np.linspace(-span, span, n_rates)
    start_p = float((last_tvt - gmin) / step)

    return dict(em=em, dm=dm, dz=dz, grid=grid.astype(np.float64), rates=rates.astype(np.float64),
                sp=float(step), sig_r=float(sig_r), sig_p=float(sig_p), start_p=start_p,
                start_sig=float(start_sig), r0=float(ir), r0_sig=float(r0_sig), lam=float(lam),
                mom=float(mom), ev_index=ev.index.values, n_full=len(hw),
                tvt_input=hw["TVT_input"].to_numpy(float))


def _build_tables(S):
    """遷移テーブル logM_all[T,R,R], b0_all[T,R], lp_all[T,R,5] を numpy(f64)で前計算。
    CPU _hmm2_fb の per-step lrk / b0 / lp と数式一致(OU の tot>0.9 クリップ, spe 床込み)。"""
    dm, dz, rates = S["dm"], S["dz"], S["rates"]
    sp, sig_r, sig_p, mom = S["sp"], S["sig_r"], S["sig_p"], S["mom"]
    T, R = len(dm), len(rates)
    sr = rates[1] - rates[0]
    logM = np.full((T, R, R), NEG, np.float64)
    b0 = np.zeros((T, R), np.int64)
    lp = np.zeros((T, R, 5), np.float64)
    ridx = np.arange(R)
    for t in range(T):
        v_r = (sig_r * np.sqrt(dm[t]) / sr) ** 2
        m_r = -(1.0 - mom) * rates * dm[t] / sr            # [R]
        pp = 0.5 * (v_r + m_r); pm = 0.5 * (v_r - m_r)
        pp = np.maximum(pp, 1e-12); pm = np.maximum(pm, 1e-12)
        tot = pp + pm
        big = tot > 0.9
        pp = np.where(big, pp * 0.9 / tot, pp)
        pm = np.where(big, pm * 0.9 / tot, pm)
        mid = 1.0 - pp - pm
        # logM[r, r+1]=log(pp)  ; logM[r,r]=log(mid) ; logM[r,r-1]=log(pm)
        up = ridx[:-1]      # r with r+1 valid
        logM[t, up, up + 1] = np.log(pp[up])
        logM[t, ridx, ridx] = np.log(mid)
        dn = ridx[1:]       # r with r-1 valid
        logM[t, dn, dn - 1] = np.log(pm[dn])
        # position
        spe = sig_p if sig_p > 0.35 * sp else 0.35 * sp
        mu = rates * dm[t] - dz[t]                          # [R]
        b0t = np.floor(mu / sp + 0.5).astype(np.int64)      # [R]
        k = np.arange(5)
        d = (b0t[:, None] - 2 + k[None, :]) * sp - mu[:, None]   # [R,5]
        lpt = -0.5 * (d / spe) ** 2
        lpt = lpt - _lse_np(lpt, axis=1, keepdims=True)     # normalize over k
        b0[t] = b0t; lp[t] = lpt
    return logM, b0, lp


def _lse_np(a, axis, keepdims=False):
    mx = np.max(a, axis=axis, keepdims=True)
    out = mx + np.log(np.sum(np.exp(a - mx), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _fb_torch(S, logM_all, b0_all, lp_all, device):
    """B=1 forward-backward。alpha[T,P,R] 全保持。mean[T] を返す。"""
    dev = torch.device(device)
    f32 = torch.float32
    em = torch.from_numpy(S["em"]).to(dev, f32)              # [T,P]
    grid = torch.from_numpy(S["grid"]).to(dev, f32)          # [P]
    rates = S["rates"]
    T, P = em.shape
    R = len(rates)
    lam = S["lam"]
    logM = torch.from_numpy(logM_all).to(dev, f32)           # [T,R,R]
    b0 = torch.from_numpy(b0_all).to(dev)                    # [T,R] long
    lp = torch.from_numpy(lp_all).to(dev, f32)               # [T,R,5]

    p_idx = torch.arange(P, device=dev).view(P, 1, 1)        # [P,1,1]
    koff = torch.arange(5, device=dev).view(1, 1, 5)         # [1,1,5]

    # --- init A0[P,R] ---
    dpos = (torch.arange(P, device=dev, dtype=f32) - S["start_p"]) * S["sp"]
    lp0 = -0.5 * (dpos / S["start_sig"]) ** 2                # [P]
    skip = lp0 < -60.0
    rate_term = -0.5 * ((torch.from_numpy(rates).to(dev, f32) - S["r0"]) / S["r0_sig"]) ** 2  # [R]
    A = lp0[:, None] + rate_term[None, :]                    # [P,R]
    A = torch.where(skip[:, None], torch.full_like(A, NEG), A)

    alpha = torch.empty((T, P, R), device=dev, dtype=f32)

    # ---------- forward ----------
    for t in range(T):
        # rate mix: tmp[p,r2] = logsumexp_r (A[p,r] + logM[t,r,r2])
        tmp = torch.logsumexp(A.unsqueeze(-1) + logM[t].unsqueeze(0), dim=1)   # [P,R]
        # position shift: src p1 = p2 - (b0-2+k)
        shifts = b0[t].view(1, R, 1) - 2 + koff              # [1,R,5]
        src = p_idx - shifts                                 # [P,R,5]
        valid = (src >= 0) & (src < P)
        src_cl = src.clamp(0, P - 1)
        gathered = torch.gather(tmp.unsqueeze(-1).expand(P, R, 5), 0, src_cl)  # [P,R,5]
        val = gathered + lp[t].unsqueeze(0)                  # + lp[r2,k]
        val = val.masked_fill(~valid, NEG)
        cur = torch.logsumexp(val, dim=2) + lam * em[t].unsqueeze(-1)          # [P,R]
        A = cur
        alpha[t] = cur

    # ---------- backward ----------
    mean = torch.empty(T, device=dev, dtype=f32)
    beta = torch.zeros((P, R), device=dev, dtype=f32)
    logjoint = torch.logsumexp(alpha[T - 1] + beta, dim=-1)  # [P]
    mean[T - 1] = (torch.softmax(logjoint, dim=-1) * grid).sum()
    for t in range(T - 1, 0, -1):
        contrib = lam * em[t].unsqueeze(-1) + beta           # [P,R] (em at p2)
        shifts = b0[t].view(1, R, 1) - 2 + koff              # [1,R,5]
        src2 = p_idx + shifts                                # [P,R,5] p2 = p1 + shift
        valid = (src2 >= 0) & (src2 < P)
        src2_cl = src2.clamp(0, P - 1)
        gathered = torch.gather(contrib.unsqueeze(-1).expand(P, R, 5), 0, src2_cl)  # [P,R,5]
        val = gathered + lp[t].unsqueeze(0)
        val = val.masked_fill(~valid, NEG)
        btmp = torch.logsumexp(val, dim=2)                   # [P,R]
        # rate: bcur[p,r] = logsumexp_r2 (btmp[p,r2] + logM[t,r,r2])
        bcur = torch.logsumexp(btmp.unsqueeze(1) + logM[t].unsqueeze(0), dim=2)     # [P,R]
        beta = bcur
        logjoint = torch.logsumexp(alpha[t - 1] + beta, dim=-1)
        mean[t - 1] = (torch.softmax(logjoint, dim=-1) * grid).sum()

    return mean.detach().to("cpu").numpy().astype(np.float64)


def run_hmm2_gpu(hw, tw, device="mps", **cfg):
    S = _prep(hw, tw, **cfg)
    out = hw["TVT_input"].to_numpy(float).copy()
    if S is None:
        return dict(pred=out)
    logM_all, b0_all, lp_all = _build_tables(S)
    mean = _fb_torch(S, logM_all, b0_all, lp_all, device)
    out[S["ev_index"]] = mean
    return dict(pred=out, mean_eval=mean, ev_index=S["ev_index"])


# =====================================================================
# v1: batched forward-backward (ragged T via identity-pad, ragged P via per-well Pw mask)
# =====================================================================
def _identity_pad_tables(S, T_max, R):
    """1井の実テーブル(_build_tables)を T_max まで恒等遷移で右パッド。
    恒等ステップ: rate=対角のみ0, pos=k2(shift0)のみ0, em=0 → メッセージ不変(短井の余剰ステップを無害化)。"""
    logM, b0, lp = _build_tables(S)               # [Tw,R,R],[Tw,R],[Tw,R,5]
    Tw = logM.shape[0]
    LM = np.full((T_max, R, R), NEG, np.float64)
    LM[:Tw] = logM
    if Tw < T_max:
        idx = np.arange(R)
        LM[Tw:, idx, idx] = 0.0                    # identity rate kernel
    B0 = np.zeros((T_max, R), np.int64); B0[:Tw] = b0
    LP = np.full((T_max, R, 5), NEG, np.float64); LP[:Tw] = lp
    if Tw < T_max:
        LP[Tw:, :, 2] = 0.0                        # delta at k=2 => shift 0
    return LM, B0, LP, Tw


def _fb_torch_batch(S_list, device):
    """B井を一括で forward-backward。各井の mean(長さ Tw)を list で返す。alpha[T_max,B,P_max,R] 全保持。"""
    dev = torch.device(device); f32 = torch.float32
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]

    em = np.zeros((B, T_max, P_max), np.float32)   # 0=時刻パッド(emission無), 位置パッドは後で NEG
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int64)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    start_p = np.zeros(B, np.float32); r0 = np.zeros(B, np.float32)
    rates_np = np.empty((B, R), np.float64)        # ★rates は井ごと(span=max(rate_span,|ir|+0.04))
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0; LP[b] = lpp
        em[b, :, Pw[b]:] = NEG                      # 位置パッド(p>=Pw)は全 t で NEG
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        start_p[b] = S["start_p"]; r0[b] = S["r0"]
        rates_np[b] = S["rates"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]
    rates = torch.from_numpy(rates_np).to(dev, f32)   # [B,R]

    em = torch.from_numpy(em).to(dev, f32)         # [B,T,P]
    LM = torch.from_numpy(LM).to(dev, f32)         # [B,T,R,R]
    B0 = torch.from_numpy(B0).to(dev)              # [B,T,R]
    LP = torch.from_numpy(LP).to(dev, f32)         # [B,T,R,5]
    grid = torch.from_numpy(grid).to(dev, f32)     # [B,P]
    Pw_t = torch.tensor(Pw, device=dev).view(B, 1, 1, 1)
    p_idx = torch.arange(P_max, device=dev).view(1, P_max, 1, 1)
    koff = torch.arange(5, device=dev).view(1, 1, 1, 5)

    # init A0[B,P,R]
    pcol = torch.arange(P_max, device=dev, dtype=f32).view(1, P_max)
    dpos = (pcol - torch.from_numpy(start_p).to(dev, f32).view(B, 1)) * sp      # [B,P]
    lp0 = -0.5 * (dpos / start_sig) ** 2
    skip = lp0 < -60.0
    rate_term = -0.5 * ((rates - torch.from_numpy(r0).to(dev, f32).view(B, 1)) / r0_sig) ** 2  # [B,R] ★per-well rates
    A = lp0[:, :, None] + rate_term[:, None, :]                                 # [B,P,R]
    ppad = torch.arange(P_max, device=dev).view(1, P_max) >= Pw_t.view(B, 1)    # [B,P]
    A = torch.where((skip | ppad)[:, :, None], torch.full_like(A, NEG), A)

    alpha = torch.empty((T_max, B, P_max, R), device=dev, dtype=f32)

    def pos_gather(src_field, b0t, add_field):
        """src_field[B,P,R] を per-column shift で 5-tap gather。add_field[B,P] を最後に足す。forward用(src=p2-shift)。"""
        shifts = b0t.view(B, 1, R, 1) - 2 + koff              # [B,1,R,5]
        src = p_idx - shifts                                  # [B,P,R,5]
        valid = (src >= 0) & (src < Pw_t)
        src_cl = src.clamp(0, P_max - 1)
        g = torch.gather(src_field.unsqueeze(-1).expand(B, P_max, R, 5), 1, src_cl)
        return g, valid

    # ---------- forward ----------
    for t in range(T_max):
        tmp = torch.logsumexp(A.unsqueeze(-1) + LM[:, t].unsqueeze(1), dim=2)   # [B,P,R]
        g, valid = pos_gather(tmp, B0[:, t], None)
        val = (g + LP[:, t].unsqueeze(1)).masked_fill(~valid, NEG)
        cur = torch.logsumexp(val, dim=3) + lam * em[:, t].unsqueeze(-1)        # [B,P,R]
        A = cur; alpha[t] = cur

    # ---------- backward ----------
    mean = torch.empty((T_max, B), device=dev, dtype=f32)
    var = torch.empty((T_max, B), device=dev, dtype=f32)

    def readout(t, beta):
        lj = torch.logsumexp(alpha[t] + beta, dim=-1)         # [B,P]
        w = torch.softmax(lj, dim=-1)                         # [B,P]
        m = (w * grid).sum(-1)
        v = (w * grid ** 2).sum(-1) - m ** 2
        mean[t] = m; var[t] = v

    beta = torch.zeros((B, P_max, R), device=dev, dtype=f32)
    readout(T_max - 1, beta)
    for t in range(T_max - 1, 0, -1):
        contrib = lam * em[:, t].unsqueeze(-1) + beta         # [B,P,R]
        shifts = B0[:, t].view(B, 1, R, 1) - 2 + koff         # [B,1,R,5]
        src2 = p_idx + shifts                                 # p2 = p1 + shift
        valid = (src2 >= 0) & (src2 < Pw_t)
        src2_cl = src2.clamp(0, P_max - 1)
        g = torch.gather(contrib.unsqueeze(-1).expand(B, P_max, R, 5), 1, src2_cl)
        btmp = torch.logsumexp((g + LP[:, t].unsqueeze(1)).masked_fill(~valid, NEG), dim=3)  # [B,P,R]
        bcur = torch.logsumexp(btmp.unsqueeze(2) + LM[:, t].unsqueeze(1), dim=3)             # [B,P,R]
        beta = bcur
        readout(t - 1, beta)

    mean = mean.detach().to("cpu").numpy()
    std = np.sqrt(np.maximum(var.detach().to("cpu").numpy(), 0.0))
    return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]


def run_batch(hw_tw_list, device="mps", **cfg):
    """[(wid,hw,tw),...] を一括処理。 {wid: dict(pred, mean_eval, std_eval, ev_index)} を返す。"""
    preps, keep = [], []
    for wid, hw, tw in hw_tw_list:
        S = _prep(hw, tw, **cfg)
        if S is not None:
            S["_wid"] = wid; S["_out"] = hw["TVT_input"].to_numpy(float).copy()
            preps.append(S); keep.append(wid)
    if not preps:
        return {}
    res = _fb_torch_batch(preps, device)
    out = {}
    for S, (mean, std) in zip(preps, res):
        o = S["_out"].copy(); o[S["ev_index"]] = mean
        out[S["_wid"]] = dict(pred=o, mean_eval=mean, std_eval=std, ev_index=S["ev_index"])
    return out


# ================= numba.cuda kernels =================
"""
exp224 v2: exp223 HMM forward-backward を numba.cuda 融合カーネルで高速化(PF流儀 = exp180/181)。

設計:
- 井をバッチ [B,P,R]。時刻T のみ逐次(kernel-per-step)。各ステップの P×R 格子更新を全スレッド並列。
- ★forward/backward とも「1ステップ=1融合カーネル」: 出力セル(p2,r2)ごとに 15項(5 pos-tap × 3 rate)を
  直接 gather して logsumexp(中間 tmp バッファ不要=launch/mem 最小)。PF が 1井=1スレッドで T ループを1カーネルに
  畳んだのと同趣旨(HMMは格子 reduction のため kernel-per-step だが融合で launch を最小化)。
- ragged T = 恒等パッド(短井の余剰ステップ無害化), ragged P = per-well Pw マスク。テーブルは f64→f32、メッセージ f32。
- ALPHA[T+1,B,P,R]: ALPHA[0]=init, ALPHA[s+1]=forward step s。marginal(index t)は ALPHA[t+1]+beta[t]。

実速度・full-773 CV等価は Kaggle T4 で測る(ローカルNVIDIA無し)。カーネル論理は verify_cuda.py が
小さな合成ケースで numpy 参照と CUDASIM 突合して検証。
"""
import numpy as np
from numba import cuda
import math

NEG = np.float32(-1.0e18)



def _batch_arrays(S_list):
    """S_list(prep dict list)から batched numpy 配列 + A0 を組む(torch _fb_torch_batch と同一構成)。"""
    B = len(S_list)
    Tw = [len(S["dm"]) for S in S_list]
    Pw = [S["em"].shape[1] for S in S_list]
    R = len(S_list[0]["rates"])
    T_max, P_max = max(Tw), max(Pw)
    sp = S_list[0]["sp"]; lam = S_list[0]["lam"]
    start_sig = S_list[0]["start_sig"]; r0_sig = S_list[0]["r0_sig"]
    # ★rates は井ごと(span=max(rate_span,|ir|+0.04) が ir 依存, 773中27井で 0.11/0.12)。
    #   A0 の rate 事前は必ず S["rates"] を使う(先頭井の格子を流用すると初期dipが誤セルに載る)。

    em = np.zeros((B, T_max, P_max), np.float32)
    LM = np.empty((B, T_max, R, R), np.float32)
    B0 = np.empty((B, T_max, R), np.int32)
    LP = np.empty((B, T_max, R, 5), np.float32)
    grid = np.zeros((B, P_max), np.float32)
    A0 = np.full((B, P_max, R), NEG, np.float32)
    for b, S in enumerate(S_list):
        lm, b0, lpp, tw = _identity_pad_tables(S, T_max, R)
        LM[b] = lm; B0[b] = b0.astype(np.int32); LP[b] = lpp
        em[b, :, Pw[b]:] = NEG
        em[b, :tw, :Pw[b]] = S["em"]
        grid[b, :Pw[b]] = S["grid"]
        # init A0[p,r]
        pcol = np.arange(Pw[b])
        dpos = (pcol - S["start_p"]) * sp
        lp0 = -0.5 * (dpos / start_sig) ** 2
        skip = lp0 < -60.0
        rterm = -0.5 * ((S["rates"].astype(np.float64) - S["r0"]) / r0_sig) ** 2  # [R] ★井ごとの rates
        a0 = lp0[:, None] + rterm[None, :]
        a0[skip, :] = NEG
        A0[b, :Pw[b], :] = a0.astype(np.float32)
    return dict(em=em, LM=LM, B0=B0, LP=LP, grid=grid, A0=A0,
                Pw=np.array(Pw, np.int32), Tw=Tw, B=B, T_max=T_max, P_max=P_max, R=R, lam=np.float32(lam))


# ======================= CUDA kernels =======================
@cuda.jit
def _fwd_kernel(ALPHA, s, LM, B0, LP, em, Pw, lam):
    """ALPHA[s] -> ALPHA[s+1]。cur[b,p2,r2] = lam*em[b,s,p2] + logsumexp_{k,r}(ALPHA[s,b,p1,r]+logM[b,s,r,r2]+lp[b,s,r2,k]),
    p1 = p2-(b0-2+k), r in {r2-1,r2,r2+1}。"""
    idx = cuda.grid(1)
    B, P, R = ALPHA.shape[1], ALPHA.shape[2], ALPHA.shape[3]
    if idx >= B * P * R:
        return
    b = idx // (P * R); rem = idx - b * (P * R); p2 = rem // R; r2 = rem - p2 * R
    pw = Pw[b]
    if p2 >= pw:
        ALPHA[s + 1, b, p2, r2] = NEG
        return
    b0 = B0[b, s, r2]
    m = NEG
    for k in range(5):
        p1 = p2 - (b0 - 2 + k)
        if p1 < 0 or p1 >= pw:
            continue
        lpk = LP[b, s, r2, k]
        for rr in range(r2 - 1, r2 + 2):
            if rr < 0 or rr >= R:
                continue
            v = ALPHA[s, b, p1, rr] + LM[b, s, rr, r2] + lpk
            if v > m:
                m = v
    if m <= -5.0e17:
        ALPHA[s + 1, b, p2, r2] = NEG
        return
    ss = 0.0
    for k in range(5):
        p1 = p2 - (b0 - 2 + k)
        if p1 < 0 or p1 >= pw:
            continue
        lpk = LP[b, s, r2, k]
        for rr in range(r2 - 1, r2 + 2):
            if rr < 0 or rr >= R:
                continue
            ss += math.exp(ALPHA[s, b, p1, rr] + LM[b, s, rr, r2] + lpk - m)
    ALPHA[s + 1, b, p2, r2] = m + math.log(ss) + lam * em[b, s, p2]


@cuda.jit
def _bwd_kernel(beta_in, beta_out, t, LM, B0, LP, em, Pw, lam):
    """bcur[b,p,r] = logsumexp_{r2,k}( logM[b,t,r,r2] + lp[b,t,r2,k] + lam*em[b,t,p2] + beta_in[b,p2,r2] ),
    p2 = p+(b0[r2]-2+k), r2 in {r-1,r,r+1}。beta_out=bcur。"""
    idx = cuda.grid(1)
    B, P, R = beta_in.shape
    if idx >= B * P * R:
        return
    b = idx // (P * R); rem = idx - b * (P * R); p = rem // R; r = rem - p * R
    pw = Pw[b]
    if p >= pw:
        beta_out[b, p, r] = NEG
        return
    m = NEG
    for r2 in range(r - 1, r + 2):
        if r2 < 0 or r2 >= R:
            continue
        lmv = LM[b, t, r, r2]
        b0 = B0[b, t, r2]
        for k in range(5):
            p2 = p + (b0 - 2 + k)
            if p2 < 0 or p2 >= pw:
                continue
            v = lmv + LP[b, t, r2, k] + lam * em[b, t, p2] + beta_in[b, p2, r2]
            if v > m:
                m = v
    if m <= -5.0e17:
        beta_out[b, p, r] = NEG
        return
    ss = 0.0
    for r2 in range(r - 1, r + 2):
        if r2 < 0 or r2 >= R:
            continue
        lmv = LM[b, t, r, r2]
        b0 = B0[b, t, r2]
        for k in range(5):
            p2 = p + (b0 - 2 + k)
            if p2 < 0 or p2 >= pw:
                continue
            ss += math.exp(lmv + LP[b, t, r2, k] + lam * em[b, t, p2] + beta_in[b, p2, r2] - m)
    beta_out[b, p, r] = m + math.log(ss)


@cuda.jit
def _logjoint_kernel(ALPHA, ai, beta, logjoint, Pw):
    """logjoint[b,p] = logsumexp_r( ALPHA[ai,b,p,r] + beta[b,p,r] )。p>=Pw は NEG。"""
    idx = cuda.grid(1)
    B, P = logjoint.shape
    R = beta.shape[2]
    if idx >= B * P:
        return
    b = idx // P; p = idx - b * P
    if p >= Pw[b]:
        logjoint[b, p] = NEG
        return
    m = NEG
    for r in range(R):
        v = ALPHA[ai, b, p, r] + beta[b, p, r]
        if v > m:
            m = v
    ss = 0.0
    for r in range(R):
        ss += math.exp(ALPHA[ai, b, p, r] + beta[b, p, r] - m)
    logjoint[b, p] = m + math.log(ss)


@cuda.jit
def _readout_kernel(logjoint, grid, mean_out, var_out, ti, Pw):
    """1スレッド=1井。softmax_p(logjoint)・加重平均/分散 → mean_out[ti,b], var_out[ti,b]。"""
    b = cuda.grid(1)
    if b >= logjoint.shape[0]:
        return
    pw = Pw[b]
    m = NEG
    for p in range(pw):
        if logjoint[b, p] > m:
            m = logjoint[b, p]
    Z = 0.0
    for p in range(pw):
        Z += math.exp(logjoint[b, p] - m)
    s1 = 0.0; s2 = 0.0
    for p in range(pw):
        w = math.exp(logjoint[b, p] - m) / Z
        g = grid[b, p]
        s1 += w * g; s2 += w * g * g
    mean_out[ti, b] = s1
    var_out[ti, b] = s2 - s1 * s1


# ======================= host driver =======================
def run_batch_cuda(S_list, tpb=128):
    A = _batch_arrays(S_list)
    B, T, P, R = A["B"], A["T_max"], A["P_max"], A["R"]
    # ALPHA[0]=init, ALPHA[s+1]=forward step s(1..T は全て kernel が書く)。
    # ★ホスト側に (T+1,B,P,R) を確保して丸ごと H2D すると、**未初期化の ~8GB を毎バケット転送**する
    #   (773井1configで ~940GB の PCIe トラフィック + ホスト RSS 8GB スパイク)。
    #   device 上で確保し、A0 スライスだけ転送する。数値は完全に同一(t>=1 は必ず上書きされる)。
    try:
        d_alpha = cuda.device_array((T + 1, B, P, R), np.float32)
        d_alpha[0].copy_to_device(np.ascontiguousarray(A["A0"]))
    except Exception:   # 万一の numba API 差異でも 8h ラン全体を落とさない
        ALPHA = np.empty((T + 1, B, P, R), np.float32)
        ALPHA[0] = A["A0"]
        d_alpha = cuda.to_device(ALPHA)
    d_LM = cuda.to_device(A["LM"]); d_B0 = cuda.to_device(A["B0"]); d_LP = cuda.to_device(A["LP"])
    d_em = cuda.to_device(A["em"]); d_grid = cuda.to_device(A["grid"]); d_Pw = cuda.to_device(A["Pw"])
    d_beta = cuda.to_device(np.zeros((B, P, R), np.float32))
    d_beta2 = cuda.device_array((B, P, R), np.float32)
    d_lj = cuda.device_array((B, P), np.float32)
    d_mean = cuda.device_array((T, B), np.float32)
    d_var = cuda.device_array((T, B), np.float32)
    lam = A["lam"]
    ncell = B * P * R; blk = (ncell + tpb - 1) // tpb
    nbp = B * P; blk2 = (nbp + tpb - 1) // tpb
    blkB = (B + tpb - 1) // tpb

    for s in range(T):
        _fwd_kernel[blk, tpb](d_alpha, s, d_LM, d_B0, d_LP, d_em, d_Pw, lam)
    # marginal at T-1: ALPHA[T] + beta0
    _logjoint_kernel[blk2, tpb](d_alpha, T, d_beta, d_lj, d_Pw)
    _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, T - 1, d_Pw)
    cur, nxt = d_beta, d_beta2
    for t in range(T - 1, 0, -1):
        _bwd_kernel[blk, tpb](cur, nxt, t, d_LM, d_B0, d_LP, d_em, d_Pw, lam)
        cur, nxt = nxt, cur
        _logjoint_kernel[blk2, tpb](d_alpha, t, cur, d_lj, d_Pw)   # ALPHA[t] + beta[t-1]
        _readout_kernel[blkB, tpb](d_lj, d_grid, d_mean, d_var, t - 1, d_Pw)

    mean = d_mean.copy_to_host(); var = d_var.copy_to_host()
    std = np.sqrt(np.maximum(var, 0.0))
    Tw = A["Tw"]
    return [(mean[:Tw[b], b].astype(np.float64), std[:Tw[b], b].astype(np.float64)) for b in range(B)]


def run_batch(hw_tw_list, tpb=128, **cfg):
    preps = []
    for wid, hw, tw in hw_tw_list:
        S = _prep(hw, tw, **cfg)
        if S is not None:
            S["_wid"] = wid; S["_out"] = hw["TVT_input"].to_numpy(float).copy()
            preps.append(S)
    if not preps:
        return {}
    res = run_batch_cuda(preps, tpb=tpb)
    out = {}
    for S, (mean, std) in zip(preps, res):
        o = S["_out"].copy(); o[S["ev_index"]] = mean
        out[S["_wid"]] = dict(pred=o, mean_eval=mean, std_eval=std, ev_index=S["ev_index"])
    return out



# ===== HMM exp224 GPU fused forward/backward inference. =====
import time
import numpy as np, pandas as pd

HMM_CFG = dict(step=0.20, band_pad=150.0, n_rates=41, rate_span=0.10, sig_r=0.002,
               sig_p=0.02, mom=0.998, lam=1.0, emission="gauss", sigma_mode="std")  # exp224 CV=11.05 の構成
TEST_DIR = COMP_DIR / "test"


def _buckets(preps, budget_gb):
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]["dm"]))
    buckets, cur = [], []
    for i in order:
        cur.append(i)
        Tmax = max(len(preps[j]["dm"]) for j in cur)
        Pmax = max(preps[j]["em"].shape[1] for j in cur)
        if (Tmax + 1) * len(cur) * Pmax * 41 * 4 > budget_gb * 1e9 and len(cur) > 1:
            buckets.append(cur[:-1]); cur = [i]
    if cur:
        buckets.append(cur)
    return buckets


cache_path = os.environ.get("ROGII_LOCAL_HMM_CACHE", "")
if cache_path:
    cache = np.load(cache_path)
    cached = pd.Series(cache["hmm"], index=cache["ids"].astype(str))
    drift_hmm = cached.reindex(ids.astype(str)).to_numpy(np.float32)
    n_missing = int(np.isnan(drift_hmm).sum())
    print(f"[hmm] local smoke cache={cache_path}", flush=True)
else:
    preps = []
    for well in uw:
        hw = pd.read_csv(TEST_DIR / f"{well}__horizontal_well.csv")
        tw = pd.read_csv(TEST_DIR / f"{well}__typewell.csv")
        state = _prep(hw, tw, **HMM_CFG)
        if state is not None:
            state["_wid"] = well
            preps.append(state)

    buckets = _buckets(preps, BUDGET_GB)
    hmm_tvt_map = {}
    for bi, bucket in enumerate(buckets):
        batch = [preps[i] for i in bucket]
        if os.environ.get("ROGII_FORCE_HMM_TORCH_CPU", "0") == "1":
            results = _fb_torch_batch(batch, "cpu")
        else:
            results = run_batch_cuda(batch, tpb=TPB)
        for i, (mean, _std) in zip(bucket, results):
            state = preps[i]
            for idx, value in zip(state["ev_index"], mean):
                if np.isfinite(value):
                    hmm_tvt_map[f"{state['_wid']}_{int(idx)}"] = float(value)
        print(f"[hmm] bucket {bi + 1}/{len(buckets)}", flush=True)
    hmm_tvt = np.asarray([hmm_tvt_map.get(v, np.nan) for v in ids], dtype=np.float64)
    n_missing = int(np.isnan(hmm_tvt).sum())
    drift_hmm = np.where(np.isnan(hmm_tvt), 0.0, hmm_tvt - last_tvt).astype(np.float32)
if n_missing >= 0.25 * len(ids):
    raise RuntimeError(f"HMM missing too many rows: {n_missing}/{len(ids)}")
print(f"[hmm] mean={drift_hmm.mean():.6f} std={drift_hmm.std():.6f} missing={n_missing}", flush=True)



# ===== M2 direct online inference: all 773 training wells are donors. =====
if str(D_ASSET) not in sys.path:
    sys.path.insert(0, str(D_ASSET))
import m2_arm

t_m2 = time.time()
m2_fit = m2_arm.fit(COMP_DIR, models=("M2",), exclude="loo", verbose=True)
m2_map = {}
for wi, hpath in enumerate(sorted((COMP_DIR / "test").glob("*__horizontal_well.csv")), 1):
    wid = hpath.name.split("__", 1)[0]
    result = m2_arm.predict(m2_fit, hpath, "M2")
    event_idx = np.arange(result["s"] + 1, result["s"] + 1 + result["n"], dtype=int)
    if len(event_idx) != len(result["drift"]):
        raise RuntimeError(f"M2 row mismatch: {wid}")
    for idx, value in zip(event_idx, result["drift"]):
        m2_map[f"{wid}_{int(idx)}"] = float(value)
    if wi % 20 == 0:
        print(f"[M2] {wi}/{len(uw)} wells", flush=True)
drift_m2 = np.asarray([m2_map.get(value, np.nan) for value in ids], dtype=np.float32)
if not np.isfinite(drift_m2).all():
    raise RuntimeError(f"M2 missing rows: {int((~np.isfinite(drift_m2)).sum())}")
print(f"[M2] total={time.time()-t_m2:.2f}s mean={drift_m2.mean():.6f} "
      f"std={drift_m2.std():.6f}", flush=True)

# ===== STRIDE and fold-matched enhanced FG2-NUPF-A2-M2 inference. =====
if str(A2_ASSET) not in sys.path:
    sys.path.insert(0, str(A2_ASSET))
if str(FG2_ASSET) not in sys.path:
    sys.path.insert(0, str(FG2_ASSET))
from stride_deploy import predict_stride
from fg2_nupf_a2_m2_deploy import predict_fg2_nupf_a2_m2_geo5

t_stride = time.time()
drift_stride = predict_stride(COMP_DIR, A2_ASSET, ids)
print(f"[STRIDE] total={time.time()-t_stride:.2f}s", flush=True)
t_fg2 = time.time()
drift_fg2_m2, full249_fold_paths = predict_fg2_nupf_a2_m2_geo5(
    COMP_DIR, A2_ASSET, FG2_ASSET, ids,
    drift_warp, drift_hmm, drift_stride, drift_m2,
    model_asset=D_ASSET,
)
print(f"[FG2_NUPF_A2_M2] total={time.time()-t_fg2:.2f}s", flush=True)

arm_matrix = np.vstack([
    drift_fg2_m2,
    drift_sdf,
    drift_warp,
    drift_hmm,
    drift_m2,
]).astype(np.float64)
arm_weights = np.array([W_FG2_M2, W_SDF, W_WARP, W_HMM, W_M2], dtype=np.float64)
drift_raw = arm_weights @ arm_matrix
arm_median = np.median(arm_matrix, axis=0)
arm_spread = np.std(arm_matrix, axis=0)
arm_winsor = np.clip(
    arm_matrix,
    arm_median - WINSOR_KAPPA * arm_spread,
    arm_median + WINSOR_KAPPA * arm_spread,
)
drift_winsor = arm_weights @ arm_winsor
drift_cubic = (
    CUBIC_COEF[0] * drift_winsor
    + CUBIC_COEF[1] * drift_winsor * np.abs(drift_winsor)
    + CUBIC_COEF[2] * drift_winsor**3
)
drift_final = drift_cubic.astype(np.float32)
tvt = last_tvt + drift_final

print("=== arm drift statistics ===")
for nm, d, w in [
    ("fg2_m2", drift_fg2_m2, W_FG2_M2),
    ("gsn_ensemble", drift_sdf, W_SDF),
    ("warp", drift_warp, W_WARP),
    ("hmm", drift_hmm, W_HMM),
    ("m2", drift_m2, W_M2),
    ("raw", drift_raw, 1.0),
    ("winsor", drift_winsor, 1.0),
    ("cubic", drift_cubic, 1.0),
]:
    print(f"  {nm:12s} w={w:.4f} mean={float(np.mean(d)):+.4f} "
          f"std={float(np.std(d)):.4f} min={float(np.min(d)):+.2f} "
          f"max={float(np.max(d)):+.2f}", flush=True)

print("=== arm drift correlation(test) ===")
_arms = {"fg2_m2": drift_fg2_m2, "gsn_e": drift_sdf, "warp": drift_warp,
         "hmm": drift_hmm, "m2": drift_m2}
for a in _arms:
    print("  " + a.ljust(8) + " ".join(
        f"{np.corrcoef(_arms[a], _arms[b])[0,1]:6.3f}" for b in _arms
    ), flush=True)

out = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
sample = pd.read_csv(COMP_DIR / "sample_submission.csv")
out = sample[["id"]].merge(out, on="id", how="left")     # ★id 照合(順序貼り付けはしない)
n_na = int(out["tvt"].isna().sum())
if n_na:
    print(f"⚠ sample_submission にあって予測が無い id: {n_na} → 中央値で補完")
    out["tvt"] = out["tvt"].fillna(float(np.nanmedian(tvt)))
assert out["tvt"].isna().sum() == 0
out.to_csv("submission.csv", index=False)
Path("submission_summary.json").write_text(json.dumps({
    "recipe": "D_fg2m2_gsne_warp_hmm_m2_winsor_cubic_noU",
    "formal_outer_crossfit_cv": 6.093587739803292,
    "fullfit_deployment_diagnostic_cv": 6.01356961195807,
    "validation_status": "canonical_target_OOF_and_held_fold_joint_weight_cubic",
    "weight_fg2_m2": W_FG2_M2,
    "weight_gsn_ensemble": W_SDF,
    "weight_warp": W_WARP,
    "weight_hmm": W_HMM,
    "weight_m2": W_M2,
    "winsor_kappa": WINSOR_KAPPA,
    "cubic_coefficients": CUBIC_COEF.tolist(),
    "u_projection": False,
    "rows": int(len(out)),
    "wells": int(test_df["well"].nunique()),
    "private_safe": True,
}, indent=2) + "\n")
print(f"\n[done] wrote submission.csv rows={len(out)} "
      f"| tvt mean={out['tvt'].mean():.3f} std={out['tvt'].std():.3f} | elapsed={time.time()-T0:.0f}s")
print(out.head())
