#!/usr/bin/env python3
"""exp265: full249 + WARP + HMM + **CNN-SDF(exp264)** の 4-arm convex blend 提出NB を生成する。

土台 = [EXP/exp249/build_submission_nb.py](../exp249/build_submission_nb.py)(3-arm, public LB 6.558)。
そこに **wody_wody の CNN-SDF アーム([exp264](../exp264/README.md), 773 CV 8.083)** を 4本目として足す。

  python3 EXP/exp265/build_submission_nb.py
    -> submission_exp265_4arm_sdf.ipynb

重み(773 honest CV で決定, [sweep_weights.py](sweep_weights.py) / [weights.json](weights.json)):
    full249 0.40 / warp 0.05 / hmm 0.15 / sdf 0.40      → CV 6.7947
  最適解は 0.387/0.063/0.130/0.420 (CV 6.7888) で、0.05 刻みに丸めた値。
  参考: 現行 exp249 の 0.60/0.20/0.20/0.00 は同じ土俵で CV 7.4831 → **−0.688**。

★アームは「実際にデプロイされる版」で重みを合わせている:
    full249 = canonical 249feat LGB 5fold (CV 7.877 / LB 7.093)  ← exp250/exp254 の 259feat 版ではない
    warp    = exp207 raw bundle (CV 11.3089)                      ← exp229 multiseed は LB で負ける(exp262)
    hmm     = exp224 numba.cuda (CV 11.0503)
    sdf     = exp264 = wody_wody kaggle_infer_v3.1 (CV 8.0830, argmin 復号)

★パスは冒頭の「🗂️ パス設定」セル1つに集約(CLAUDE.md のルール。自動探索なし)。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP224 = HERE.parent / "exp224"

# ---- 検証済み HMM 実装を inline(exp249 と同一手順)----
gpu_src = (EXP224 / "hmm2_gpu.py").read_text()
cuda_src = (EXP224 / "hmm2_cuda.py").read_text()
cuda_src = cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n", "")
assert "from hmm2_gpu import" not in cuda_src, "cross-import が残っている"
assert "cache=True" not in (gpu_src + cuda_src), "njit cache=True 混入(Kaggleノートで失敗)"
assert 'S["rates"].astype(np.float64)' in cuda_src, "🔴 exp235 の rates バグ修正が入っていない"

MD0 = r"""# exp265 — full249 + WARP + HMM + **CNN-SDF** の 4-arm convex blend(submission)

[exp249](../exp249/README.md) の 3-arm(public LB **6.558**)に、新チームメイト wody_wody の
**CNN-SDF アーム**([exp264](../exp264/README.md))を 4本目として追加したもの。

CNN-SDF は typewell×水平井を (272×520) の 12ch 画像に組み、UNet で TVT の SDF 場を回帰して
経路を復号するアーム。**773 honest CV 8.0830**(単体2位)でありながら
**ρ_level(full249)=0.516 / ρ(hmm)=0.306 / ρ(warp)=0.421** と既存アームから強く脱相関している
(既存の強アーム同士は 0.76–0.81)。

## ブレンド重み(773 honest CV で決定)

| arm | 重み | 単体 773 CV |
|---|---|---|
| full249 (canonical 249feat LGB 5fold) | **0.40** | 7.8770 |
| WARP (exp207 raw bundle) | **0.05** | 11.3089 |
| HMM (exp224 numba.cuda) | **0.15** | 11.0444 |
| **CNN-SDF (exp264, argmin 復号)** | **0.40** | 8.0830 |

- この重みでの **honest CV = 6.7947**(最適 0.387/0.063/0.130/0.420 = 6.7888 を 0.05 刻みに丸めた)
- 同じ土俵での現行 exp249 構成 (0.60/0.20/0.20/0.00) = **7.4831** → **−0.688**
- 井 out-of-bag bootstrap で P(SDF を足した方が良い) ≈ 0.99

## ⚠ 事前に読むべき留保

1. CNN-SDF の重み `fold_k_best.pth` は **その fold の val で最良 epoch を選んだもの**なので、
   CV 8.0830 には**未定量の楽観**が乗っている。ただし [exp264](../exp264/README.md) §6.4/6.6 の
   ハンディキャップ掃引では、単体が 13.8ft まで劣化しても blend 利得は黒字。
2. CV 利得はテールに集中する(上位50井=6.5% が SSE 削減の 87.5%)。52井の public LB では
   実現値がばらつく(模擬で P(改善)=0.913、最悪5%で +0.16)。**LB は測ってから本命に入れること**。
3. 保守的にいくなら config セルの重みを下げる(いずれも実測 773 CV):

   | `W_F249, W_WARP, W_HMM, W_SDF` | CV | 備考 |
   |---|---|---|
   | 0.387, 0.063, 0.130, 0.420 | 6.7888 | CV 最適(SLSQP=grid 一致) |
   | **0.40, 0.05, 0.15, 0.40** | **6.7947** | ★既定(0.05 刻みに丸め) |
   | 0.40, 0.10, 0.15, 0.35 | 6.8130 | やや保守 |
   | 0.40, 0.10, 0.20, 0.30 | 6.8694 | 保守 |
   | 0.45, 0.10, 0.20, 0.25 | 6.9213 | かなり保守 |
   | 0.50, 0.10, 0.20, 0.20 | 6.9951 | 最保守(SDF を 1/2 に) |
   | 0.60, 0.20, 0.20, 0.00 | 7.4831 | 参考: 現行 exp249(LB 6.558) |

## 🗂️ アタッチが必要な外部データセット

| 用途 | データセット名 | Kaggle 上の絶対パス | 必須 |
|---|---|---|---|
| コンペデータ | rogii-wellbore-geology-prediction | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ |
| full249 の特徴生成 source + 5fold | full249yiyu (taka3776toshi) | `/kaggle/input/datasets/taka3776toshi/full249yiyu/full249` | ✅ |
| WARP の推論コード + 重み | rogii-warp-arm-v001 | `/kaggle/input/rogii-warp-arm-v001` | ✅ |
| **CNN-SDF のコード + 5fold 重み** | **(新規)** rogii-cnn-sdf-v31 | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ |
| HMM | — | **不要**(実装はこのNBに inline) | — |

★ **新規に作るデータセット**: ローカルの `wody_wody/kaggle_infer_v3.1/` を**そのままの階層で**
アップロードする(`code/{config,src}` と `weights/fold_{0..4}_best.pth` の2つが必要、約330MB)。
zip でアップロードすると Kaggle 側で自動展開されるが、**入れ子 zip は作らない**こと。
パスが違う場合は config セルの `SDF_ASSET` だけ直せばよい(存在チェックが `⚠ MISSING` を出す)。

- **Accelerator = GPU (T4)** ← 必須(HMM の numba.cuda)。**WARP は CPU 強制**(sm80 カーネル無し)。
  CNN-SDF は GPU が使えれば GPU、無ければ CPU に自動フォールバック(どちらでも数分)。
- 出力: `submission.csv`(id, tvt)。
- 想定時間: full249 の特徴生成が支配的。CNN-SDF は +2〜5分程度。
- ★パスは次の「🗂️ パス設定」セル1つに集約(自動探索なし)。他セルの `/kaggle/input...` 文字列は名残・編集不要。
"""

CELL_CFG = r'''# =========================================================
# 🗂️ パス設定 & 重み  ここだけ直せば全て済む(自動探索なし)
# =========================================================
import os
from pathlib import Path

COMP_DIR   = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
# full249: source + feature_columns + manifest(★ローカル yiyu_/full249 と同一構造)
BASE_ASSET = Path("/kaggle/input/datasets/taka3776toshi/full249yiyu/full249")
FOLD_DIR   = BASE_ASSET / "models"                                        # fold1..5.txt
WARP_ASSET = Path("/kaggle/input/rogii-warp-arm-v001")                    # WARP: deploy_warp.py + warp_raw_bundle.pt
# ★新規: CNN-SDF(exp264 = wody_wody kaggle_infer_v3.1)。code/ と weights/ を持つ階層を指す
SDF_ASSET  = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
SDF_CODE   = SDF_ASSET / "code"                                           # ★sys.path はここ(code/src ではない)
SDF_WEIGHT = SDF_ASSET / "weights"                                        # fold_{0..4}_best.pth

# ---- ブレンド重み(convex, 合計1)。773 honest CV 最適 0.387/0.063/0.130/0.420 を 0.05 刻みに丸めた ----
W_F249, W_WARP, W_HMM, W_SDF = 0.40, 0.05, 0.15, 0.40      # CV 6.7947 (exp249 の 0.60/0.20/0.20/0 は 7.4831)

# ---- CNN-SDF の復号方式: "argmin"(CV 8.083) or "viterbi"(CV 8.195) ----
SDF_DECODE = "argmin"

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
os.environ["DATA_DIR"] = str(COMP_DIR)

assert abs(W_F249 + W_WARP + W_HMM + W_SDF - 1.0) < 1e-9, "重みの合計が1でない"
assert SDF_DECODE in ("argmin", "viterbi")
print(f"weights: full249={W_F249}  warp={W_WARP}  hmm={W_HMM}  sdf={W_SDF} ({SDF_DECODE})")

for _n, _p in [
    ("COMP_DIR",          COMP_DIR),
    ("  test/",           COMP_DIR / "test"),
    ("  sample_submission", COMP_DIR / "sample_submission.csv"),
    ("BASE_ASSET",        BASE_ASSET),
    ("  source.py",       BASE_ASSET / "public_xgb_train19_source.py"),
    ("  feature_columns", BASE_ASSET / "feature_columns.json"),
    ("  manifest",        BASE_ASSET / "manifest.json"),
    ("FOLD_DIR",          FOLD_DIR),
    ("  fold1.txt",       FOLD_DIR / "fold1.txt"),
    ("  fold5.txt",       FOLD_DIR / "fold5.txt"),
    ("WARP_ASSET",        WARP_ASSET),
    ("  deploy_warp.py",  WARP_ASSET / "deploy_warp.py"),
    ("  warp bundle",     WARP_ASSET / "warp_raw_bundle.pt"),
    ("SDF_ASSET",         SDF_ASSET),
    ("  code/config",     SDF_CODE / "config" / "cnn_sdf_config.py"),
    ("  code/src",        SDF_CODE / "src" / "dataset.py"),
    ("  fold_0_best.pth", SDF_WEIGHT / "fold_0_best.pth"),
    ("  fold_4_best.pth", SDF_WEIGHT / "fold_4_best.pth"),
]:
    print(("OK   " if Path(_p).exists() else "⚠ MISSING ") + f"{_n} = {_p}")

from numba import cuda
print("cuda.is_available():", cuda.is_available())
assert cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"
'''

CELL_F249_WARP = r'''# ===== アーム1: full249(LGB 5fold 平均) / アーム2: WARP(bundle 5fold 平均) =====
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


base_features = json.loads((BASE_ASSET / "feature_columns.json").read_text())
manifest = json.loads((BASE_ASSET / "manifest.json").read_text())
configure_feature_env(manifest)
print(f"[asset] base_features={len(base_features)} recipe={manifest.get('recipe')}", flush=True)

# source を import(joblib fork worker から見えるよう sys.modules に登録)
source_path = materialize_source(BASE_ASSET, "public_xgb_train19_source.py")
if str(source_path.parent) not in sys.path:
    sys.path.insert(0, str(source_path.parent))
pub = importlib.import_module("public_xgb_train19_source")
sys.modules["public_xgb_train19_source"] = pub

# ---- 特徴生成(test)----
si, dfield = pub._build_imputers(T0)
test_df = pub._build_full(COMP_DIR / "test", False, si, dfield, T0, "test")
print(f"[features] test_df={test_df.shape}  ({time.time()-T0:.0f}s)", flush=True)

# ---- アーム1: full249(fold1..5 は FOLD_DIR = BASE_ASSET/"models")----
drift_f249 = predict_lgb(FOLD_DIR, base_features, test_df, "base_full249").astype(np.float32)
print(f"[f249] drift mean={drift_f249.mean():.4f} std={drift_f249.std():.4f}", flush=True)

# ---- アーム2: WARP(5fold bundle 平均, CPU 強制)----
if str(WARP_ASSET) not in sys.path:
    sys.path.insert(0, str(WARP_ASSET))
import deploy_warp as warp
import torch

device = "cpu"   # Kaggle GPU にこのモデル用 sm80 カーネルが無い(土台スクリプトの判断を踏襲)
print(f"[warp] device={device}", flush=True)
warp_models = warp.load_bundle(WARP_ASSET / "warp_raw_bundle.pt", device)

wells = test_df["well"].astype(str).to_numpy()
last_tvt = test_df["last_tvt"].to_numpy(np.float64)
ids = test_df["id"].astype(str).to_numpy()
drift_warp = np.zeros(len(test_df), dtype=np.float32)
uw = np.unique(wells)
for wi, wid in enumerate(uw):
    m = wells == wid
    hw = pd.read_csv(COMP_DIR / "test" / f"{wid}__horizontal_well.csv")
    tw = pd.read_csv(COMP_DIR / "test" / f"{wid}__typewell.csv")
    S = warp.build_gr_features_one(hw, tw)
    if S is not None:
        pred_tvt = warp.predict_ensemble(warp_models, S, device)
        drift_warp[m] = (pred_tvt - S["last_tvt"]).astype(np.float32)
    if (wi + 1) % 20 == 0:
        print(f"[warp] {wi+1}/{len(uw)} wells  ({time.time()-T0:.0f}s)", flush=True)
print(f"[warp] drift mean={drift_warp.mean():.4f} std={drift_warp.std():.4f}", flush=True)
'''

CELL_SDF = r'''# ===== アーム4: CNN-SDF(exp264 = wody_wody GeoSteerNet, 5fold の SDF/seg を平均してから復号)=====
# ★実装の要点(exp264 README §6 / 監査で確定したもの):
#   (a) sys.path は SDF_CODE(= code/)を指す。code/src ではない
#   (b) anchor_tvt は **TVT_input の最後の既知値**から取る。
#       ローカル CV 用の run_oof.py は sample["orig_tvt"](= 真値 TVT 列)から取っているが、
#       test には TVT 列が無く 0 埋めされるため、そのまま持ってくると全井が 0ft に固定される 🔴
#   (c) fold 平均は **SDF/seg の場で** 行ってから復号する(復号後の TVT を平均するのは別物)
#   (d) 復号は argmin(CV 8.083)。同梱 infer.py の既定は viterbi(8.195)なので明示指定する
import sys, time
import numpy as np, pandas as pd, torch

t_sdf = time.time()
if str(SDF_CODE) not in sys.path:
    sys.path.insert(0, str(SDF_CODE))

from config.cnn_sdf_config import Config as SdfConfig      # noqa: E402
SdfConfig.TEST_DIR = COMP_DIR / "test"                     # ★自動探索に頼らず明示上書き
SdfConfig.TRAIN_DIR = COMP_DIR / "train"
sdf_device = "cuda:0" if torch.cuda.is_available() else "cpu"
SdfConfig.DEVICE = sdf_device

from src.dataset import WellboreSDFDataset                 # noqa: E402
from src.model import GeoSteerNet, build_viterbi_cost_matrix   # noqa: E402
from src.train import map_h_to_original, viterbi_decode_future  # noqa: E402

print(f"[sdf] device={sdf_device}  decode={SDF_DECODE}  T={SdfConfig.T_SIZE} H={SdfConfig.H_SIZE}", flush=True)

sdf_models = []
for f in range(SdfConfig.N_FOLDS):
    mp = SDF_WEIGHT / f"fold_{f}_best.pth"
    assert mp.exists(), f"missing {mp}"
    m = GeoSteerNet().to(sdf_device)
    m.output_type = ["inference"]
    m.load_state_dict(torch.load(mp, map_location=sdf_device, weights_only=True))
    m.eval()
    sdf_models.append(m)
print(f"[sdf] loaded {len(sdf_models)} folds", flush=True)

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

    if SDF_DECODE == "argmin":
        best_t_idx = np.argmin(np.abs(sdf_field), axis=0)                               # (d)
    else:
        best_t_idx = viterbi_decode_future(
            build_viterbi_cost_matrix(sdf_field, seg_field),
            anchor_t_idx=int(sample["anchor_t_idx"]),
            H_H=SdfConfig.H_H, transition_penalty=0.10)

    t_seg_tvt = sample["t_seg_tvt"].numpy()
    h_seg_tvt = sample["h_seg_tvt"].numpy()
    pred_tvt_H = t_seg_tvt[best_t_idx].copy()
    pred_tvt_H[: SdfConfig.H_H] = h_seg_tvt[: SdfConfig.H_H]

    anchor_tvt = float(df_w["TVT_input"].dropna().iloc[-1])                             # (b) ★
    pred_full = map_h_to_original(
        pred_tvt_H, o_len=len(df_w), h_ps=int(sample["h_ps"]), H_S=int(sample["h_s"]),
        H_H=SdfConfig.H_H, H_F=SdfConfig.H_F, anchor_tvt=anchor_tvt)

    ev_idx = np.flatnonzero(df_w["TVT_input"].isna().to_numpy())
    for idx in ev_idx:
        v = float(pred_full[idx])
        if np.isfinite(v):
            sdf_tvt_map[f"{wid}_{int(idx)}"] = v
    if (wi + 1) % 20 == 0:
        print(f"[sdf] {wi+1}/{len(uw)} wells  ({time.time()-t_sdf:.0f}s)", flush=True)

# ---- drift 空間へ: drift_sdf = TVT_sdf − last_tvt。欠けは persistence(drift=0)----
sdf_tvt = np.array([sdf_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
n_missing_sdf = int(np.isnan(sdf_tvt).sum())
drift_sdf = np.where(np.isnan(sdf_tvt), 0.0, sdf_tvt - last_tvt).astype(np.float32)
print(f"[sdf] drift mean={drift_sdf.mean():.4f} std={drift_sdf.std():.4f} "
      f"| persistence 代替 {n_missing_sdf}/{len(ids)} 行 ({100*n_missing_sdf/len(ids):.2f}%) "
      f"| skip井 {n_skipped} | {time.time()-t_sdf:.0f}s", flush=True)
assert n_missing_sdf < 0.25 * len(ids), "🔴 CNN-SDF の欠損が多すぎる(id 形式/パスの不一致を疑う)"

# HMM が GPU を大きく使うので、ここで解放しておく
del sdf_models
if torch.cuda.is_available():
    torch.cuda.empty_cache()
'''

CELL_HMM_DRIVER = r'''# ===== アーム3: HMM(exp224 GPU 融合カーネル。exp235 の rates バグ修正済み)=====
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


t0 = time.time()
preps = []
for w in uw:                      # full249 側と同じ井集合を使う
    hw = pd.read_csv(TEST_DIR / f"{w}__horizontal_well.csv")
    tw = pd.read_csv(TEST_DIR / f"{w}__typewell.csv")
    S = _prep(hw, tw, **HMM_CFG)
    if S is None:
        print(f"[hmm] prep failed (skip, persistence で代替): {w}")
        continue
    S["_wid"] = w
    preps.append(S)

buckets = _buckets(preps, BUDGET_GB)
print(f"[hmm] {len(preps)} wells, {len(buckets)} buckets "
      f"(sizes {min(len(b) for b in buckets)}-{max(len(b) for b in buckets)})", flush=True)

hmm_tvt_map = {}                  # id -> HMM の絶対 TVT
for bi, b in enumerate(buckets):
    res = run_batch_cuda([preps[i] for i in b], tpb=TPB)
    for i, (mean, std) in zip(b, res):
        S = preps[i]
        for idx, val in zip(S["ev_index"], mean):
            v = float(val)
            if np.isfinite(v):
                hmm_tvt_map[f"{S['_wid']}_{int(idx)}"] = v
    if (bi + 1) % 10 == 0:
        print(f"[hmm] bucket {bi+1}/{len(buckets)}  {time.time()-t0:.0f}s", flush=True)
print(f"[hmm] done: {len(hmm_tvt_map)} preds in {time.time()-t0:.0f}s", flush=True)

# ---- drift 空間へ: drift_hmm = TVT_hmm − last_tvt。欠けは persistence(drift=0)----
hmm_tvt = np.array([hmm_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
n_missing = int(np.isnan(hmm_tvt).sum())
drift_hmm = np.where(np.isnan(hmm_tvt), 0.0, hmm_tvt - last_tvt).astype(np.float32)
print(f"[hmm] drift mean={drift_hmm.mean():.4f} std={drift_hmm.std():.4f} "
      f"| persistence 代替 {n_missing}/{len(ids)} 行 ({100*n_missing/len(ids):.2f}%)", flush=True)
assert n_missing < 0.25 * len(ids), "🔴 HMM の欠損が多すぎる(id 形式の不一致を疑う)"
'''

CELL_BLEND = r'''# ===== 4-arm convex blend → submission.csv =====
drift_final = (W_F249 * drift_f249 + W_WARP * drift_warp
               + W_HMM * drift_hmm + W_SDF * drift_sdf).astype(np.float32)
tvt = last_tvt + drift_final

print("=== アーム別 drift 統計 ===")
for nm, d, w in [("full249", drift_f249, W_F249), ("warp", drift_warp, W_WARP),
                 ("hmm", drift_hmm, W_HMM), ("sdf", drift_sdf, W_SDF),
                 ("blend", drift_final, 1.0)]:
    print(f"  {nm:8s} w={w:.2f} mean={float(np.mean(d)):+.4f} std={float(np.std(d)):.4f} "
          f"min={float(np.min(d)):+.2f} max={float(np.max(d)):+.2f}")

# アーム間の相関(test 上。CV での ρ_level と桁が合っているかの健全性チェック)
print("=== アーム間 drift 相関(test) ===")
_arms = {"f249": drift_f249, "warp": drift_warp, "hmm": drift_hmm, "sdf": drift_sdf}
for a in _arms:
    print("  " + a.ljust(6) + " ".join(f"{np.corrcoef(_arms[a], _arms[b])[0,1]:6.3f}" for b in _arms))

out = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
sample = pd.read_csv(COMP_DIR / "sample_submission.csv")
out = sample[["id"]].merge(out, on="id", how="left")     # ★id 照合(順序貼り付けはしない)
n_na = int(out["tvt"].isna().sum())
if n_na:
    print(f"⚠ sample_submission にあって予測が無い id: {n_na} → 中央値で補完")
    out["tvt"] = out["tvt"].fillna(float(np.nanmedian(tvt)))
assert out["tvt"].isna().sum() == 0
out.to_csv("submission.csv", index=False)
print(f"\n[done] wrote submission.csv rows={len(out)} "
      f"| tvt mean={out['tvt'].mean():.3f} std={out['tvt'].std():.3f} | elapsed={time.time()-T0:.0f}s")
print(out.head())
'''


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


HMM_IMPL = code(
    "# ===== HMM 実装(exp224: hmm2_gpu の prep/tables + hmm2_cuda 融合カーネル)=====\n"
    + gpu_src + "\n\n# ================= numba.cuda kernels =================\n" + cuda_src)

nb = {
    "cells": [md(MD0), code(CELL_CFG), code(CELL_F249_WARP), code(CELL_SDF),
              HMM_IMPL, code(CELL_HMM_DRIVER), code(CELL_BLEND)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
    "nbformat": 4, "nbformat_minor": 5,
}

txt = json.dumps(nb)
# --- 健全性チェック(exp249 のものを踏襲 + 4arm 用に追加) ---
assert "from hmm2_gpu import" not in txt and "cache=True" not in txt
assert "run_batch_cuda" in txt and "_prep" in txt
# ★CLAUDE.md: 文字列変数を `/` 演算子で使っていないか(Path 型でなければ TypeError)
#   代入の右辺が Path(...) か 既知の Path 変数 / ... であることを config セル本文で確認する
import re  # noqa: E402
for v in ["COMP_DIR", "BASE_ASSET", "WARP_ASSET", "FOLD_DIR", "SDF_ASSET", "SDF_CODE", "SDF_WEIGHT"]:
    m = re.search(rf"^{v}\s*=\s*(.+)$", CELL_CFG, re.M)
    assert m, f"{v} の代入が config セルに無い"
    rhs = m.group(1)
    assert rhs.startswith("Path(") or re.match(r"(COMP_DIR|BASE_ASSET|WARP_ASSET|SDF_ASSET)\s*/", rhs), \
        f"{v} が Path でない(`/` 演算子で落ちる): {rhs}"
# 自動探索(glob フォールバック / zip 展開)を持ち込んでいないこと
assert "_find_comp" not in txt and "BASE_ASSET_CANDS" not in txt
assert "ensure_fold_dir" not in txt and "zipfile" not in txt, "fold の自動探索/zip 展開が残っている"
# ★4arm 固有
assert "W_F249 + W_WARP + W_HMM + W_SDF" in txt, "重み合計の assert が 4項になっていない"
# 🔴 test には TVT 列が無く sample["orig_tvt"] は 0 埋め。**コード行で**使っていないこと(注記での言及は可)
_sdf_code_lines = "\n".join(l for l in CELL_SDF.splitlines() if not l.lstrip().startswith("#"))
assert "orig_tvt" not in _sdf_code_lines, "🔴 test に無い真値 TVT 列(orig_tvt)を anchor に使っている"
#   ★引用符/日本語を含むパターンは JSON 化前の生セル文字列に対して検査する
assert 'df_w["TVT_input"].dropna().iloc[-1]' in CELL_SDF, "anchor_tvt が TVT_input 由来でない"
assert "W_SDF * drift_sdf" in CELL_BLEND, "blend に SDF 項が無い"
_src = [("".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in nb["cells"]]
_i_sdf = next(i for i, s in enumerate(_src) if "アーム4: CNN-SDF" in s)
_i_hmm = next(i for i, s in enumerate(_src) if "アーム3: HMM" in s)
assert _i_sdf < _i_hmm, "SDF セルが HMM より後ろ(GPU 解放順が崩れる)"
_i_cfg = next(i for i, s in enumerate(_src) if "🗂️ パス設定" in s)
_i_f249 = next(i for i, s in enumerate(_src) if "アーム1: full249" in s)
assert _i_cfg < _i_f249 < _i_sdf, "セル順序が壊れている(config → f249/warp → sdf)"
# SDF セルは cell2 で定義される uw / ids / last_tvt / test_df に依存する
for _v in ["uw", "ids", "last_tvt"]:
    assert _v in CELL_SDF and _v in CELL_F249_WARP, f"{_v} の定義/参照が噛み合っていない"

out = HERE / "submission_exp265_4arm_sdf.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"wrote {out} | cells={len(nb['cells'])}")
