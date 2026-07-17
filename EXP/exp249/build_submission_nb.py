#!/usr/bin/env python3
"""exp249: full249 + WARP + HMM の 3-arm convex blend 提出NB を生成する。

土台 = チームメイトの [rogii-full249-warp-v001.py](rogii-full249-warp-v001.py)(full249 + WARP 2-arm)。
そこに **HMM(exp224 GPU 版, exp235 の batched 初期rate事前バグ修正済み)** を 3本目のアームとして足す。

  EXP/exp008/.venv/bin/python EXP/exp249/build_submission_nb.py
    -> submission_exp249_f249_warp_hmm_nb.ipynb

重みはユーザ指示により **大雑把**(探索なし):  full249 0.60 / warp 0.20 / hmm 0.20
  - honest CV 最適は 0.66/0.15/0.19、推定 LB 最適は warp ~0.20-0.23(warp は public 有利)
  - その中間で丸めた値。`W_F249/W_WARP/W_HMM` を config セルで変えれば済む。

★パスは冒頭の「🗂️ パス設定」セル1つに集約(CLAUDE.md のルール。自動探索なし)。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP224 = HERE.parent / "exp224"

# ---- 検証済み HMM 実装を inline(exp224 の提出NB と同一手順)----
gpu_src = (EXP224 / "hmm2_gpu.py").read_text()
cuda_src = (EXP224 / "hmm2_cuda.py").read_text()
cuda_src = cuda_src.replace(
    "import sys, os\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
    "from hmm2_gpu import _prep, _identity_pad_tables  # noqa  (テーブル生成を共有)\n", "")
assert "from hmm2_gpu import" not in cuda_src, "cross-import が残っている"
# ノートのセルは source file を持たないため njit(cache=True) は no locator available で落ちる
assert "cache=True" not in (gpu_src + cuda_src), "njit cache=True 混入(Kaggleノートで失敗)"
# exp235 で修正した batched 初期rate事前バグ(先頭井の rate 格子流用)が戻っていないこと
assert 'S["rates"].astype(np.float64)' in cuda_src, "🔴 exp235 の rates バグ修正が入っていない"

MD0 = r"""# exp249 — full249 + WARP + **HMM** の 3-arm convex blend(submission)

チームメイトの `rogii-full249-warp-v001.py`(full249 + WARP 0.35 = **public LB 6.761**)に、
**HMM を 3本目のアームとして追加**したもの。[exp242](../exp242/README.md) の誤差相関監査で
**HMM は full249(level ρ 0.472)・WARP(ρ 0.220)の双方から全アーム中もっとも独立**
= blend の上積み源。honest CV では HMM 追加で **−0.22**([[exp249]] §8, P=0.989)。

**重みは大雑把**(ユーザ指示で探索なし): `full249 0.60 / warp 0.20 / hmm 0.20`。
参考: honest CV 最適 0.66/0.15/0.19、推定 public LB 最適 warp ~0.20-0.23(warp は public 有利 LB−CV=−1.89)。
→ その中間で丸めた。変えるなら config セルの `W_F249/W_WARP/W_HMM` だけ直せばよい。

## 🗂️ アタッチが必要な外部データセット

| 用途 | データセット名 | Kaggle 上の絶対パス | 必須 |
|---|---|---|---|
| コンペデータ | rogii-wellbore-geology-prediction | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ 必須 |
| full249 の特徴生成 source + 学習済み5fold | full249yiyu (taka3776toshi) | `/kaggle/input/datasets/taka3776toshi/full249yiyu/full249` | ✅ 必須 |
| WARP の推論コード + 重み(bundle) | rogii-warp-arm-v001 | `/kaggle/input/rogii-warp-arm-v001` | ✅ 必須 |
| HMM | — | **不要**(各井自己完結。実装はこのNBに inline) | — |

★ `full249yiyu` の中身(= ローカル `yiyu_/full249` と同一構造):
`models/fold{1..5}.txt` / `feature_columns.json` / `manifest.json` / `public_xgb_train19_source.py`

- **Accelerator = GPU (T4)** ← 必須(HMM の numba.cuda)。**WARP は CPU 強制**(Kaggle GPU に
  このモデル用 sm80 カーネルが無いため。土台スクリプトの判断を踏襲)。
- 出力: `submission.csv`(id, tvt)。
- 想定時間: full249 特徴生成が支配的(test ~200井)+ WARP CPU + HMM GPU ~10-15分。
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

# ---- ブレンド重み(convex, 合計1)。★大雑把な指定でよい ----
W_F249, W_WARP, W_HMM = 0.60, 0.20, 0.20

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

assert abs(W_F249 + W_WARP + W_HMM - 1.0) < 1e-9, "重みの合計が1でない"
print(f"weights: full249={W_F249}  warp={W_WARP}  hmm={W_HMM}")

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
]:
    print(("OK   " if Path(_p).exists() else "⚠ MISSING ") + f"{_n} = {_p}")

from numba import cuda
print("cuda.is_available():", cuda.is_available())
assert cuda.is_available(), "GPU を ON に(Settings → Accelerator → GPU T4)"
'''

CELL_F249_WARP = r'''# ===== アーム1: full249(LGB 5fold 平均) / アーム2: WARP(bundle 5fold 平均) =====
# 土台: チームメイト rogii-full249-warp-v001.py。パスは config セルの変数を参照する。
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
ids = test_df["id"].astype(str).to_numpy()
hmm_tvt = np.array([hmm_tvt_map.get(i, np.nan) for i in ids], dtype=np.float64)
n_missing = int(np.isnan(hmm_tvt).sum())
drift_hmm = np.where(np.isnan(hmm_tvt), 0.0, hmm_tvt - last_tvt).astype(np.float32)
print(f"[hmm] drift mean={drift_hmm.mean():.4f} std={drift_hmm.std():.4f} "
      f"| persistence 代替 {n_missing}/{len(ids)} 行 ({100*n_missing/len(ids):.2f}%)", flush=True)
assert n_missing < 0.25 * len(ids), "🔴 HMM の欠損が多すぎる(id 形式の不一致を疑う)"
'''

CELL_BLEND = r'''# ===== 3-arm convex blend → submission.csv =====
drift_final = (W_F249 * drift_f249 + W_WARP * drift_warp + W_HMM * drift_hmm).astype(np.float32)
tvt = last_tvt + drift_final

print("=== アーム別 drift 統計 ===")
for nm, d in [("full249", drift_f249), ("warp", drift_warp), ("hmm", drift_hmm), ("blend", drift_final)]:
    print(f"  {nm:8s} mean={float(np.mean(d)):+.4f} std={float(np.std(d)):.4f} "
          f"min={float(np.min(d)):+.2f} max={float(np.max(d)):+.2f}")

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
    "cells": [md(MD0), code(CELL_CFG), code(CELL_F249_WARP), HMM_IMPL,
              code(CELL_HMM_DRIVER), code(CELL_BLEND)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
    "nbformat": 4, "nbformat_minor": 5,
}

txt = json.dumps(nb)
# --- 健全性チェック ---
assert "from hmm2_gpu import" not in txt and "cache=True" not in txt
assert "run_batch_cuda" in txt and "_prep" in txt
# ★CLAUDE.md: 文字列変数を `/` 演算子で使っていないか(Path 型でなければ TypeError)
for v in ["COMP_DIR", "BASE_ASSET", "WARP_ASSET", "FOLD_DIR"]:
    assert f"{v}   = Path(" in txt or f"{v} = Path(" in txt or f"{v}   = BASE_ASSET /" in txt, \
        f"{v} が Path でない(`/` 演算子で落ちる)"
# 自動探索(glob フォールバック / zip 展開)を持ち込んでいないこと
assert "_find_comp" not in txt and "BASE_ASSET_CANDS" not in txt
assert "ensure_fold_dir" not in txt and "zipfile" not in txt, "fold の自動探索/zip 展開が残っている"

out = HERE / "submission_exp249_f249_warp_hmm_nb.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"wrote {out} | cells={len(nb['cells'])}")
