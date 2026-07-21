#!/usr/bin/env python3
"""exp258: Mac で可能な範囲のローカル検証。

  EXP/exp008/.venv/bin/python EXP/exp258/verify_local.py

検証内容(GPU / teammate アセットが無くても出来ること):
  1. 生成カーネルが import できる(cuda.jit の定義は GPU 無しでも通る)
  2. 定数が exp257 の重み・5候補・GEOM_BUNDLES(env 上書き)になっている
  3. find_geom_asset_root が env override で EXP/exp253 を解決する
  4. ★predict_geom_drift を input/test の sample 井で実際に走らせ、10モデル(2seed x 5fold)
     ロード + drift 算出まで通ることを確認(= exp257 と同じ配線検証)
  5. HMM の _prep(GPU 不要部分)が sample 井で走り、driver が使うキーを持つ
  6. アンカーに exp207 WARP が混ざっていない / modelb_v2 には exp207 WARP が渡っている(静的検査)
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KERNEL = HERE / "rogii-exp258-scheme2-exp257anchor-5cand-v001.py"

# ---- env: film_e6 は EXP/exp253 をそのままアセット扱いする ----
os.environ["ROGII_GEOM_ASSET"] = str(ROOT / "EXP" / "exp253")
os.environ["ROGII_HMM_STRICT"] = "0"          # Mac に CUDA 無し
os.environ["DATA_DIR"] = str(ROOT / "input")

spec = importlib.util.spec_from_file_location("exp258_kernel", KERNEL)
K = importlib.util.module_from_spec(spec)
sys.modules["exp258_kernel"] = K
spec.loader.exec_module(K)
print("[1] import OK")

# ---- 2) 定数 ----
assert (K.W_F249, K.W_GEOM, K.W_HMM) == (0.60, 0.20, 0.20), K.W_F249
assert K.TOP4_CANDIDATES == ("sg_prop", "upf_sg_modelb", "upf_level", "modelb_v2", "full249")
assert K.GEOM_BUNDLES == ("warp_film_e6_raw_bundle.pt", "warp_film_e6_s777_raw_bundle.pt"), K.GEOM_BUNDLES
print(f"[2] consts OK  w=({K.W_F249},{K.W_GEOM},{K.W_HMM})  cands={K.TOP4_CANDIDATES}")
print(f"    GEOM_BUNDLES={K.GEOM_BUNDLES}")

# ---- 3) film_e6 ファインダ ----
geom_root = K.find_geom_asset_root()
print(f"[3] find_geom_asset_root -> {geom_root}")

# ---- 4) predict_geom_drift を sample 井で実走 ----
import numpy as np
import pandas as pd

data_root = ROOT / "input"
wells = sorted({p.name.split("__")[0] for p in (data_root / "test").glob("*__horizontal_well.csv")})
print(f"[4] sample wells: {wells}")

rows = []
for w in wells:
    hw = pd.read_csv(data_root / "test" / f"{w}__horizontal_well.csv")
    n_eval = int(hw["TVT_input"].isna().sum()) if "TVT_input" in hw.columns else len(hw)
    rows.append(pd.DataFrame({"well": [w] * n_eval}))
test_df = pd.concat(rows, ignore_index=True)
print(f"    test_df rows={len(test_df)}")

drift_geom = K.predict_geom_drift(geom_root, test_df, data_root)
assert len(drift_geom) == len(test_df)
assert np.isfinite(drift_geom).all(), "非有限値が出た"
for w in wells:
    m = test_df["well"].to_numpy() == w
    print(f"    {w}: drift mean={drift_geom[m].mean():+.3f} std={drift_geom[m].std():.3f} "
          f"min={drift_geom[m].min():+.2f} max={drift_geom[m].max():+.2f}")
assert np.abs(drift_geom).std() > 1e-6, "drift が全ゼロ(モデルが効いていない)"
print("[4] predict_geom_drift OK")

# ---- 5) HMM の _prep(GPU 不要部分)----
hw = pd.read_csv(data_root / "test" / f"{wells[0]}__horizontal_well.csv")
tw = pd.read_csv(data_root / "test" / f"{wells[0]}__typewell.csv")
S = K._prep(hw, tw, **K.HMM_CFG)
assert S is not None
for key in ("dm", "em", "ev_index", "rates", "r0"):
    assert key in S, f"_prep に {key} が無い(driver/kernel が使う)"
print(f"[5] _prep OK  em.shape={S['em'].shape} n_eval={len(S['ev_index'])} rates={len(S['rates'])}")
buckets = K._hmm_buckets([S], K.HMM_BUDGET_GB)
print(f"    _hmm_buckets OK -> {buckets}")

# ---- 6) 静的検査: 2 系統の役割分離 ----
src = KERNEL.read_text(encoding="utf-8")
assert "W_GEOM * geom_pred" in src and "W_GEOM * warp_pred" not in src, "🔴 アンカーに exp207 WARP が混入"
assert "W_WARP" not in src, "🔴 旧 W_WARP が残っている"
assert "test_df, data_root, base_pred, warp_pred, member_asset_root, modelb_asset_root" in src, \
    "🔴 modelb_v2 に渡すのが exp207 warp_pred でない"
anchor_i = src.index("gate_anchor = (")
warp_i = src.index("warp_pred = predict_warp_drift(")
geom_i = src.index("geom_pred = predict_geom_drift(")
assert warp_i < geom_i < anchor_i, "呼び出し順序が想定外"
print("[6] 役割分離 OK: exp207 WARP -> modelb_v2 特徴のみ / film_e6 -> アンカーのみ")

print("\n✅ ローカルで検証可能な範囲は全て PASS")
print("   ⏳ 残り(Kaggle 実行待ち): HMM の run_batch_cuda(GPU 専用)/ 全アセットでの full run")
