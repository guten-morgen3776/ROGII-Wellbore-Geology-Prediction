"""
exp227 — GPU(CUDA/T4) 学習+773 honest CV ノート生成器。
warp_cv_lib.py と wid_fold.json を自己完結セルとして埋め込み、train_warp_cv_gpu.ipynb を生成。

  ../exp008/.venv/bin/python build_cv_nb.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = (HERE / "warp_cv_lib.py").read_text()
WID_FOLD = (HERE / "wid_fold.json").read_text()

MD0 = """# exp227 — 純GR WARP を GPU(T4/CUDA) で学習し 773 honest CV を算出

[[exp207]] と**同一の WARP**(SCA-U2Net backbone + typewell cross-attention + dTVT **cumsum 積分** +
純GR **15ch** 特徴 + **同一 recovered_fold** 分割 + EMA)を、ローカル MPS でなく **Kaggle GPU(CUDA)** で
学習し、773井 leak-free **honest CV**(pooled TVT RMSE)を算出する。device は cuda→mps→cpu 自動選択。

## 🗂️ 必要なアタッチ(パスは次の「パス設定」セル1つに集約 — ここだけ直せば済む)
- **コンペデータ(必須)**: `/kaggle/input/competitions/rogii-wellbore-geology-prediction`
  - 使うのは `train/{wid}__horizontal_well.csv` と `train/{wid}__typewell.csv`(train は TVT 正解つき)
- **外部データ/重みのアタッチは不要**。モデル・特徴ビルダー・fold 分割(773井)は全てこのノートに埋め込み済。

## ⚙️ 設定
- **Accelerator = GPU (T4 ×1) を必ずオン**(自動で cuda を選択。CPU/MPS でも動くが遅い)
- 出力(`/kaggle/working/`): `cv_result.json`(CV値) / `oof.npz`(773 OOF予測) / `warp_folds_bundle.pt`(5fold重み)
- 所要: T4 で 5-fold × 100ep ≈ **1.5〜2.5h**(9h 実行制限内)

## 期待値(集計健全性チェック)
- flat persistence pooled = **15.9099**(=exp001。ズレたら集計バグ)
- **raw OOF ≈ 11.31**(exp207 raw=11.3089。CUDA は RNG stream 差で bit一致せず ~±0.1)、ema OOF ≈ 11.46

## 検証済
- 特徴ビルダーは exp204 キャッシュと **bit 一致**(maxΔ=0.0)。学習ロジックは exp207 と同一
  (ローカル train_ablation の all_cumsum が exp207 を pooled 11.3089・全fold bit一致で再現済)。
"""

CFG_CELL = '''# ═══ 🗂️ パス設定(ここだけ直せば全て済む)＋学習設定 ═══
import os, torch
COMP_DIR  = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
TRAIN_DIR = os.path.join(COMP_DIR, "train")
OUT_DIR   = "/kaggle/working"

# 学習設定(exp207 と一致)。素早く配線確認したい時は EPOCHS を小さく。
CFG = dict(epochs=100, batch=8, lmax=2560, lr=1e-3, patience=100, decay=0.999, use_typewell=True)

for p in [COMP_DIR, TRAIN_DIR]:
    print(("OK  " if os.path.exists(p) else "⚠ MISSING  "), p)
print("CUDA available:", torch.cuda.is_available(),
      "| n_train_csv:", len([f for f in os.listdir(TRAIN_DIR) if f.endswith("__horizontal_well.csv")]) if os.path.exists(TRAIN_DIR) else "N/A")
'''

BUILD_CELL = f'''# ═══ fold 分割(exp140 recovered_fold, 773井) を埋め込みから読み、特徴を build ═══
import json
WID_FOLD = json.loads(r\'\'\'{WID_FOLD}\'\'\')
print("split wells:", len(WID_FOLD))
wells, flat = build_features(WID_FOLD, TRAIN_DIR, n_jobs=4)
assert abs(flat - 15.9099) < 0.01, f"flat={{flat}} != 15.9099 → コンペデータ/分割の不一致(集計バグ)"
print("flat persistence OK (=15.9099)")
'''

RUN_CELL = '''# ═══ 5-fold honest 学習 → 773 CV(raw/ema)。T4 で ~1.5-2.5h ═══
result = run_cv(wells, cfg=CFG, save_dir=OUT_DIR)
print("\\n773 honest CV  raw =", round(result["cv_raw"], 4), " ema =", round(result["cv_ema"], 4),
      " | device =", result["device"], " | ", round(result["time_min"], 1), "min")
'''


def cell(src, ctype="code"):
    lines = src.splitlines(keepends=True)
    c = {"cell_type": ctype, "metadata": {}, "source": lines}
    if ctype == "code":
        c["outputs"] = []; c["execution_count"] = None
    return c


nb = {
    "cells": [
        cell(MD0, "markdown"),
        cell(CFG_CELL),
        cell("# ═══ WARP 本体(モデル/特徴/学習: exp204/exp207 忠実移植・device非依存) ═══\n" + LIB),
        cell(BUILD_CELL),
        cell(RUN_CELL),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = HERE / "train_warp_cv_gpu.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB, {len(nb['cells'])} cells)")
