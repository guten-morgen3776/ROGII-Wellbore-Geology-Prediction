"""
exp229 idea5 — multi-seed WARP を GPU(T4/CUDA)で学習し 773 honest CV を出す Kaggle ノート生成器。
warp_cv_lib_ms.py(exp227 lib + seed_root 対応 + run_multiseed)と wid_fold.json を自己完結セルとして
埋め込み、train_warp_multiseed_gpu.ipynb を生成。

  ../../exp008/.venv/bin/python build_ms_nb.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = (HERE / "warp_cv_lib_ms.py").read_text()
WID_FOLD = (HERE / "wid_fold.json").read_text()

MD0 = """# exp229 idea5 — multi-seed WARP を GPU(T4/CUDA)で学習し 773 honest CV を算出

[[exp207]] の純GR WARP(SCA-U2Net + typewell cross-attn + dTVT **cumsum 積分** + 純GR **15ch** +
**同一 recovered_fold** 分割)を、**複数 seed で独立学習して予測を井ごとに平均**する
(=multi-seed deep ensemble, [[exp229]] 案5)。fold0 プローブ([[exp229]] idea5)で
**seed 間残差相関 ρ=0.768 ≪ 0.95**(= [[exp203]] の PF seed corr 0.966 とは別クラス=脱相関実在)を確認済。

## 🗂️ 必要なアタッチ(パスは次の「パス設定」セル1つに集約 — ここだけ直せば済む)
- **コンペデータ(必須)**: `/kaggle/input/competitions/rogii-wellbore-geology-prediction`
  - 使うのは `train/{wid}__horizontal_well.csv` と `train/{wid}__typewell.csv`(train は TVT 正解つき)
- **外部データ/重みのアタッチは不要**。モデル・特徴ビルダー・fold 分割(773井)は全てこのノートに埋め込み済。

## ⚙️ 設定
- **Accelerator = GPU (T4 ×1) を必ずオン**(自動で cuda 選択。CPU/MPS でも動くが遅い)
- **SEED_ROOTS**(次セル)= 学習する seed のリスト。既定 `[49, 1049, 2049]`(=probe と同 3 seed)。
  - **所要見積り(T4)**: 1 seed の 5-fold×100ep ≈ 1.5〜2.5h → **3 seed ≈ 4.5〜7.5h**(9h 制限内)。
    時間が不安なら `[49, 1049]`(2 seed, ≈3〜5h)に減らす。`MAX_HOURS`(既定8.5)超過分は自動打ち切り。
  - probe と違い **patience=100 = 早期終了なし・全 100ep**(probe の early-stop 由来の seed1049 外れを回避)。
- 出力(`/kaggle/working/`): `multiseed_result.json`(CV) / `oof_multiseed.npz`(per-seed & ensemble OOF) /
  `warp_multiseed_bundle.pt`(S×5 重み, deploy 用)

## 期待値
- flat persistence pooled = **15.9099**(=exp001。ズレたら集計バグ)
- 各 seed の raw CV ≈ **11.3〜11.5**(exp207 raw=11.3089, CUDA は RNG stream 差で ~±0.1)
- **★S=3 ensemble CV < 単 seed**(fold0 probe では現行 deploy 比 −0.39、単seed平均比 −0.78)。
  seed 間 ρ も併記(probe 0.768 と整合するか)。

## この後(ローカルで)
- `oof_multiseed.npz` の `ensemble`(=アーム OOF)を持ち帰り、**PF(exp201)との corr / PF×WARP blend Δ**
  と帯別を算出([[exp229]] 案5 の judge 軸は standalone でなく **blend Δ**, 現行 −1.60)。
- 採否は必ず **pooled 773**([[exp145]] 単一fold罠回避)。
"""

CFG_CELL = '''# ═══ 🗂️ パス設定(ここだけ直せば全て済む)＋学習・seed 設定 ═══
import os, torch
COMP_DIR  = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
TRAIN_DIR = os.path.join(COMP_DIR, "train")
OUT_DIR   = "/kaggle/working"

# ★学習する seed のリスト(probe と同じ 3 seed)。時間が不安なら [49, 1049] に減らす。
SEED_ROOTS = [49, 1049, 2049]
MAX_HOURS  = 8.5   # 経過がこれを超えそうなら残り seed を自動打ち切り(9h 制限保護)

# 学習設定(exp207 と一致。patience=100 = 早期終了なし・全 epochs)。素早い配線確認は EPOCHS を小さく。
CFG = dict(epochs=100, batch=8, lmax=2560, lr=1e-3, patience=100, decay=0.999, use_typewell=True)

for p in [COMP_DIR, TRAIN_DIR]:
    print(("OK  " if os.path.exists(p) else "⚠ MISSING  "), p)
print("CUDA available:", torch.cuda.is_available(), "| SEED_ROOTS:", SEED_ROOTS,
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

RUN_CELL = '''# ═══ multi-seed 学習 → 井ごと seed 平均 → 773 CV(raw-best)。T4 で 3 seed ≈ 4.5-7.5h ═══
result = run_multiseed(wells, seed_roots=SEED_ROOTS, cfg=CFG, save_dir=OUT_DIR, max_hours=MAX_HOURS)
print("\\n=== SUMMARY ===")
print("seed別 CV :", {int(k): round(v,4) for k,v in result["cv_per_seed"].items()})
print("S=%d ensemble CV = %.4f  (単seed平均 %.4f, Δ%.4f)" % (
    len(result["seed_roots"]), result["cv_ensemble"], result["cv_single_mean"],
    result["cv_ensemble"]-result["cv_single_mean"]))
print("累積 ens CV(S=1..):", [round(c,4) for c in result["cum_ens_cv"]])
print("seed間残差 ρ =", round(result["mean_rho"],4), "(probe fold0=0.768 と整合か)")
print("→ oof_multiseed.npz の ensemble を持ち帰り、ローカルで PF corr / blend Δ を算出")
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
        cell("# ═══ WARP 本体 + multi-seed driver(exp204/207 忠実移植・device非依存・seed_root対応) ═══\n" + LIB),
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

out = HERE / "train_warp_multiseed_gpu.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB, {len(nb['cells'])} cells)")
