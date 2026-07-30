#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp282 — CV最良セル cell28(375列)の提出用 .ipynb 生成器。

exp276 deploy/build_geo_nb.py の 1-variant 版。エンジンは infer_exp282_cell28.py
(= infer_geo_v5na.py の 411→375 アサート差替のみ)をそのまま埋め込み、build_config() を
CONFIG セルの _CFG を返すスタブに差替える。

★アセット設計: **exp276 の 230MB データセットは再アップロード不要**。
  ModelB(features.json 375 + model_fold{1-5}.txt ≒ 27MB)だけを新規データセットにし、
  他(full249 / memberpath / warp / cross / SDF)は exp276・exp265 で既にアップロード済みの
  ものをそのまま attach する。

CLAUDE.md「提出NB運用ルール」準拠: 先頭 markdown アタッチ表 / CONFIG(パス1箇所集約・
存在チェック・全 Path 型・glob 自動探索なし)。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")

HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'

ENGINE = "infer_exp282_cell28.py"
NB = "submission_exp282_cell28_375.ipynb"
N_COLS = 375


def build_engine_source(engine_file: str) -> str:
    src = (HERE / engine_file).read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")
    from_hmm = src[src.index(HMM_MARK):]
    from_hmm = from_hmm.split(TRAILER_MARK)[0].rstrip("\n")
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


ATTACH_MD = """# exp282 ModelB **cell28(375列)** 提出 — 冗長剪定スイープの CV 最良セル

構成は [exp276 geo_v5na](../../exp276/deploy/) と**完全に同一**で、ModelB の入力特徴だけ
411列 → **375列**(冗長36列 = 完全一致ペア14 + 候補ばらつき17 + memb平滑度5 を除去)。

anchor = **exp249(0.60/0.20/0.20, SDFは特徴のみ)**。full249 + WARP(e207) + CNN-SDF(v3.1) + HMM(exp224)
→ anchor → sg/member/warp_sg/hmm_sg/sdf_sg → cross(63) → **ModelB cell28(375特徴)**
→ direct: `tvt = last_tvt + drift` → `submission.csv`。ゲート非適用。

## ★位置づけと期待値(★必読)

773井 honest geo CV = **6.7513**(geo_v5na 411列の 6.7735 に対し **−0.0222**)。
ただし [exp282](../README.md) の確定解析では、**この −0.0222 は統計的に有意でない**:

| 指標 | 値 |
|---|---|
| 学習抽選ノイズ σ_run(31df) | 0.0188 ft |
| 「真の効果ゼロ」で64回引いたときの min の期待値 | **−0.0235 ft** |
| 観測最良 −0.0222 の分位 | **52 パーセンタイル**(=期待値ちょうど) |
| 符号反転置換検定 | P = 0.50 |
| Lenth SME を超えたコントラスト | **0 / 63 本** |

→ **CV 最良ではあるが、その優位は 64セル探索の選択バイアスで完全に説明される**。
LB が geo_v5na(public **5.939**)より良くなる根拠は無く、±0.05 程度の振れが期待値。
**「一応 CV 最良を出す」確認提出**であり、本命の提出枠を割く対象ではない。

## ★アタッチが必要な外部データセット(4つ。うち3つは既存の再利用)

| # | データセット名 | Kaggle 絶対パス | 必須 | 中身 |
|---|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction(コンペ) | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ | test/ |
| 2 | **rogii-exp276-geo-assets**(★exp276 と共有・既存) | `/kaggle/input/rogii-exp276-geo-assets` | ✅ | full249/ memberpath/ warp/ cross/ |
| 3 | **rogii-cnn-sdf-v31**(★exp265 と共有・既存) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ | code/ + weights/fold_{{0..4}}_best.pth |
| 4 | **rogii-exp282-cell28-modelb**(★今回のみ新規・約27MB) | `/kaggle/input/rogii-exp282-cell28-modelb` | ✅ | **features.json(375) + model_fold{{1-5}}.txt** |

★**#2 と #3 は exp276/exp265 提出時のものをそのまま使えます**(再アップロード不要)。
新規に作るのは **#4 だけ**({assets_dir} を `kaggle datasets create -p . -r zip`)。

## 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM(numba.cuda)の前に走り解放(OOM回避)。ネット無効。
- 出力 `/kaggle/working/submission.csv`。スモーク: `ROGII_MAX_TEST_WELLS=N`。復号 `SDF_DECODE=argmin`(既定)。
- ★アーム = 正準デプロイ(full249 exp242 well-fold / WARP e207)。ModelB のみ geo-fold・375列。
"""

CONFIG_TMPL = '''# ============================================================================
# 🗂️ パス設定(★ここ1セルに集約。編集はここだけ)— CLAUDE.md ルール準拠
#   全パス Path 型(下流 `/` 演算子前提)。glob 自動探索なし。
#   ★#2/#3 は exp276/exp265 と同じ既存データセット。新規は #4(ModelB 375列)のみ。
# ============================================================================
import os
from pathlib import Path

os.environ["WARP_VARIANT"] = "e207"       # WARP e207 raw(正準デプロイ)
os.environ["SDF_DECODE"] = "argmin"       # ★argmin(CV 8.083)。viterbi は LB +0.643 の損

try:
    __file__  # noqa: B018
except NameError:
    __file__ = os.path.join(os.getcwd(), "{nb}")

# ---- #2 共通アセット(exp276 と共有・再アップロード不要)----
ASSETS = Path("/kaggle/input/rogii-exp276-geo-assets")
_LOCAL = Path("{local_assets}")
if not ASSETS.exists() and _LOCAL.exists():
    ASSETS = _LOCAL

# ---- #3 CNN-SDF アセット(exp265 と共有・再アップロード不要)----
SDF_ASSET = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
_SDF_LOCAL = Path("{local_sdf}")
if not SDF_ASSET.exists() and _SDF_LOCAL.exists():
    SDF_ASSET = _SDF_LOCAL

# ---- #4 ★今回の新規: ModelB cell28(features.json 375 + model_fold{{1-5}}.txt)----
MODELB_ASSET = Path("/kaggle/input/rogii-exp282-cell28-modelb")
_MODELB_LOCAL = Path("{local_modelb}")
if not MODELB_ASSET.exists() and _MODELB_LOCAL.exists():
    MODELB_ASSET = _MODELB_LOCAL

# ---- #1 コンペデータ ----
COMP_DIR = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
if not COMP_DIR.exists():
    for _c in (Path("/kaggle/input/rogii-wellbore-geology-prediction"), Path("{local_pseudo}")):
        if _c.exists():
            COMP_DIR = _c
            break

# ---- 各資産 ----
BASE_ASSET   = ASSETS / "full249"
MEMBER_ASSET = ASSETS / "memberpath"
V5NA_ASSET   = MODELB_ASSET               # ★exp282 cell28: 375列 ModelB(ここだけ exp276 と違う)
WARP_CODE    = ASSETS / "warp"
WARP_BUNDLE  = ASSETS / "warp" / "warp_raw_bundle.pt"
CROSS_LIB    = ASSETS / "cross"           # build_cross_features.py(with_sdf 対応)

_CFG = {{
    "COMP_DIR": COMP_DIR, "BASE_ASSET": BASE_ASSET, "MEMBER_ASSET": MEMBER_ASSET,
    "V5NA_ASSET": V5NA_ASSET, "SDF_ASSET": SDF_ASSET,
    "WARP_CODE": WARP_CODE, "WARP_BUNDLE": WARP_BUNDLE, "CROSS_LIB": CROSS_LIB,
}}

_checks = [("COMP_DIR", COMP_DIR), ("BASE_ASSET", BASE_ASSET), ("MEMBER_ASSET", MEMBER_ASSET),
           ("MODELB(375)", V5NA_ASSET), ("  features.json", V5NA_ASSET / "features.json"),
           ("SDF_ASSET", SDF_ASSET), ("  SDF code", SDF_ASSET / "code"),
           ("  SDF weights", SDF_ASSET / "weights"), ("WARP_CODE", WARP_CODE),
           ("WARP_BUNDLE", WARP_BUNDLE), ("CROSS_LIB", CROSS_LIB)]
print("[cfg] exp282 cell28 (375列)  WARP_VARIANT=e207  SDF_DECODE=argmin")
for _k, _p in _checks:
    print(f"[cfg] {{_k:16s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"

# ★特徴数の事前チェック(375 でなければここで落として無駄な推論を避ける)
import json as _json
_nf = len(_json.loads((V5NA_ASSET / "features.json").read_text(encoding="utf-8")))
print(f"[cfg] ModelB features = {{_nf}}  {{'OK' if _nf == {n_cols} else '⚠ EXPECTED {n_cols}'}}")
assert _nf == {n_cols}, f"features.json は {n_cols}列のはず (got {{_nf}})"
'''


def build_notebook() -> dict:
    local_assets = str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets")
    local_sdf = str(REPO / "wody_wody/kaggle_infer_v3.1")
    local_modelb = str(HERE / "datasets" / "rogii-exp282-cell28-modelb")
    local_pseudo = str(REPO / "EXP/exp262/artifacts/pseudo_root")
    attach = ATTACH_MD.format(assets_dir="`deploy/datasets/rogii-exp282-cell28-modelb/`")
    config = CONFIG_TMPL.format(nb=NB, local_assets=local_assets, local_sdf=local_sdf,
                                local_modelb=local_modelb, local_pseudo=local_pseudo,
                                n_cols=N_COLS)
    cells = [
        md_cell(attach),
        code_cell(config),
        code_cell(build_engine_source(ENGINE)),
        code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n"),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    engine = build_engine_source(ENGINE)
    # --- エンジン埋め込みの健全性 ---
    assert "def build_config():" in engine and "return _CFG" in engine
    assert TRAILER_MARK not in engine, "runner trailer leaked"
    assert "def compute_sdf_drift(" in engine, "compute_sdf_drift missing"
    assert "with_sdf=True" in engine, "cross with_sdf missing"
    assert f"!= {N_COLS}" in engine, f"{N_COLS} assert missing"
    assert "!= 411" not in engine, "411 assert が残っている"

    nb = build_notebook()
    cfg_src = "".join(nb["cells"][1]["source"])

    # --- CLAUDE.md ルール: 文字列変数を `/` 演算子で使っていないか(TypeError 防止)---
    for name in ("ASSETS", "SDF_ASSET", "MODELB_ASSET", "COMP_DIR", "V5NA_ASSET"):
        assert f'{name} = Path(' in cfg_src or f"{name}   = MODELB_ASSET" in cfg_src \
            or f"{name} = MODELB_ASSET" in cfg_src, f"{name} が Path 型で定義されていない"
    assert "glob(" not in cfg_src, "CONFIG に glob 自動探索が混入"

    out = HERE / NB
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_code = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
    print(f"[nb] {out}  cells={len(nb['cells'])} (code={n_code})  {out.stat().st_size/1024:.0f} KB")
    print(f"[nb] engine={ENGINE}  features={N_COLS}")


if __name__ == "__main__":
    main()
