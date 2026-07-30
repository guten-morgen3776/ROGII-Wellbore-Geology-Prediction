#!/usr/bin/env python3
"""exp269 — infer_modelb_v5na.py -> 提出用 .ipynb 生成器（e207 / SDF=argmin 固定）。

v5na = exp249 アンカー(0.60 full249 + 0.20 WARP + 0.20 HMM)+ **CNN-SDF を特徴として追加**
       (sdf_base_d + sdf_sg 17 + cross_sdf 25 = 411列)→ direct: tvt = last_tvt + v5na_drift。
★アンカーには SDF を混ぜない(v5 の exp265 アンカーとは別物)。SDF は feature のみ。

CLAUDE.md「提出ノートブックの運用ルール」準拠:
  - 先頭 markdown にアタッチ表 / 2つ目 = CONFIG(パス1箇所集約・存在チェック・glob 自動探索なし・全 Path 型)。
  - __file__ シム注入 / @cuda.jit のみ(no-locator 問題なし)/ 出力 submission.csv。
エンジン部は infer_modelb_v5na.py 本体をそのまま埋め込み、build_config() だけ CONFIG セルの _CFG を返すスタブに差し替える。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFER = HERE / "infer_modelb_v5na.py"
REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")

HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'


def build_engine_source() -> str:
    src = INFER.read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")            # docstring + imports + env + EXP249_W + WARP_VARIANT + REPO + T0
    from_hmm = src[src.index(HMM_MARK):]                        # HMM .. compute_warp/compute_sdf .. main
    from_hmm = from_hmm.split(TRAILER_MARK)[0].rstrip("\n")     # drop __main__ runner
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


ATTACH_MD = """# exp269 ModelB **v5na** 単体(direct)提出 — exp249 アンカー + CNN-SDF 特徴

full249 + WARP(e207) + **CNN-SDF(exp264)** + HMM(exp224) を計算し、
**exp249 アンカー = 0.60 full249 + 0.20 WARP + 0.20 HMM**(★SDF はアンカーに入れない)を土台に、
sg/member / warp_sg / hmm_sg / **sdf_sg** path → cross(warp17+hmm21+**sdf25**=63) → **ModelB v5na(411特徴)**
→ **direct**: `tvt = last_tvt + v5na_drift` → `submission.csv`。ゲートは通さない。

★**狙い**: SDF を「アンカーに焼き込む(exp265, LB 6.004)」でなく「中立アンカーに特徴として与え GBDT に非線形ブレンドさせる」
版。773 honest CV = **6.6014**(exp265 アンカー 6.7946 より −0.19)。ただし cross-anchor + confound で膨張しており、
**期待 LB は exp265 6.004 と概ね tie(下振れ上振れあり)**。SDF は public-favorable なので exp248 型の破滅は起きない。→ **上振れ賭けの1提出**。

## ★アタッチが必要な外部データセット

| # | データセット名 | Kaggle 絶対パス | 必須 | 中身 |
|---|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction(コンペデータ) | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ | test/ |
| 2 | **rogii-exp269-v5na-assets**(自己完結) | `/kaggle/input/rogii-exp269-v5na-assets` | ✅ | full249/ memberpath/ warp/ **modelb_v5na/** **cross/** |
| 3 | **rogii-cnn-sdf-v31**(exp265 と共有・既存) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ | code/ + weights/fold_{{0..4}}_best.pth |

データセット #2 の内部構成:
- `full249/` … public_xgb_train19_source.py + feature_columns.json(249) + manifest.json + models/fold{{1-5}}.txt
- `memberpath/` … sg/member/live_v2/strong_base online lib + selector(et.joblib / lgb_selector.txt / member_selector_*.txt)
- `modelb_v5na/` … **features.json(411) + model_fold{{1-5}}.txt**(★exp269 v5na)
- `warp/` … deploy_warp.py + warp_raw_bundle.pt(e207)
- `cross/` … **build_cross_features.py(★with_sdf 対応の exp269 版)**

HMM-exp224 は本ノートにインライン(追加データ不要)。

## 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM(numba.cuda)の前に走り `del`+`empty_cache` で解放する(OOM 回避)。
- ネット無効 / 実行 ≤ 9時間 / CPU 4コア。出力: `/kaggle/working/submission.csv`。
- スモーク: `ROGII_MAX_TEST_WELLS=N` で先頭 N 井のみ。復号は `SDF_DECODE=argmin`(既定)。

## ★CV 参照値(LB とは別物)
- v5na OOF = **6.6014**(honest 5-fold OOF, direct)。exp265 アンカー 6.7946 / v5(exp265+SDF) 6.7901 / v4(exp249) 7.3204。
- 監査: 期待 LB ≈ 6.0(exp265 6.004 と tie)。明確に 6.004 を下回れば team 最良更新。→ EXP/exp269/SUMMARY.md §7。
"""

CONFIG_TMPL = '''# ============================================================================
# 🗂️ パス設定(★ここ1セルに集約。編集はここだけ)— CLAUDE.md ルール準拠
#   全パス Path 型(下流 `/` 演算子・_build_full が Path 前提)。glob 自動探索なし。
# ============================================================================
import os
from pathlib import Path

os.environ["WARP_VARIANT"] = "e207"       # v5na は WARP e207 raw
os.environ["SDF_DECODE"] = "argmin"       # ★argmin(CV 8.083)。viterbi は LB +0.643 の損

# ---- __file__ シム(ノートブックには __file__ が無い)----
try:
    __file__  # noqa: B018
except NameError:
    __file__ = os.path.join(os.getcwd(), "submission_exp269_v5na.ipynb")

# ---- 自己完結アセット #2 ----
ASSETS = Path("/kaggle/input/rogii-exp269-v5na-assets")
_LOCAL = Path("{local_assets}")           # ローカル検証用フォールバック(Kaggle では無視)
if not ASSETS.exists() and _LOCAL.exists():
    ASSETS = _LOCAL

# ---- CNN-SDF アセット #3(exp265 と共有)----
SDF_ASSET = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
_SDF_LOCAL = Path("{local_sdf}")
if not SDF_ASSET.exists() and _SDF_LOCAL.exists():
    SDF_ASSET = _SDF_LOCAL

# ---- コンペデータ ----
COMP_DIR = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
if not COMP_DIR.exists():
    for _c in (Path("/kaggle/input/rogii-wellbore-geology-prediction"), Path("{local_pseudo}")):
        if _c.exists():
            COMP_DIR = _c
            break

# ---- 各資産 ----
BASE_ASSET   = ASSETS / "full249"
MEMBER_ASSET = ASSETS / "memberpath"
V5NA_ASSET   = ASSETS / "modelb_v5na"     # features.json(411) + model_fold{{1-5}}.txt
WARP_CODE    = ASSETS / "warp"
WARP_BUNDLE  = ASSETS / "warp" / "warp_raw_bundle.pt"
CROSS_LIB    = ASSETS / "cross"           # build_cross_features.py(with_sdf 対応)

_CFG = {{
    "COMP_DIR": COMP_DIR, "BASE_ASSET": BASE_ASSET, "MEMBER_ASSET": MEMBER_ASSET,
    "V5NA_ASSET": V5NA_ASSET, "SDF_ASSET": SDF_ASSET,
    "WARP_CODE": WARP_CODE, "WARP_BUNDLE": WARP_BUNDLE, "CROSS_LIB": CROSS_LIB,
}}

_checks = [("COMP_DIR", COMP_DIR), ("BASE_ASSET", BASE_ASSET), ("MEMBER_ASSET", MEMBER_ASSET),
           ("V5NA_ASSET", V5NA_ASSET), ("SDF_ASSET", SDF_ASSET), ("  SDF code", SDF_ASSET / "code"),
           ("  SDF weights", SDF_ASSET / "weights"), ("WARP_CODE", WARP_CODE),
           ("WARP_BUNDLE", WARP_BUNDLE), ("CROSS_LIB", CROSS_LIB)]
print("[cfg] WARP_VARIANT=e207  SDF_DECODE=argmin")
for _k, _p in _checks:
    print(f"[cfg] {{_k:14s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"
'''


def build_notebook() -> dict:
    local_assets = str(HERE / "datasets" / "rogii-exp269-v5na-assets")
    local_sdf = str(REPO / "wody_wody/kaggle_infer_v3.1")
    local_pseudo = str(REPO / "EXP/exp262/artifacts/pseudo_root")
    cells = [
        md_cell(ATTACH_MD),
        code_cell(CONFIG_TMPL.format(local_assets=local_assets, local_sdf=local_sdf, local_pseudo=local_pseudo)),
        code_cell(build_engine_source()),
        code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n"),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    engine = build_engine_source()
    # 型/構造ガード
    assert "def build_config():" in engine and "return _CFG" in engine
    assert TRAILER_MARK not in engine, "runner trailer leaked into engine cell"
    assert "def compute_sdf_drift(" in engine, "compute_sdf_drift missing from engine"
    assert "with_sdf=True" in engine, "cross with_sdf missing"
    assert "!= 411" in engine, "411 feature assert missing"
    nb = build_notebook()
    out = HERE / "submission_exp269_v5na.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    json.loads(out.read_text(encoding="utf-8"))   # JSON 妥当性
    print(f"[nb] wrote {out}  cells={len(nb['cells'])}")


if __name__ == "__main__":
    main()
