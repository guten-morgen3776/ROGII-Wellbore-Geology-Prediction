#!/usr/bin/env python3
"""exp262 — infer_modelb_v4.py -> 提出用 .ipynb 2本 (e207 / e229) 生成器。

CLAUDE.md「提出ノートブックの運用ルール」準拠:
  - 先頭 markdown セルに「アタッチが必要な外部データセット」一覧（名前/絶対パス/必須）。
  - 2つ目 = CONFIG コードセル（パスを1箇所集約・os.path.exists で OK/⚠MISSING を print・
    glob 自動探索なし・全パス Path 型で下流の `/` 演算子に整合）。
  - __file__ 未定義対策（CONFIG セルでシム注入）。
  - @cuda.jit のみで @njit(cache=True) は無し（no-locator 問題なし）。
  - 出力 submission.csv。

エンジン部は infer_modelb_v4.py の本体をそのまま埋め込み（検証済み）、
build_config() だけを CONFIG セルの _CFG を返すスタブに差し替える。
版切替は ASSETS スラッグ / WARP_VARIANT / WARP_BUNDLE 名の3点のみ（この生成器が patch）。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFER = HERE / "infer_modelb_v4.py"
REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")

HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'

BUNDLE_NAME = {"e207": "warp_raw_bundle.pt", "e229": "warp_multiseed_bundle.pt"}


def build_engine_source() -> str:
    src = INFER.read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")            # docstring + imports + env + weights + WARP_VARIANT + REPO + T0
    from_hmm = src[src.index(HMM_MARK):]                        # HMM section .. end
    from_hmm = from_hmm.split(TRAILER_MARK)[0].rstrip("\n")     # drop `if __name__` runner
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


ATTACH_MD = """# ModelB v4 単体（direct）提出 — {variant} 版

full249 + WARP({variant}) + HMM(exp224) → exp249 anchor → sg/member/warp_sg/**hmm_sg** path
→ cross(warp+hmm 38列) → **ModelB v4(368特徴)** → **direct**: `tvt = last_tvt + v4_drift` → `submission.csv`。
PairGate/Scheme2 ゲートは通さない（v4 単体）。

## ★アタッチが必要な外部データセット

| # | データセット名 | Kaggle 絶対パス | 必須 |
|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction（コンペデータ） | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須 |
| 2 | **rogii-exp262-v4-{variant}-assets**（下記を全て内包する自己完結データセット） | `/kaggle/input/rogii-exp262-v4-{variant}-assets` | 必須 |

データセット #2 の内部構成（これ1つで動く）:
- `full249/` … public_xgb_train19_source.py + feature_columns.json(249) + manifest.json + models/fold{{1-5}}.txt
- `memberpath/` … sg/member/live_v2/strong_base/rawpfmean online lib + selector（et.joblib / lgb_selector.txt / member_selector_*.txt / *feature_columns.json / manifest.json）
- `modelb_v4/` … features.json(368) + model_fold{{1-5}}.txt（★{variant} 版の学習済み v4）
- `warp/` … deploy_warp.py + {bundle}（★{variant} 版の WARP bundle）
- `cross/` … build_cross_features.py（hmm cross の数式の正・bit一致保証）

HMM-exp224 は本ノートにインライン（追加データ不要）。

## 実行設定
- **Accelerator: GPU(T4) 推奨**（HMM は CUDA 融合カーネル。GPU 不在なら torch CPU フォールバックに落ちるが 9h に迫るリスク）。
- ネット無効 / 実行 ≤ 9時間 / CPU 4コア。
- 出力: `/kaggle/working/submission.csv`。
- スモーク: 環境変数 `ROGII_MAX_TEST_WELLS=N` で先頭 N 井のみ。

## ★CV 参照値（LB とは別物・yiyu の 6.x とは比較不能）
- v4 e207 OOF = **7.3204** / v4 e229 OOF = **7.2163**（honest 5-fold OOF, direct=`last_tvt+v4_drift`）。
- これは ModelB v4 **単体 direct** の CV。ゲート付き構成や yiyu の team blend（6.x）とは指標系列が違うため直接比較しないこと。
"""

CONFIG_TMPL = '''# ============================================================================
# 🗂️ パス設定（★ここ1セルに集約。編集はここだけ）— CLAUDE.md ルール準拠
#   全パス Path 型（下流の `/` 演算子・_build_full が Path 前提）。glob 自動探索なし。
# ============================================================================
import os
from pathlib import Path

# ---- 版 (variant) ----
WARP_VARIANT = "{variant}"
os.environ["WARP_VARIANT"] = WARP_VARIANT           # エンジン部がこの env を読む

# ---- __file__ シム（ノートブックには __file__ が無い）----
try:
    __file__  # noqa: B018
except NameError:
    __file__ = os.path.join(os.getcwd(), f"submission_exp262_v4_{{WARP_VARIANT}}.ipynb")

# ---- 添付する単一の自己完結データセット ----
ASSETS = Path("/kaggle/input/rogii-exp262-v4-{variant}-assets")
_LOCAL = Path("{local_assets}")                     # ローカル検証用フォールバック（Kaggle では無視）
if not ASSETS.exists() and _LOCAL.exists():
    ASSETS = _LOCAL

# ---- コンペデータ（デフォルト = コンペ標準パス）----
COMP_DIR = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
if not COMP_DIR.exists():
    for _c in (Path("/kaggle/input/rogii-wellbore-geology-prediction"),
               Path("{local_pseudo}")):
        if _c.exists():
            COMP_DIR = _c
            break

# ---- 各資産（すべて ASSETS 配下）----
BASE_ASSET   = ASSETS / "full249"     # public_xgb_train19_source.py + feature_columns.json(249) + manifest.json + models/fold{{1-5}}.txt
MEMBER_ASSET = ASSETS / "memberpath"  # online lib + selectors
V4_ASSET     = ASSETS / "modelb_v4"   # features.json(368) + model_fold{{1-5}}.txt
WARP_CODE    = ASSETS / "warp"        # deploy_warp.py（WARP_U2Net クラス）
WARP_BUNDLE  = ASSETS / "warp" / "{bundle}"
CROSS_LIB    = ASSETS / "cross"       # build_cross_features.py

_CFG = {{
    "COMP_DIR": COMP_DIR, "BASE_ASSET": BASE_ASSET, "MEMBER_ASSET": MEMBER_ASSET,
    "V4_ASSET": V4_ASSET, "WARP_CODE": WARP_CODE, "WARP_BUNDLE": WARP_BUNDLE, "CROSS_LIB": CROSS_LIB,
}}

# ---- 存在チェック（OK / ⚠ MISSING を print）----
_checks = [("COMP_DIR", COMP_DIR), ("BASE_ASSET", BASE_ASSET), ("MEMBER_ASSET", MEMBER_ASSET),
           ("V4_ASSET", V4_ASSET), ("WARP_CODE", WARP_CODE), ("WARP_BUNDLE", WARP_BUNDLE),
           ("CROSS_LIB", CROSS_LIB)]
print(f"[cfg] WARP_VARIANT = {{WARP_VARIANT}}")
for _k, _p in _checks:
    print(f"[cfg] {{_k:12s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"
'''


def build_notebook(variant: str) -> dict:
    bundle = BUNDLE_NAME[variant]
    local_assets = str(HERE / "datasets" / f"rogii-exp262-v4-{variant}-assets")
    local_pseudo = str(REPO / "EXP/exp262/artifacts/pseudo_root")
    cells = [
        md_cell(ATTACH_MD.format(variant=variant, bundle=bundle)),
        code_cell(CONFIG_TMPL.format(variant=variant, bundle=bundle,
                                     local_assets=local_assets, local_pseudo=local_pseudo)),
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
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    # 型ガード: CONFIG セルは全パスを Path で定義しているか（文字列を `/` に使うと TypeError）
    engine = build_engine_source()
    assert "def build_config():" in engine and "return _CFG" in engine
    assert TRAILER_MARK not in engine, "runner trailer leaked into engine cell"
    for variant in ("e207", "e229"):
        nb = build_notebook(variant)
        out = HERE / f"submission_exp262_v4_{variant}.ipynb"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        # sanity: 生成物が JSON として読めるか
        json.loads(out.read_text(encoding="utf-8"))
        print(f"[nb] wrote {out}  cells={len(nb['cells'])}  bundle={BUNDLE_NAME[variant]}")


if __name__ == "__main__":
    main()
