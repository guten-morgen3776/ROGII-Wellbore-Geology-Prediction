#!/usr/bin/env python3
"""exp280 — AutoGluon(井グループ bagging, geo_v5na 411特徴)の提出用 .ipynb 生成器。

エンジン infer_ag.py(exp276 geo_v5na engine の predict_lgb → predict_autogluon 差替版)を埋め込み、
build_config() を CONFIG セルの _CFG を返すスタブに差し替える。ModelB を AutoGluon の
TabularPredictor(WeightedEnsemble_L3, 井グループ bagging, 773CV 6.6496)に置き換えた版。

★Kaggle はネット無効 & **py3.12**(実機ログで確認)。AutoGluon は標準イメージに無いので:
  - cell2 で添付 wheel から --no-index でオフライン install。
  - 学習環境も **py3.12** + 同一ライブラリ版に揃えてあるので TabularPredictor.load() 互換。
    ★wheel は cp312 必須(cp311 だと pyarrow 等が 'from versions: none' で install 失敗した実害あり)。
  - NeuralNetTorch は MPS でハングするが engine 内で MPS を無効化(CPU 推論)。Kaggle は CUDA/CPU で無害。

CLAUDE.md「提出NB運用ルール」準拠: 先頭 markdown アタッチ表 / CONFIG(パス1箇所集約・存在チェック・全 Path 型)。
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFER = HERE / "infer_ag.py"
REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")

HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'


def build_engine_source() -> str:
    src = INFER.read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")
    from_hmm = src[src.index(HMM_MARK):]
    from_hmm = from_hmm.split(TRAILER_MARK)[0].rstrip("\n")
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
def code_cell(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}


ATTACH_MD = """# exp280 ModelB = **AutoGluon**(井グループ bagging)提出 — geo_v5na の 411特徴

geo_v5na と同一の 411特徴(full249 + WARP + CNN-SDF + HMM → exp249 anchor → sg/member/warp_sg/hmm_sg/sdf_sg
→ cross63)を、**AutoGluon TabularPredictor(WeightedEnsemble_L3, 井グループ 5-fold bagging + stack1)** に通し、
`tvt = last_tvt + drift` → `submission.csv`。ModelB の LGBM を AutoGluon(AutoML)に差し替えた版。

★**773 honest CV(geo_kmeans fold)= 6.6496**(同じ 411特徴の LGBM geo_v5na 6.7735 を −0.124、5/5 fold で改善)。
= 「この特徴セットの天井(下界)」の測定。NeuralNetTorch がアンサンブルの主力(平均重み 0.31)で、GBDT と脱相関して効いている。

## ★アタッチが必要な外部データセット(4つ)

| # | データセット名 | Kaggle 絶対パス | 中身 |
|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction(コンペ) | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | test/ |
| 2 | **rogii-exp276-geo-assets**(exp276 と共有) | `/kaggle/input/rogii-exp276-geo-assets` | full249/ memberpath/ warp/ cross/ modelb_geo_v5na/(features.json 411 だけ使う) |
| 3 | **rogii-cnn-sdf-v31**(exp265 と共有) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | code/ + weights/ |
| 4 | **rogii-exp280-autogluon**(新規) | `/kaggle/input/rogii-exp280-autogluon` | `predictor_deploy/`(AG モデル 101MB) + `wheels/`(**py3.12** linux wheel 168個) |

## 実行設定
- **Accelerator: GPU(T4)推奨**(SDF が torch)。AutoGluon の NN は engine 内で **CPU 固定**(MPS/初回コンパイル対策)。
- ネット無効。cell2 が添付 wheel から AutoGluon をオフライン install(1-2分)。出力 `/kaggle/working/submission.csv`。
- スモーク: `ROGII_MAX_TEST_WELLS=N`。
"""

PIP_CELL = '''# ============================================================================
# オフライン install(添付 wheel から AutoGluon。ネット無効環境)
# ============================================================================
import os, sys, subprocess
from pathlib import Path

_WHEELS = None
for _c in [Path("/kaggle/input/rogii-exp280-autogluon/wheels"), Path("{local_wheels}")]:
    if _c.exists():
        _WHEELS = _c
        break
if _WHEELS is None:
    print("[pip] wheels dir が見つからない(既に autogluon 導入済みなら無視されます)", flush=True)
try:
    import autogluon.tabular  # 既に入っていれば skip
    print("[pip] autogluon 既に利用可:", autogluon.tabular.__version__, flush=True)
except Exception:
    assert _WHEELS is not None, "wheels dir MISSING"
    print(f"[pip] installing autogluon from {{_WHEELS}} (offline)...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index",
                           "--find-links", str(_WHEELS), "autogluon.tabular==1.5.0"])
    import autogluon.tabular
    print("[pip] autogluon OK:", autogluon.tabular.__version__, flush=True)
'''

CONFIG_TMPL = '''# ============================================================================
# 🗂️ パス設定(★ここ1セルに集約。編集はここだけ)— CLAUDE.md ルール準拠
# ============================================================================
import os
from pathlib import Path

os.environ["WARP_VARIANT"] = "e207"
os.environ["SDF_DECODE"] = "argmin"

try:
    __file__
except NameError:
    __file__ = os.path.join(os.getcwd(), "submission_exp280_autogluon.ipynb")

ASSETS = Path("/kaggle/input/rogii-exp276-geo-assets")
_LOCAL = Path("{local_assets}")
if not ASSETS.exists() and _LOCAL.exists():
    ASSETS = _LOCAL

SDF_ASSET = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
_SDF_LOCAL = Path("{local_sdf}")
if not SDF_ASSET.exists() and _SDF_LOCAL.exists():
    SDF_ASSET = _SDF_LOCAL

AG_PREDICTOR = Path("/kaggle/input/rogii-exp280-autogluon/predictor_deploy")
_AG_LOCAL = Path("{local_ag}")
if not AG_PREDICTOR.exists() and _AG_LOCAL.exists():
    AG_PREDICTOR = _AG_LOCAL

COMP_DIR = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
if not COMP_DIR.exists():
    for _c in (Path("/kaggle/input/rogii-wellbore-geology-prediction"), Path("{local_pseudo}")):
        if _c.exists():
            COMP_DIR = _c
            break

BASE_ASSET   = ASSETS / "full249"
MEMBER_ASSET = ASSETS / "memberpath"
V5NA_ASSET   = ASSETS / "modelb_geo_v5na"   # features.json(411)だけ使う(model_fold は不使用)
WARP_CODE    = ASSETS / "warp"
WARP_BUNDLE  = ASSETS / "warp" / "warp_raw_bundle.pt"
CROSS_LIB    = ASSETS / "cross"

_CFG = {{
    "COMP_DIR": COMP_DIR, "BASE_ASSET": BASE_ASSET, "MEMBER_ASSET": MEMBER_ASSET,
    "V5NA_ASSET": V5NA_ASSET, "SDF_ASSET": SDF_ASSET, "AG_PREDICTOR": AG_PREDICTOR,
    "WARP_CODE": WARP_CODE, "WARP_BUNDLE": WARP_BUNDLE, "CROSS_LIB": CROSS_LIB,
}}

_checks = [("COMP_DIR", COMP_DIR), ("BASE_ASSET", BASE_ASSET), ("MEMBER_ASSET", MEMBER_ASSET),
           ("V5NA_ASSET", V5NA_ASSET), ("SDF_ASSET", SDF_ASSET), ("  SDF code", SDF_ASSET / "code"),
           ("  SDF weights", SDF_ASSET / "weights"), ("AG_PREDICTOR", AG_PREDICTOR),
           ("  AG models", AG_PREDICTOR / "models"), ("WARP_CODE", WARP_CODE),
           ("WARP_BUNDLE", WARP_BUNDLE), ("CROSS_LIB", CROSS_LIB)]
print("[cfg] ModelB=AutoGluon(exp280 井グループbag)  WARP=e207  SDF=argmin")
for _k, _p in _checks:
    print(f"[cfg] {{_k:14s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"
'''


def build_notebook() -> dict:
    # ★geo-assets は exp276 の実体を指す(exp280/datasets には AutoGluon 資産しか無い)
    la = str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets")
    cells = [
        md_cell(ATTACH_MD),
        code_cell(PIP_CELL.format(local_wheels=str(HERE / "wheels312"))),
        code_cell(CONFIG_TMPL.format(
            local_assets=la,
            local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
            local_ag=str(REPO / "EXP/exp280/runs/deploy312_s3_stack1/predictor_deploy"),
            local_pseudo=str(REPO / "EXP/exp262/artifacts/pseudo_root"))),
        code_cell(build_engine_source()),
        code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n"),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    engine = build_engine_source()
    assert "def build_config():" in engine and "return _CFG" in engine
    assert TRAILER_MARK not in engine
    assert "def predict_autogluon(" in engine, "predict_autogluon が engine に無い"
    assert "predict_autogluon(cfg[" in engine, "ModelB 予測が AutoGluon に差し替わっていない"
    assert "torch.backends.mps.is_available = lambda: False" in engine, "MPS 無効化が無い"
    nb = build_notebook()
    out = HERE / "submission_exp280_autogluon.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    json.loads(out.read_text(encoding="utf-8"))
    print(f"[nb] wrote {out.name}  cells={len(nb['cells'])}")


if __name__ == "__main__":
    main()
