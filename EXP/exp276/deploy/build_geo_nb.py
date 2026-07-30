#!/usr/bin/env python3
"""exp276 — geo-fold ModelB(geo_v5 / geo_v5na)の提出用 .ipynb 生成器。

exp269 deploy/build_submission_nb.py の 2-variant 版。エンジンは infer_geo_v5na.py(exp249 anchor)/
infer_geo_v5.py(exp265 anchor)をそのまま埋め込み、build_config() を CONFIG セルの _CFG を返すスタブに差替。

★アーム(full249/WARP/SDF/HMM)は正準デプロイ(exp242 full249 well-fold / exp207 WARP e207 / v3.1 SDF geo native /
HMM fold非依存)を流用。deploy 時のアームは 5fold ensemble で fold 分割差はほぼ平均化されるため、LB-実証済みの
正準デプロイを使うのが実運用的に正しい。差替は ModelB モデル(exp276 geo)+ anchor(v5=exp265, v5na=exp249)のみ。

CLAUDE.md「提出NB運用ルール」準拠: 先頭 markdown アタッチ表 / CONFIG(パス1箇所集約・存在チェック・全 Path 型)。
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")

HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'

# variant → (engine file, modelb 資産サブdir, anchor 説明, nb basename)
VARIANTS = {
    "geo_v5na": dict(engine="infer_geo_v5na.py", modelb="modelb_geo_v5na",
                     anchor="exp249(0.60/0.20/0.20, SDFは特徴のみ)", cv="6.7735",
                     nb="submission_exp276_geo_v5na.ipynb"),
    "geo_v5":   dict(engine="infer_geo_v5.py", modelb="modelb_geo_v5",
                     anchor="exp265(0.40/0.05/0.15/0.40, SDFをアンカーに焼込)", cv="6.8867",
                     nb="submission_exp276_geo_v5.ipynb"),
}


def build_engine_source(engine_file: str) -> str:
    src = (HERE / engine_file).read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")
    from_hmm = src[src.index(HMM_MARK):]
    from_hmm = from_hmm.split(TRAILER_MARK)[0].rstrip("\n")
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(text): return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
def code_cell(text): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


ATTACH_MD = """# exp276 ModelB **{variant}** 提出 — 全アーム geo_kmeans fold で再学習した ModelB(confound除去)

anchor = **{anchor}**。full249 + WARP(e207) + CNN-SDF(v3.1) + HMM(exp224) → anchor → sg/member/warp_sg/hmm_sg/sdf_sg
→ cross(63) → **ModelB {variant}(411特徴)** → direct: `tvt = last_tvt + drift` → `submission.csv`。ゲート非適用。

★**位置づけ**: [exp276](../README.md) は exp269 ModelB を全アーム geo_kmeans fold で再学習し fold-mismatch peer
confound を除いた版。773 honest CV(geo fold)= **{cv}**。geo線形ブレンド(exp275 6.807)を最良でも −0.03 上回るのみ
= exp269 の v5na=6.60 の「線形超え」の 85% が peer confound だったと判明。**本提出は残る confound の LB 挙動を実測する確認提出**。

## ★アタッチが必要な外部データセット

| # | データセット名 | Kaggle 絶対パス | 必須 | 中身 |
|---|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction(コンペ) | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ | test/ |
| 2 | **rogii-exp276-geo-assets**(自己完結) | `/kaggle/input/rogii-exp276-geo-assets` | ✅ | full249/ memberpath/ warp/ cross/ **{modelb}/** |
| 3 | **rogii-cnn-sdf-v31**(exp265 と共有・既存) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ | code/ + weights/fold_{{0..4}}_best.pth |

データセット #2 内部: full249/(exp242 well-fold 正準デプロイ)・memberpath/(sg/member online lib+selector)・
warp/(deploy_warp.py+warp_raw_bundle.pt e207)・cross/(with_sdf)・**{modelb}/(features.json 411 + model_fold{{1-5}}.txt=exp276 geo)**。

## 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM(numba.cuda)の前に走り解放(OOM回避)。ネット無効。出力 `/kaggle/working/submission.csv`。
- スモーク: `ROGII_MAX_TEST_WELLS=N`。復号 `SDF_DECODE=argmin`(既定)。
- ★アーム=正準デプロイ(full249 well-fold/WARP e207)。ModelB は geo-fold。deploy 時アームは 5fold ensemble で fold差は平均化。
"""

CONFIG_TMPL = '''# ============================================================================
# 🗂️ パス設定(★ここ1セルに集約。編集はここだけ)— CLAUDE.md ルール準拠
#   全パス Path 型(下流 `/` 演算子前提)。glob 自動探索なし。
# ============================================================================
import os
from pathlib import Path

os.environ["WARP_VARIANT"] = "e207"       # WARP e207 raw(正準デプロイ)
os.environ["SDF_DECODE"] = "argmin"       # ★argmin(CV 8.083)。viterbi は LB +0.643 の損

try:
    __file__  # noqa: B018
except NameError:
    __file__ = os.path.join(os.getcwd(), "{nb}")

# ---- 自己完結アセット #2 ----
ASSETS = Path("/kaggle/input/rogii-exp276-geo-assets")
_LOCAL = Path("{local_assets}")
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
V5NA_ASSET   = ASSETS / "{modelb}"        # ★{variant}: features.json(411) + model_fold{{1-5}}.txt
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
print("[cfg] variant={variant}  WARP_VARIANT=e207  SDF_DECODE=argmin")
for _k, _p in _checks:
    print(f"[cfg] {{_k:14s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"
'''


def build_notebook(variant: str, spec: dict) -> dict:
    local_assets = str(HERE / "datasets" / "rogii-exp276-geo-assets")
    local_sdf = str(REPO / "wody_wody/kaggle_infer_v3.1")
    local_pseudo = str(REPO / "EXP/exp262/artifacts/pseudo_root")
    attach = ATTACH_MD.format(variant=variant, anchor=spec["anchor"], cv=spec["cv"], modelb=spec["modelb"])
    config = CONFIG_TMPL.format(nb=spec["nb"], local_assets=local_assets, local_sdf=local_sdf,
                                local_pseudo=local_pseudo, modelb=spec["modelb"], variant=variant)
    cells = [
        md_cell(attach),
        code_cell(config),
        code_cell(build_engine_source(spec["engine"])),
        code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n"),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    for variant, spec in VARIANTS.items():
        engine = build_engine_source(spec["engine"])
        assert "def build_config():" in engine and "return _CFG" in engine
        assert TRAILER_MARK not in engine, f"{variant}: runner trailer leaked"
        assert "def compute_sdf_drift(" in engine, f"{variant}: compute_sdf_drift missing"
        assert "with_sdf=True" in engine, f"{variant}: cross with_sdf missing"
        assert "!= 411" in engine, f"{variant}: 411 assert missing"
        if variant == "geo_v5":
            assert 'anchor_label="exp265"' in engine, "geo_v5: cross anchor_label must be exp265"
            assert "EXP265_W_SDF" in engine, "geo_v5: exp265 anchor missing"
        else:
            assert 'anchor_label="exp249"' in engine, "geo_v5na: cross anchor_label must be exp249"
        nb = build_notebook(variant, spec)
        out = HERE / spec["nb"]
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        json.loads(out.read_text(encoding="utf-8"))
        # str 変数を `/` 演算子で使っていないか簡易スキャン(CLAUDE.md 型不一致罠)
        print(f"[nb] wrote {out.name}  cells={len(nb['cells'])}  engine={spec['engine']}")


if __name__ == "__main__":
    main()
