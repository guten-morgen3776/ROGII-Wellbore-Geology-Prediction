#!/usr/bin/env python3
"""exp285 — 提出用 .ipynb 生成器(T1 / U1 の 2本)。

エンジン `infer_exp285.py` をそのまま埋め込み、`build_config()` を CONFIG セルの `_CFG` を返す
スタブに差し替える(exp276 deploy/build_geo_nb.py と同型)。

CLAUDE.md「提出NB運用ルール」準拠:
  * 先頭 markdown に**アタッチ表**(データセット名 / Kaggle 絶対パス / 必須か / 中身)
  * ★**パスは冒頭 CONFIG コードセル 1つに集約**。glob 自動探索なし。全て Path 型
    (下流が `/` 演算子を使うため。str にすると TypeError)。存在チェックを print。

★エンジン編集後は必ず再実行すること。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction")

HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'

VARIANTS = {
    "t1": dict(
        modelb="t1_avg", cols=411,
        title="T1(SDF 源を exp284 2版マップ平均に差し替え)",
        cv_seed42="6.7428", cv_mean="6.7403", cv_ens="6.7241",
        delta="V0(exp276 geo_v5na 6.7807) 比 **−0.040**(seed CI95[−0.068,−0.013])",
        extra="列集合は exp276 geo_v5na と**順序込みで完全一致**(411列)。変わるのは 43列の**値だけ**。",
        nb="submission_exp285_t1_avg.ipynb"),
    "u1": dict(
        modelb="u1_conf", cols=415,
        title="U1(T1 + confidence 4列)",
        cv_seed42="6.7305", cv_mean="6.7136", cv_ens="6.6955",
        delta="V0 比 **−0.067** / T1 比 **−0.027**(井bootstrap CI95[−0.057,−0.002])",
        extra=("T1 に生 sdf/seg マップ由来の不確実性 4列(`sdf_conf_seg_peak` / `_seg_ent` / "
               "`_ver_gap` / `_seg_npeak`)を追加した 415列。★**利得の 2/3 は「列が4本増えた」副作用**で、"
               "情報の正味(U1−U0)は −0.0095 = 測定限界未満。「confidence が効いた」とは書けない。"),
        nb="submission_exp285_u1_conf.ipynb"),
}


def build_engine_source() -> str:
    src = (HERE / "infer_exp285.py").read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")
    from_hmm = src[src.index(HMM_MARK):].split(TRAILER_MARK)[0].rstrip("\n")
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code_cell(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.splitlines(keepends=True)}


ATTACH_MD = """# exp285 **{title}** 提出

[exp276](../../exp276/README.md) の geo_v5na(411列 LGBM スタック / 773 geo CV 6.7735 / public LB **5.939**)の
**CNN-SDF 源**を [exp284](../../exp284/README.md) の **2版マップ平均**(v3.1 と v3.51 の sdf/seg を平均してから
argmin 復号、standalone 8.0830→7.5081)に差し替えたもの。

**773 geo CV = {cv_seed42}**(seed42 = 本NBが使うモデル)/ 3seed 平均 {cv_mean} / 3seed アンサンブル {cv_ens}。
{delta}。

{extra}

パイプライン: full249 + WARP(e207) + **CNN-SDF(v3.1+v3.51 の10モデル平均)** + HMM(exp224)
→ exp249 anchor → sg/member/warp_sg/hmm_sg/sdf_sg → cross(63) → **ModelB {modelb}({cols}特徴)**
→ direct `tvt = last_tvt + drift` → `submission.csv`。ゲート非適用。

## ★アタッチが必要な外部データセット

| # | データセット名 | Kaggle 絶対パス | 必須 | 中身 |
|---|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction(コンペ) | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ | `test/` |
| 2 | **rogii-exp276-geo-assets**(exp276 と共有・既存) | `/kaggle/input/rogii-exp276-geo-assets` | ✅ | `full249/` `memberpath/` `warp/` `cross/` |
| 3 | **rogii-cnn-sdf-v31**(exp265/exp276 と共有・既存) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ | `code/` + `weights/fold_{{0..4}}_best.pth` |
| 4 | ★**rogii-cnn-sdf-v351**(**新規**) | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | ✅ | `weights/fold_{{0..4}}_best.pth`(code は #3 を使う) |
| 5 | ★**rogii-exp285-modelb**(**新規**) | `/kaggle/input/rogii-exp285-modelb` | ✅ | `t1_avg/` `u1_conf/` = `features.json` + `model_fold{{1-5}}.txt` |

新規データセットの作り方(ローカル):
```bash
# #4: wody_wody/kaggle_infer_v3.51/ をその階層で(約 314MB)
# #5:
cd EXP/exp285/deploy/datasets/rogii-exp285-modelb
kaggle datasets create -p . -r zip     # dataset-metadata.json の id を自分のものに
```

## 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM(numba.cuda)の前に走り解放(OOM 回避)。ネット無効。
- 出力: `/kaggle/working/submission.csv`
- スモーク: `ROGII_MAX_TEST_WELLS=N`。復号は `SDF_DECODE=argmin` 固定
  (★viterbi は [exp264](../../exp264/README.md) 実測で **LB +0.643** の損)。
- ★**SDF は 2バンドル 10 モデル**を回すので、exp276 比で SDF 部分の時間が 2 倍になる
  (ユーザ実測で数分。全体では支配的でない)。

## ★留意
- public LB の**上振れは期待しない**。アーム単体ですら CV −0.575 が LB +0.071(転移率 0%)。
  スタック経由の実効露出はさらに小さく CV 差は −0.040。事前登録の予測区間は Δ_LB ∈ [−0.25, +0.10]。
- private 選定は 773 CV 基準なので、**private には −0.040(U1 なら −0.067)の実利**がある。
"""

CONFIG_TMPL = '''# ============================================================================
# 🗂️ パス設定(★ここ1セルに集約。編集はここだけ)— CLAUDE.md ルール準拠
#   全パス Path 型(下流が `/` 演算子を使うため)。glob 自動探索なし。
# ============================================================================
import os
from pathlib import Path

os.environ["EXP285_VARIANT"] = "{variant}"   # ★t1(411列) / u1(415列, confidence 付き)
os.environ["WARP_VARIANT"] = "e207"          # WARP e207 raw(正準デプロイ)
os.environ["SDF_DECODE"] = "argmin"          # ★argmin 固定(viterbi は LB +0.643 の損)

try:
    __file__  # noqa: B018
except NameError:
    __file__ = os.path.join(os.getcwd(), "{nb}")

# ---- #2 exp276 共有アセット ----
ASSETS = Path("/kaggle/input/rogii-exp276-geo-assets")
_LOCAL = Path("{local_assets}")
if not ASSETS.exists() and _LOCAL.exists():
    ASSETS = _LOCAL

# ---- #3 CNN-SDF v3.1(code + weights)----
SDF_ASSET = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
_SDF_LOCAL = Path("{local_sdf}")
if not SDF_ASSET.exists() and _SDF_LOCAL.exists():
    SDF_ASSET = _SDF_LOCAL

# ---- #4 CNN-SDF v3.51(★exp285 新規。weights のみ使う)----
SDF_ASSET2 = Path("/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51")
_SDF2_LOCAL = Path("{local_sdf2}")
if not SDF_ASSET2.exists() and _SDF2_LOCAL.exists():
    SDF_ASSET2 = _SDF2_LOCAL

# ---- #5 exp285 ModelB(★新規)----
MODELB_ROOT = Path("/kaggle/input/rogii-exp285-modelb")
_MB_LOCAL = Path("{local_modelb}")
if not MODELB_ROOT.exists() and _MB_LOCAL.exists():
    MODELB_ROOT = _MB_LOCAL
V5NA_ASSET = MODELB_ROOT / "{modelb}"        # features.json({cols}) + model_fold{{1-5}}.txt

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
WARP_CODE    = ASSETS / "warp"
WARP_BUNDLE  = ASSETS / "warp" / "warp_raw_bundle.pt"
CROSS_LIB    = ASSETS / "cross"              # build_cross_features.py(with_sdf 対応)

_CFG = {{
    "COMP_DIR": COMP_DIR, "BASE_ASSET": BASE_ASSET, "MEMBER_ASSET": MEMBER_ASSET,
    "V5NA_ASSET": V5NA_ASSET, "SDF_ASSET": SDF_ASSET, "SDF_ASSET2": SDF_ASSET2,
    "WARP_CODE": WARP_CODE, "WARP_BUNDLE": WARP_BUNDLE, "CROSS_LIB": CROSS_LIB,
}}

_checks = [("COMP_DIR", COMP_DIR), ("BASE_ASSET", BASE_ASSET), ("MEMBER_ASSET", MEMBER_ASSET),
           ("MODELB({modelb})", V5NA_ASSET), ("  features.json", V5NA_ASSET / "features.json"),
           ("SDF v3.1", SDF_ASSET), ("  SDF code", SDF_ASSET / "code"),
           ("  SDF weights", SDF_ASSET / "weights"),
           ("SDF v3.51", SDF_ASSET2), ("  SDF2 weights", SDF_ASSET2 / "weights"),
           ("WARP_CODE", WARP_CODE), ("WARP_BUNDLE", WARP_BUNDLE), ("CROSS_LIB", CROSS_LIB)]
print("[cfg] exp285 variant={variant} ({cols}列)  WARP=e207  SDF_DECODE=argmin  SDFバンドル=2")
for _k, _p in _checks:
    print(f"[cfg] {{_k:16s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"
'''


def build_notebook(variant: str, spec: dict) -> dict:
    fmt = dict(
        spec, variant=variant,
        local_assets=str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets"),
        local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
        local_sdf2=str(REPO / "wody_wody/kaggle_infer_v3.51"),
        local_modelb=str(HERE / "datasets" / "rogii-exp285-modelb"),
        local_pseudo=str(REPO / "EXP/exp262/artifacts/pseudo_root"),
    )
    cells = [
        md_cell(ATTACH_MD.format(**fmt)),
        code_cell(CONFIG_TMPL.format(**fmt)),
        code_cell(build_engine_source()),
        code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n"),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    engine = build_engine_source()
    # ── エンジン側の不変条件 ────────────────────────────────────────────────
    assert "def build_config():" in engine and "return _CFG" in engine
    assert TRAILER_MARK not in engine, "runner trailer leaked"
    assert "sdf_weight2=cfg[\"SDF_ASSET2\"]" in engine, "2バンドル呼び出しが無い"
    assert "SDF_CONF_COLS" in engine and "_sdf_column_features" in engine
    assert 'anchor_label="exp249"' in engine, "cross anchor は exp249"
    assert "with_sdf=True" in engine
    assert "EXP285_VARIANT" in engine

    for variant, spec in VARIANTS.items():
        nb = build_notebook(variant, spec)
        out = HERE / spec["nb"]
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        loaded = json.loads(out.read_text(encoding="utf-8"))
        cfg_src = "".join(loaded["cells"][1]["source"])
        # ★CLAUDE.md の型不一致罠: str 変数を `/` 演算子で使っていないか
        assert 'Path("/kaggle/input' in cfg_src and "= \"/kaggle" not in cfg_src, \
            f"{variant}: CONFIG に str パスが混入している"
        assert f'os.environ["EXP285_VARIANT"] = "{variant}"' in cfg_src
        assert '"SDF_ASSET2": SDF_ASSET2' in cfg_src
        print(f"[nb] wrote {out.name}  cells={len(nb['cells'])}  variant={variant} "
              f"cols={spec['cols']} modelb={spec['modelb']}")


if __name__ == "__main__":
    main()
