#!/usr/bin/env python3
"""exp287 — 提出用 .ipynb 生成器。

エンジン `infer_exp287.py` をそのまま埋め込み、`build_config()` を CONFIG セルの `_CFG` を返す
スタブに差し替える(exp276 deploy/build_geo_nb.py / exp285 deploy/build_nb.py と同型)。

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

NB_NAME = "submission_exp287_argmin_sg_p3.ipynb"


def build_engine_source() -> str:
    src = (HERE / "infer_exp287.py").read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")
    from_hmm = src[src.index(HMM_MARK):].split(TRAILER_MARK)[0].rstrip("\n")
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code_cell(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.splitlines(keepends=True)}


ATTACH_MD = """# exp287 提出 — **ModelB(exp276 geo_v5na)を1アームとして HMM / WARP / CNN-SDF と線形ブレンド**

**773 honest CV = 6.4932**(held-fold crossfit = strict meta-OOF)。
ModelB 単体 **6.7735**(public LB 5.939)から **−0.280**。M2 は不使用。
[exp279](../../exp279/README.md) 6.5775 / [exp283](../../exp283/README.md) v6arm 6.5766 を **0.10 上回る**。

## パイプライン

```
full249(5fold平均) → WARP(e207 bundle) → CNN-SDF → HMM(exp224) → exp249 anchor
  → sg/member/warp_sg/hmm_sg/sdf_sg → cross(63) → ModelB geo_v5na(411特徴)
  → ★4アーム凸ブレンド:  row-wise Winsor(κ=1.25) → 凸重み → 奇3次
  → submission.csv
```

★**CNN-SDF は1回の forward から2種類作る**(ここが exp276 NB との唯一の構造差):

| 用途 | 作り方 | standalone CV |
|---|---|---|
| **ModelB の特徴** `sdf_base_d` | **v3.1 のみ** 5fold 場平均 → argmin | 8.083 |
| **ブレンドアーム** `sdf_arm_d` | **v3.1+v3.51 の10モデル**場平均 → argmin → **savgol(101,3) future** | **7.490** |

→ ModelB の 411特徴は **1列も変わらない**ので [exp276](../../exp276/README.md) の学習済みモデルをそのまま使う。

## ブレンド係数(exp287 `e284_argmin_sg|P3` の full-fit)

```
Winsor κ = 1.25  (row-wise: median ± 1.25·std)
w = ModelB 0.44881 / WARP 0.09199 / HMM 0.09156 / SDF_arm 0.36764   (和=1)
odd cubic = 1.10231·v  −0.005959·v|v|  +0.00013105·v³
```

## ★アタッチが必要な外部データセット

| # | データセット名 | Kaggle 絶対パス | 必須 | 中身 |
|---|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction(コンペ) | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ | test/ |
| 2 | **rogii-exp276-geo-assets**(既存・exp276 と共有) | `/kaggle/input/rogii-exp276-geo-assets` | ✅ | full249/ memberpath/ warp/ cross/ **modelb_geo_v5na/** |
| 3 | **rogii-cnn-sdf-v31**(既存・exp265/exp276 と共有) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ | `code/` + `weights/fold_{{0..4}}_best.pth` |
| 4 | **rogii-cnn-sdf-v351**(既存・exp285 と共有) | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | ✅ | `weights/fold_{{0..4}}_best.pth`(code は #3 を使う) |

データセット #2 内部: `full249/`(exp242 well-fold 正準デプロイ)・`memberpath/`(sg/member online lib + selector)・
`warp/`(deploy_warp.py + warp_raw_bundle.pt = e207)・`cross/`(with_sdf 対応)・
`modelb_geo_v5na/`(features.json 411列 + model_fold{{1-5}}.txt)。

## 実行設定

- **Accelerator: GPU(T4)**。SDF(torch)は HMM(numba.cuda)より前に走り、終了時に GPU を解放する(OOM 回避)。
- ネット無効。出力 `/kaggle/working/submission.csv`。
- スモーク実行: 環境変数 `ROGII_MAX_TEST_WELLS=N` で先頭 N 井のみ。
- SDF 復号は `SDF_DECODE=argmin` 固定(viterbi は [[exp284]] で LB 6倍罰)。
- ★SDF は **2バンドル10モデル**を回すので、exp276 NB より SDF 段の時間が約2倍(実測で数分レベル)。

## ⚠️ 注意(事前に登録した予測)

**public LB は CV ほど改善しない可能性が高い**。理由:
(a) ModelB geo_v5na は既に LB **5.939** と public-favorable 側に寄っており、CV を取りに行く改変は gap を縮める方向、
(b) [[exp283]] では ΔCV −0.204 が ΔLB +0.204 に反転した実績がある。
**判定軸は 773 honest CV(= private 期待)**([[exp175]])。本提出は **CV→LB の転移率を測るための1枠**。
"""

CONFIG_TMPL = '''# ============================================================================
# 🗂️ パス設定(★ここ1セルに集約。編集はここだけ)— CLAUDE.md ルール準拠
#   全パス Path 型(下流 `/` 演算子前提)。glob 自動探索なし。
# ============================================================================
import os
from pathlib import Path

os.environ["WARP_VARIANT"] = "e207"       # WARP e207 raw(正準デプロイ)
os.environ["SDF_DECODE"] = "argmin"       # ★argmin 固定。viterbi は LB +0.643 の損

try:
    __file__  # noqa: B018
except NameError:
    __file__ = os.path.join(os.getcwd(), "{nb}")

# ---- #2 自己完結アセット(exp276 と共有)----
ASSETS = Path("/kaggle/input/rogii-exp276-geo-assets")
_LOCAL = Path("{local_assets}")
if not ASSETS.exists() and _LOCAL.exists():
    ASSETS = _LOCAL

# ---- #3 CNN-SDF v3.1(code + weights)----
SDF_ASSET = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
_SDF_LOCAL = Path("{local_sdf}")
if not SDF_ASSET.exists() and _SDF_LOCAL.exists():
    SDF_ASSET = _SDF_LOCAL

# ---- #4 CNN-SDF v3.51(★weights のみ使う。code は #3 と同一)----
SDF_ASSET2 = Path("/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51")
_SDF2_LOCAL = Path("{local_sdf2}")
if not SDF_ASSET2.exists() and _SDF2_LOCAL.exists():
    SDF_ASSET2 = _SDF2_LOCAL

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
V5NA_ASSET   = ASSETS / "modelb_geo_v5na"   # features.json(411) + model_fold{{1-5}}.txt
WARP_CODE    = ASSETS / "warp"
WARP_BUNDLE  = ASSETS / "warp" / "warp_raw_bundle.pt"
CROSS_LIB    = ASSETS / "cross"             # build_cross_features.py(with_sdf 対応)

_CFG = {{
    "COMP_DIR": COMP_DIR, "BASE_ASSET": BASE_ASSET, "MEMBER_ASSET": MEMBER_ASSET,
    "V5NA_ASSET": V5NA_ASSET, "SDF_ASSET": SDF_ASSET, "SDF_ASSET2": SDF_ASSET2,
    "WARP_CODE": WARP_CODE, "WARP_BUNDLE": WARP_BUNDLE, "CROSS_LIB": CROSS_LIB,
}}

_checks = [("COMP_DIR", COMP_DIR), ("BASE_ASSET", BASE_ASSET), ("MEMBER_ASSET", MEMBER_ASSET),
           ("V5NA_ASSET", V5NA_ASSET),
           ("SDF v3.1", SDF_ASSET), ("  SDF code", SDF_ASSET / "code"),
           ("  SDF weights", SDF_ASSET / "weights"),
           ("SDF v3.51", SDF_ASSET2), ("  SDF2 weights", SDF_ASSET2 / "weights"),
           ("WARP_CODE", WARP_CODE), ("WARP_BUNDLE", WARP_BUNDLE), ("CROSS_LIB", CROSS_LIB)]
print("[cfg] exp287 4arm blend  WARP_VARIANT=e207  SDF_DECODE=argmin  CV_ref=6.4932")
for _k, _p in _checks:
    print(f"[cfg] {{_k:14s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"
'''


def build_notebook() -> dict:
    config = CONFIG_TMPL.format(
        nb=NB_NAME,
        local_assets=str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets"),
        local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
        local_sdf2=str(REPO / "wody_wody/kaggle_infer_v3.51"),
        local_pseudo=str(REPO / "EXP/exp262/artifacts/pseudo_root"),
    )
    cells = [
        md_cell(ATTACH_MD),
        code_cell(config),
        code_cell(build_engine_source()),
        code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n"),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    engine = build_engine_source()
    cfg_src = CONFIG_TMPL

    checks = [
        ("build_config スタブ", "def build_config():" in engine and "return _CFG" in engine),
        ("runner trailer が漏れていない", TRAILER_MARK not in engine),
        ("2バンドル呼び出し", 'sdf_weight2=cfg["SDF_ASSET2"]' in engine),
        ("savgol future", "def _savgol_future(" in engine and "SAVGOL_WINDOW, SAVGOL_POLY = 101, 3" in engine),
        ("feat/arm 分離ゲート", "feat と arm が同一" in engine),
        ("cross with_sdf", "with_sdf=True" in engine),
        ("411列 assert", "!= 411" in engine),
        ("cross anchor=exp249", 'anchor_label="exp249"' in engine),
        ("4アームブレンド", "BLEND_W" in engine and "BLEND_CUBIC" in engine and "BLEND_KAPPA" in engine),
        ("direct が残っていない", "PairGate を呼ばず" not in engine),
        ("CONFIG に SDF_ASSET2", '"SDF_ASSET2": SDF_ASSET2' in cfg_src),
        ("CONFIG は全て Path", cfg_src.count("Path(") >= 8 and "str(" not in cfg_src.split("_CFG")[0]),
    ]
    for name, ok in checks:
        print(f"[check] {'OK  ' if ok else 'FAIL'} {name}")
    if not all(ok for _, ok in checks):
        raise SystemExit("build_nb: 事前チェックに失敗")

    # 重みの健全性(和1・非負)を生成時にも見る([[simplex-grid-must-be-cross-checked-with-slsqp]] の 0.99 バグ対策)
    ns: dict = {}
    for line in engine.splitlines():
        if line.startswith(("BLEND_W", "BLEND_CUBIC", "BLEND_KAPPA")):
            exec(line, ns)  # noqa: S102 - 自分で書いた定数行のみ
    w = ns["BLEND_W"]
    assert abs(sum(w) - 1.0) < 1e-9 and all(x >= 0 for x in w), f"BLEND_W bad: {w} sum={sum(w)}"
    print(f"[check] OK   BLEND_W sum={sum(w):.12f} kappa={ns['BLEND_KAPPA']}")

    nb = build_notebook()
    out = HERE / NB_NAME
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    json.loads(out.read_text(encoding="utf-8"))
    print(f"[nb] wrote {out}  cells={len(nb['cells'])}")


if __name__ == "__main__":
    main()
