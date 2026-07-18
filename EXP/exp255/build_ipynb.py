#!/usr/bin/env python3
"""exp255: exp249 アンカー版カーネル(.py)を Kaggle 提出用 .ipynb に変換する。

  EXP/exp008/.venv/bin/python EXP/exp255/build_ipynb.py
    src: rogii-exp2-scheme2-exp249anchor-modelb-v001.py  (build_exp249anchor_kernel.py の生成物)
    -> submission_exp255_exp249anchor.ipynb

構成(CLAUDE.md の .ipynb ルール準拠):
  cell0 (md)   : タイトル + アタッチ表
  cell1 (code) : 🗂️ パス設定 = 全アセットの絶対パスを env で集約(ここだけ直せば済む)+ 存在チェック
  cell2 (code) : カーネル本体(.py 全文)。末尾 `if __name__=="__main__": main()` はノートでも発火

★finder は全て env override(ROGII_*_ASSET / DATA_DIR)を第一候補に持つので、
  cell1 で env を設定するだけでパスを完全制御できる(finder ロジックは不変=移植リスクなし)。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "rogii-exp255-scheme2-exp249anchor-4cand-v001.py"
OUT = HERE / "submission_exp255_exp249anchor.ipynb"

kernel_src = SRC.read_text(encoding="utf-8")
# shebang はノートでは不要(害はないが落としておく)
if kernel_src.startswith("#!"):
    kernel_src = kernel_src.split("\n", 1)[1]

# ★notebook shim: セルには __file__ が無い(スクリプト時のみ定義)。
#   materialize_public_source / configure_sg_modules が Path(__file__) を参照するので定義しておく。
#   first candidate(/kaggle/working/...)は存在せず asset_root/SOURCE_NAME に自動フォールバックする。
NOTEBOOK_SHIM = (
    '# --- notebook shim: .py 用の __file__ を定義(セルでは未定義。materialize_*_source 等が参照)---\n'
    'if "__file__" not in globals():\n'
    '    __file__ = "/kaggle/working/rogii_exp255_kernel.py"\n\n'
)
kernel_src = NOTEBOOK_SHIM + kernel_src

MD0 = """# exp255 — Scheme2 保守ゲート × **exp249 アンカー**(full249+WARP+HMM) 提出【B案/4候補】

チームメイトの Scheme2 保守ゲート(既定アンカー据置・候補が強く勝った時だけ `move=0.70*clip(±6ft)`)の
**アンカーの中身だけ**を [exp249](https://) の 3-arm ブレンドに差し替えたもの。

```
gate_anchor = 0.60*full249 + 0.20*WARP + 0.20*HMM   (exp249 = public LB 6.558 の実物比率)
```

ゲート本体は不変。**B案: modelb_v2 候補を外した 4候補**(sg_prop / upf_level / upf_sg_modelb / full249)。
→ member-path / ModelB-v2 データセットは**不要**、必要アセットは下表の6つのみ。WARP はブレンド内 0.20 で
一度だけ登場(旧 warp35 混合を置換=二重計上なし)。HMM(exp224 GPU 融合カーネル)は学習済み重み不要でこのNBに inline。

## 🗂️ アタッチが必要な外部データセット(6つ)

| 用途 | Kaggle 上の絶対パス(既定) | 必須 |
|---|---|---|
| コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ |
| public-train19 LGB 5fold(full249 特徴生成 source 含む) | `/kaggle/input/rogii-public-train19-lgb5fold-assets` | ✅ |
| full249+UPF-level LGB 5fold | `/kaggle/input/rogii-full249-upflevel-lgb5fold-assets-v001` | ✅ |
| sg_path LGB 5fold + selector | `/kaggle/input/rogii-public-train19-sgpath-lgb5fold-assets` | ✅ |
| UPF+sg_path ModelB | `/kaggle/input/rogii-upflevel-sgpath-modelb-assets-v001` | ✅ |
| WARP(deploy_warp.py + warp_raw_bundle.pt = exp207 raw) | `/kaggle/input/rogii-warp-arm-v001` | ✅ |

- **Accelerator = GPU T4** ← 必須(HMM の numba.cuda)。WARP は内部で CPU 強制、LGB も CPU。
- 出力: `submission.csv`(id, tvt)。HMM が無い/GPU 無い環境では config セルの `ROGII_HMM_STRICT=0` で persistence フォールバック。
- ★**パスは次の「🗂️ パス設定」セル1つに集約**(自動探索なし。アタッチ名が違う時はここだけ直す)。
"""

CELL_CFG = r'''# =========================================================
# 🗂️ パス設定  ここだけ直せば全て済む(finder は env override を第一候補にする)
# =========================================================
import os
from pathlib import Path

# ---- コンペデータ + 6 アセットの絶対パス(既定 = Kaggle 標準マウント)。B案は member/modelb 不要 ----
COMP_DIR            = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
PUBLIC_TRAIN19_ASSET = "/kaggle/input/rogii-public-train19-lgb5fold-assets"
UPFLEVEL_ASSET      = "/kaggle/input/rogii-full249-upflevel-lgb5fold-assets-v001"
SGPATH_ASSET        = "/kaggle/input/rogii-public-train19-sgpath-lgb5fold-assets"
UPF_SG_MODELB_ASSET = "/kaggle/input/rogii-upflevel-sgpath-modelb-assets-v001"
WARP_ASSET          = "/kaggle/input/rogii-warp-arm-v001"

# ---- finder はこの env を最優先で読む(下のカーネルセルは一切編集不要)----
os.environ["DATA_DIR"]                  = COMP_DIR
os.environ["ROGII_PUBLIC_TRAIN19_ASSET"] = PUBLIC_TRAIN19_ASSET
os.environ["ROGII_UPFLEVEL_ASSET"]      = UPFLEVEL_ASSET
os.environ["ROGII_SGPATH_ASSET"]        = SGPATH_ASSET
os.environ["ROGII_UPF_SG_MODELB_ASSET"] = UPF_SG_MODELB_ASSET
os.environ["ROGII_WARP_ASSET"]          = WARP_ASSET

# HMM(exp224 numba.cuda)。1=GPU必須で厳格 / 0=GPU無ければ persistence(drift_hmm=0)にフォールバック
os.environ["ROGII_HMM_STRICT"] = "1"
# ローカル smoke 用(0=全井)。Kaggle 本番は 0 のまま
os.environ.setdefault("ROGII_MAX_TEST_WELLS", "0")

# ---- 存在チェック(書き換え漏れを即検知)----
_checks = [
    ("COMP_DIR",             Path(COMP_DIR)),
    ("  test/",              Path(COMP_DIR) / "test"),
    ("  sample_submission",  Path(COMP_DIR) / "sample_submission.csv"),
    ("PUBLIC_TRAIN19_ASSET", Path(PUBLIC_TRAIN19_ASSET)),
    ("  feature_columns",    Path(PUBLIC_TRAIN19_ASSET) / "feature_columns.json"),
    ("UPFLEVEL_ASSET",       Path(UPFLEVEL_ASSET)),
    ("SGPATH_ASSET",         Path(SGPATH_ASSET)),
    ("  sg_path_online_lib", Path(SGPATH_ASSET) / "sg_path_online_lib.py"),
    ("UPF_SG_MODELB_ASSET",  Path(UPF_SG_MODELB_ASSET)),
    ("WARP_ASSET",           Path(WARP_ASSET)),
    ("  deploy_warp.py",     Path(WARP_ASSET) / "deploy_warp.py"),
    ("  warp bundle",        Path(WARP_ASSET) / "warp_raw_bundle.pt"),
]
for _n, _p in _checks:
    print(("OK    " if _p.exists() else "⚠ MISSING ") + f"{_n} = {_p}")

# GPU 確認(HMM の numba.cuda)
try:
    from numba import cuda
    print("cuda.is_available():", cuda.is_available())
    if os.environ["ROGII_HMM_STRICT"] == "1":
        assert cuda.is_available(), "GPU を ON に(Settings -> Accelerator -> GPU T4)。または ROGII_HMM_STRICT=0"
except Exception as _e:
    print("[warn] numba.cuda check:", _e)
'''


def code(src: str, cid: str) -> dict:
    return {"cell_type": "code", "id": cid, "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src: str, cid: str) -> dict:
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {
    "cells": [md(MD0, "cell-intro"), code(CELL_CFG, "cell-paths"), code(kernel_src, "cell-kernel")],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"[build] wrote {OUT} (cells={len(nb['cells'])}, kernel lines={len(kernel_src.splitlines())})")
