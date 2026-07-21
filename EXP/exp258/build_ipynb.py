#!/usr/bin/env python3
"""exp258: exp257 アンカー版カーネル(.py)を Kaggle 提出用 .ipynb に変換する。

  EXP/exp008/.venv/bin/python EXP/exp258/build_ipynb.py
    src: rogii-exp258-scheme2-exp257anchor-5cand-v001.py (build_exp257anchor_kernel.py の生成物)
    -> submission_exp258_exp257anchor_5cand.ipynb

構成(CLAUDE.md の .ipynb ルール準拠):
  cell0 (md)   : タイトル + アタッチ表(8アセット)
  cell1 (code) : 🗂️ パス設定 = 全アセットの絶対パスを env で集約(ここだけ直せば済む)+ 存在チェック
  cell2 (code) : カーネル本体(.py 全文)。末尾 `if __name__=="__main__": main()` はノートでも発火

★finder は全て env override(ROGII_*_ASSET / DATA_DIR)を第一候補に持つので、
  cell1 で env を設定するだけでパスを完全制御できる(finder ロジックは不変=移植リスクなし)。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "rogii-exp258-scheme2-exp257anchor-5cand-v001.py"
OUT = HERE / "submission_exp258_exp257anchor_5cand.ipynb"

kernel_src = SRC.read_text(encoding="utf-8")
if kernel_src.startswith("#!"):
    kernel_src = kernel_src.split("\n", 1)[1]

# ★notebook shim: セルには __file__ が無い(スクリプト時のみ定義)。
#   materialize_public_source / materialize_member_source / configure_sg_modules が
#   Path(__file__) を参照するので定義しておく。first candidate(/kaggle/working/...)は
#   存在せず asset_root/SOURCE_NAME に自動フォールバックする。
NOTEBOOK_SHIM = (
    '# --- notebook shim: .py 用の __file__ を定義(セルでは未定義。materialize_*_source 等が参照)---\n'
    'if "__file__" not in globals():\n'
    '    __file__ = "/kaggle/working/rogii_exp258_kernel.py"\n\n'
)
kernel_src = NOTEBOOK_SHIM + kernel_src

MD0 = """# exp258 — Scheme2 保守ゲート × **exp257 アンカー**(full249+film_e6 2seed+HMM) 提出【5候補】

チームメイトの Scheme2 保守ゲート(既定アンカー据置・候補が強く勝った時だけ `move=0.70*clip(±6ft)`)の
**アンカーの中身**を [exp257](../exp257/README.md) の 3-arm ブレンドに差し替え、
[exp255](../exp255/README.md) では資産不足で外していた **modelb_v2 候補を復活**させた 5候補版。

```
gate_anchor = 0.60*full249 + 0.20*film_e6(2seed) + 0.20*HMM     ← exp257(重みは exp249 から不変)
候補プール  = sg_prop / upf_sg_modelb / upf_level / modelb_v2 / full249(=上のアンカー)
```

## ★★WARP 系は 2 系統を**両方**走らせる(役割が別・二重計上ではない)

| 系統 | モジュール / 重み | 使い道 |
|---|---|---|
| **film_e6 2seed**(exp253) | `deploy_geom.py` + bundle 2本 | **アンカーの 0.20 枠のみ** |
| **exp207 WARP** | `deploy_warp.py` + `warp_raw_bundle.pt` | **modelb_v2 の入力特徴のみ**(アンカーには入らない) |

ModelB-v2 の manifest が `anchor_policy: "Test must use full249 5fold mean plus deployed WARP path
before generating sidecars"` / `requires_warp_asset: "exp207-warp deploy_warp.py + warp_raw_bundle.pt"`
と明示しており、`warp_base_d` と `warp_sg_*`(17特徴)は **exp207 WARP の OOF で学習済み**。
ここに film_e6 を流すと train/test 分布不一致で候補が壊れるため、**modelb_v2 用は exp207 WARP 据え置き**。

## 🗂️ アタッチが必要な外部データセット(**8つ**)

| # | 用途 | Kaggle 上の絶対パス(既定) | 必須 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ |
| 2 | public-train19 LGB 5fold(full249 特徴生成 source 含む) | `/kaggle/input/rogii-public-train19-lgb5fold-assets` | ✅ |
| 3 | full249+UPF-level LGB 5fold | `/kaggle/input/rogii-full249-upflevel-lgb5fold-assets-v001` | ✅ |
| 4 | sg_path LGB 5fold + selector | `/kaggle/input/rogii-public-train19-sgpath-lgb5fold-assets` | ✅ |
| 5 | UPF+sg_path ModelB | `/kaggle/input/rogii-upflevel-sgpath-modelb-assets-v001` | ✅ |
| 6 | **WARP(exp207)** = `deploy_warp.py` + `warp_raw_bundle.pt` → **modelb_v2 特徴専用** | `/kaggle/input/rogii-warp-arm-v001` | ✅ |
| 7 | ★**member-path**(online sg/memb サイドカー生成) | `/kaggle/input/rogii-online-common-memberpath-assets-v001` | ✅ |
| 8 | ★**ModelB-v2 warpsg**(329特徴 LGB 5fold) | `/kaggle/input/rogii-modelb-v2-warpsg-assets-v001` | ✅ |
| 9 | ★**film_e6**(exp253) = `deploy_geom.py` + bundle 2本 → **アンカー専用** | `/kaggle/input/datasets/taka3776toshi/rogii-exp253-film-e5` | ✅ |

★ #7/#8 は `yiyu_/rogii_memberpath_modelb_v2_assets_pack_20260718/assets/` の 2 ディレクトリを
そのまま Kaggle Dataset として上げたもの(exp255 では手元に無く除外していた)。
★ #9 は exp253 / exp257 の提出で使ったものと**同一**(`warp_film_e6_raw_bundle.pt` +
`warp_film_e6_s777_raw_bundle.pt` = ★`raw` の方。ema は使わない)= **再アップ不要**。

- **Accelerator = GPU T4** ← 必須(HMM の numba.cuda)。film_e6 / WARP は内部で CPU 強制、LGB も CPU。
- 出力: `submission.csv`(id, tvt)。GPU 無し環境では config セルの `ROGII_HMM_STRICT=0` で persistence フォールバック。
- ⚠ **推論時間**: film_e6 は 2seed=10モデルなので WARP アーム相当の約2倍。exp255 + film_e6(10モデル)
  + modelb_v2(member-path サイドカー生成)の分だけ exp255 より長い。
- ★**パスは次の「🗂️ パス設定」セル1つに集約**(自動探索なし。アタッチ名が違う時はここだけ直す)。
"""

CELL_CFG = r'''# =========================================================
# 🗂️ パス設定  ここだけ直せば全て済む(finder は env override を第一候補にする)
# =========================================================
import os
from pathlib import Path

# ---- コンペデータ + 8 アセットの絶対パス(既定 = Kaggle 標準マウント)----
COMP_DIR             = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
PUBLIC_TRAIN19_ASSET = "/kaggle/input/rogii-public-train19-lgb5fold-assets"
UPFLEVEL_ASSET       = "/kaggle/input/rogii-full249-upflevel-lgb5fold-assets-v001"
SGPATH_ASSET         = "/kaggle/input/rogii-public-train19-sgpath-lgb5fold-assets"
UPF_SG_MODELB_ASSET  = "/kaggle/input/rogii-upflevel-sgpath-modelb-assets-v001"
# ★exp207 WARP: modelb_v2 の warp_base_d / warp_sg_* 専用(アンカーには入らない)
WARP_ASSET           = "/kaggle/input/rogii-warp-arm-v001"
# ★member-path / ModelB-v2(exp255 では手元に無く除外していた teammate 資産)
MEMBER_ASSET         = "/kaggle/input/rogii-online-common-memberpath-assets-v001"
MODELB_ASSET         = "/kaggle/input/rogii-modelb-v2-warpsg-assets-v001"
# ★film_e6(exp253): アンカーの 0.20 枠専用。bundle は raw を 2本(seed49 + seed777)
GEOM_ASSET           = "/kaggle/input/datasets/taka3776toshi/rogii-exp253-film-e5"
GEOM_BUNDLES         = ["warp_film_e6_raw_bundle.pt", "warp_film_e6_s777_raw_bundle.pt"]

# ---- finder はこの env を最優先で読む(下のカーネルセルは一切編集不要)----
os.environ["DATA_DIR"]                   = COMP_DIR
os.environ["ROGII_PUBLIC_TRAIN19_ASSET"] = PUBLIC_TRAIN19_ASSET
os.environ["ROGII_UPFLEVEL_ASSET"]       = UPFLEVEL_ASSET
os.environ["ROGII_SGPATH_ASSET"]         = SGPATH_ASSET
os.environ["ROGII_UPF_SG_MODELB_ASSET"]  = UPF_SG_MODELB_ASSET
os.environ["ROGII_WARP_ASSET"]           = WARP_ASSET
os.environ["ROGII_MEMBER_ASSET"]         = MEMBER_ASSET
os.environ["ROGII_MODELB_ASSET"]         = MODELB_ASSET
os.environ["ROGII_GEOM_ASSET"]           = GEOM_ASSET
os.environ["ROGII_GEOM_BUNDLES"]         = ",".join(GEOM_BUNDLES)   # ★カーネル import 前に必須

# HMM(exp224 numba.cuda)。1=GPU必須で厳格 / 0=GPU無ければ persistence(drift_hmm=0)にフォールバック
os.environ["ROGII_HMM_STRICT"] = "1"
# ローカル smoke 用(0=全井)。Kaggle 本番は 0 のまま
os.environ.setdefault("ROGII_MAX_TEST_WELLS", "0")

# ---- 存在チェック(書き換え漏れを即検知)----
_checks = [
    ("COMP_DIR",              Path(COMP_DIR)),
    ("  test/",               Path(COMP_DIR) / "test"),
    ("  sample_submission",   Path(COMP_DIR) / "sample_submission.csv"),
    ("PUBLIC_TRAIN19_ASSET",  Path(PUBLIC_TRAIN19_ASSET)),
    ("  feature_columns",     Path(PUBLIC_TRAIN19_ASSET) / "feature_columns.json"),
    ("UPFLEVEL_ASSET",        Path(UPFLEVEL_ASSET)),
    ("SGPATH_ASSET",          Path(SGPATH_ASSET)),
    ("  sg_path_online_lib",  Path(SGPATH_ASSET) / "sg_path_online_lib.py"),
    ("UPF_SG_MODELB_ASSET",   Path(UPF_SG_MODELB_ASSET)),
    ("WARP_ASSET (modelb用)", Path(WARP_ASSET)),
    ("  deploy_warp.py",      Path(WARP_ASSET) / "deploy_warp.py"),
    ("  warp_raw_bundle.pt",  Path(WARP_ASSET) / "warp_raw_bundle.pt"),
    ("MEMBER_ASSET",          Path(MEMBER_ASSET)),
    ("  member_path_online_lib", Path(MEMBER_ASSET) / "member_path_online_lib.py"),
    ("MODELB_ASSET",          Path(MODELB_ASSET)),
    ("  feature_columns",     Path(MODELB_ASSET) / "feature_columns.json"),
    ("GEOM_ASSET (アンカー)", Path(GEOM_ASSET)),
    ("  deploy_geom.py",      Path(GEOM_ASSET) / "deploy_geom.py"),
] + [(f"  bundle[{i}]", Path(GEOM_ASSET) / b) for i, b in enumerate(GEOM_BUNDLES)]
_missing = []
for _n, _p in _checks:
    _ok = _p.exists()
    print(("OK    " if _ok else "⚠ MISSING ") + f"{_n} = {_p}")
    if not _ok:
        _missing.append(str(_p))
print(f"\n[paths] missing={len(_missing)}")

# ModelB-v2 の fold は直置き or zip のどちらでもよい
_mb_folds = Path(MODELB_ASSET) / "final_lgb_modelb_v2_warpsg_rel_folds"
print("modelb folds:", "dir" if _mb_folds.exists() else ("zip" if _mb_folds.with_suffix(".zip").exists() else "⚠ NONE"))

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
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

# ★assert は JSON エスケープ前の生ソースに対して行う(json.dumps だと `"` が `\"` になる)
txt = MD0 + CELL_CFG + kernel_src
# --- 健全性チェック ---
assert "from hmm2_gpu import" not in txt and "cache=True" not in txt
assert "run_batch_cuda" in txt and "predict_hmm_drift" in txt
# ★exp258 固有: 2 系統の WARP が両方生きていること
assert "import deploy_geom as geom" in txt, "film_e6 が入っていない"
assert "import deploy_warp as warp" in txt, "🔴 exp207 WARP が消えている(modelb_v2 が壊れる)"
assert "warp_film_e6_raw_bundle.pt" in txt and "warp_film_e6_s777_raw_bundle.pt" in txt
assert ".load_bundles(" not in txt, "load_bundles(複数形)は古い deploy_geom.py で落ちる"
# ★重みが exp249/exp257 から動いていないこと
assert "W_F249, W_GEOM, W_HMM = 0.60, 0.20, 0.20" in txt, "🔴 重みが動いている"
# ★5候補が維持されていること
assert '"sg_prop", "upf_sg_modelb", "upf_level", "modelb_v2", "full249"' in txt, "🔴 5候補でない"
# ★config セルの env が全て設定されていること(finder の第一候補)
for _env in ["DATA_DIR", "ROGII_PUBLIC_TRAIN19_ASSET", "ROGII_UPFLEVEL_ASSET", "ROGII_SGPATH_ASSET",
             "ROGII_UPF_SG_MODELB_ASSET", "ROGII_WARP_ASSET", "ROGII_MEMBER_ASSET",
             "ROGII_MODELB_ASSET", "ROGII_GEOM_ASSET", "ROGII_GEOM_BUNDLES"]:
    assert f'os.environ["{_env}"]' in txt, f"config セルに {_env} が無い"

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"[build] wrote {OUT} (cells={len(nb['cells'])}, kernel lines={len(kernel_src.splitlines())})")
