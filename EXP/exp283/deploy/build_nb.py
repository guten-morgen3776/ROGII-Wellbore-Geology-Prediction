#!/usr/bin/env python3
"""exp283 — 提出用 .ipynb 生成器(exp276 deploy/build_geo_nb.py の 2-variant 版)。

エンジン `infer_exp283.py` をそのまま埋め込み、`build_config()` を CONFIG セルの `_CFG` を
返すスタブに差し替える。CLAUDE.md「提出NB運用ルール」準拠:
  - 先頭 markdown に **アタッチが必要な外部データセット**を絶対パス付きで列挙
  - ★パスは冒頭の CONFIG コードセル **1つ**に集約(自動探索なし)。存在チェック付き
  - 全 Path 型で渡す(`/` 演算子を使うコードがあるため文字列にしない)

  python3 build_nb.py            # 結果 JSON があれば CV 値を自動で埋める
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent.parent

HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'

VARIANTS = {
    "linear5": dict(
        nb="submission_exp283_linear5.ipynb",
        title="線形5アーム凸ブレンド(GBDT 不使用)",
        desc=("full249 / WARP(e207) / HMM(exp224) / CNN-SDF(v3.1) / **M2(exp233)** の "
              "**凍結重み凸ブレンド** `w = 0.25/0.00/0.15/0.40/0.20`。GBDT スタックを一切通さない。"),
        needs_modelb=False, cols=None),
    "v6arm": dict(
        nb="submission_exp283_v6arm.ipynb",
        title="★ModelB v6arm(exp276 geo_v5na 411列 + m2_base_d + cross_m2 19列 = 431列)",
        desc=("exp276 geo_v5na のパイプラインに **M2 の予測値 + 四原点不一致 cross 19列** を"
              "足した ModelB。773 honest CV **6.5766**(v5na 6.7807 比 −0.2041、"
              "うち M2 の正味は対照実験 v6ctl で切り分けて **−0.1789**)。"),
        needs_modelb=True, cols=431),
    # ⚠v6mat(材料15列のみ, 426列)は提出候補から外した:
    #   CV 6.7120(−0.0687)で凍結線形の壁 6.6508 に負ける(README §11 の P3 反証)。
    # ⚠v6full(481列)も外した: v6arm との差 −0.0038 は paired CI が 0 を跨ぐ(検出不能)のに
    #   m2 sg pass sidecar のアタッチが増えるため、費用対効果が無い。
}


def build_engine_source() -> str:
    src = (HERE / "infer_exp283.py").read_text(encoding="utf-8")
    head = src[: src.index(HEAD_MARK)].rstrip("\n")
    from_hmm = src[src.index(HMM_MARK):].split(TRAILER_MARK)[0].rstrip("\n")
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    return head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"


def md_cell(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code_cell(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.splitlines(keepends=True)}


ATTACH_MD = """# exp283 提出 — {title}

{desc}

★**M2 = [exp233](../../exp233/README.md) の局所線形 path-integral**(純幾何・**GR 不使用**、773 honest CV 9.3354)。
既存4アームと機序が直交し、縮み除去後の残差相関は HMM 0.13 / SDF 0.18 / WARP 0.22 / full249 0.41。

## 773 honest CV(geo_kmeans fold)

{cvtable}

## ★アタッチが必要な外部データセット

| # | データセット名 | Kaggle 絶対パス | 必須 | 中身 |
|---|---|---|---|---|
| 1 | rogii-wellbore-geology-prediction(コンペ) | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅ | train/ test/ sample_submission.csv |
| 2 | **rogii-exp276-geo-assets**(exp276 と共有・既存) | `/kaggle/input/rogii-exp276-geo-assets` | ✅ | full249/ memberpath/ warp/ cross/ |
| 3 | **rogii-cnn-sdf-v31**(exp265/exp276 と共有・既存) | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅ | code/ + weights/fold_{{0..4}}_best.pth |
| 4 | **rogii-exp283-m2**(新規) | `/kaggle/input/rogii-exp283-m2/m2lib` | ✅ | `m2_arm.py`(M2 推論ライブラリ。重み不要・numpy のみ) |
{ds5}

★**M2 は学習済み重みを持たない**。提出時に `train/` の 773井から場と κ をその場でフィットする
(約30秒、numpy のみ)。よってアタッチするのはコード1ファイルだけ。

## 実行設定
- **Accelerator: GPU(T4)**。SDF(torch)は HMM(numba.cuda)の前に走り解放(OOM 回避)。ネット無効。
- 出力 `/kaggle/working/submission.csv`。スモーク: 環境変数 `ROGII_MAX_TEST_WELLS=N`。
- モードは CONFIG セルの `EXP283_MODE`(= `{variant}`)で決まる。
"""

CONFIG_CELL = '''# ============================================================================
#  🗂️ パス設定 — ★変更が必要なのはこのセルだけ★
#    (CLAUDE.md「提出NBは冒頭1セルにパスを集約。自動探索は使わない」に準拠)
# ============================================================================
import os
from pathlib import Path

os.environ["EXP283_MODE"] = "{variant}"     # ★linear5 / v6arm
os.environ["WARP_VARIANT"] = "e207"         # WARP e207 raw(正準デプロイ)
os.environ["SDF_DECODE"] = "argmin"         # ★argmin(CV 8.083)。viterbi は LB +0.643 の損

# ★★notebook セルには __file__ が無い。エンジンは materialize_source() 等5箇所で
#   Path(__file__) を使うので、ここで定義しておかないと NameError で落ちる
#   (exp276 build_geo_nb.py と同じシム。[[kaggle-script-kernel-to-ipynb-pitfalls]])
try:
    __file__  # noqa: B018
except NameError:
    __file__ = os.path.join(os.getcwd(), "{nb}")

COMP_DIR    = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
BASE_ASSET  = Path("/kaggle/input/rogii-exp276-geo-assets/full249")
MEMBER_ASSET= Path("/kaggle/input/rogii-exp276-geo-assets/memberpath")
WARP_CODE   = Path("/kaggle/input/rogii-exp276-geo-assets/warp")
WARP_BUNDLE = Path("/kaggle/input/rogii-exp276-geo-assets/warp/warp_raw_bundle.pt")
CROSS_LIB   = Path("/kaggle/input/rogii-exp283-m2/m2lib")      # ★add_cross_m2 入りの版
SDF_ASSET   = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
M2_LIB      = Path("/kaggle/input/rogii-exp283-m2/m2lib")      # ★m2_arm.py
MODELB      = {modelb_path}

_CFG = dict(COMP_DIR=COMP_DIR, BASE_ASSET=BASE_ASSET, MEMBER_ASSET=MEMBER_ASSET,
            WARP_CODE=WARP_CODE, WARP_BUNDLE=WARP_BUNDLE, CROSS_LIB=CROSS_LIB,
            SDF_ASSET=SDF_ASSET, M2_LIB=M2_LIB, V5NA_ASSET=MODELB, _V5NA_UNUSED=MODELB)

_missing = []
for _lbl, _p in _CFG.items():
    if _p is None:
        print(f"[cfg] {{_lbl:12s}} (このモードでは未使用)")
        continue
    _ok = Path(_p).exists()
    if not _ok:
        _missing.append(_lbl)
    print(f"[cfg] {{_lbl:12s}} {{'OK       ' if _ok else '⚠ MISSING'}} {{_p}}")
assert not _missing, (
    f"アセットが見つかりません: {{_missing}} — 上のパスを実際のマウント先に直してください。"
    " Kaggle のマウント先は /kaggle/input/<dataset-slug> のほか"
    " /kaggle/input/datasets/<user>/<slug>/<slug> になることがあります。")
print(f"[cfg] __file__ shim = {{__file__}}")
'''

RUN_CELL = '''# ============================================================================
#  実行 → /kaggle/working/submission.csv
# ============================================================================
main()
'''


def cvtable() -> str:
    ev = EXP / "artifacts" / "eval" / "eval_m2.json"
    lin = EXP / "artifacts" / "linear" / "blend_linear.json"
    rows = ["| 構成 | 773 honest CV |", "|---|---:|"]
    if lin.exists():
        L = json.loads(lin.read_text())
        rows.append(f"| exp265 凍結アンカー(既存 team 最良の土台) | {L['anchor_exp265_frozen']:.4f} |")
        rows.append(f"| 凍結4アーム(M2 なし) | {L['frozen']['base4']['rmse']:.4f} |")
        rows.append(f"| **凍結5アーム(+M2, 丸め .25/.00/.15/.40/.20)** | "
                    f"**{L['frozen']['round_0.25_0.00_0.15_0.40_0.20']['rmse']:.4f}** |")
    if ev.exists():
        R = json.loads(ev.read_text())
        for v, d in R.get("agg", {}).items():
            sd = d.get("rmse_sd")
            rows.append(f"| ModelB {v}(seed3本平均) | {d['rmse_mean']:.4f}"
                        f"{f' ± {sd:.4f}' if sd else ''} |")
    return "\n".join(rows)


def main() -> int:
    # ★生成前ゲート: エンジンの呼び出し側が実シグネチャに束縛できるか(2026-07-28 の TypeError 対策)
    import subprocess
    r = subprocess.run([__import__("sys").executable, str(HERE / "verify_engine_callsites.py")],
                       capture_output=True, text=True)
    print(r.stdout.rstrip())
    if r.returncode != 0:
        raise SystemExit("★呼び出し側の不整合があるので NB を生成しない")

    engine = build_engine_source()
    tbl = cvtable()
    for variant, cfg in VARIANTS.items():
        if cfg["needs_modelb"]:
            modelb_path = f'Path("/kaggle/input/rogii-exp283-modelb/{variant}")'
            ds5 = (f"| 5 | **rogii-exp283-modelb**(新規) | "
                   f"`/kaggle/input/rogii-exp283-modelb/{variant}` | ✅ | "
                   f"features.json({cfg['cols']}) + model_fold{{1-5}}.txt |")
        else:
            modelb_path = "None    # linear5 は GBDT を使わない"
            ds5 = ""
        nb = {
            "cells": [
                md_cell(ATTACH_MD.format(title=cfg["title"], desc=cfg["desc"], variant=variant,
                                         cvtable=tbl, ds5=ds5)),
                code_cell(CONFIG_CELL.format(variant=variant, modelb_path=modelb_path,
                                             nb=cfg["nb"])),
                code_cell(engine),
                code_cell(RUN_CELL),
            ],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python", "version": "3.11"}},
            "nbformat": 4, "nbformat_minor": 5,
        }
        p = HERE / cfg["nb"]
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[nb] {p}  cells={len(nb['cells'])} engine_chars={len(engine)}")

    # ★生成物の自動監査: 文字列パスを `/` 演算子で使っていないか(CLAUDE.md の既知の罠)
    # ★生成後の**実際のセル**を見る(テンプレのプレースホルダを誤検知しないため)
    _PATHVARS = ("COMP_DIR", "BASE_ASSET", "MEMBER_ASSET", "WARP_CODE", "WARP_BUNDLE",
                 "CROSS_LIB", "SDF_ASSET", "M2_LIB", "MODELB")
    bad = []
    for _c in VARIANTS.values():
        _cell = ''.join(json.loads((HERE / _c["nb"]).read_text())["cells"][1]["source"])
        bad += [f"{_c['nb']}: {ln.strip()}" for ln in _cell.splitlines()
                if any(ln.startswith(v) for v in _PATHVARS)
                and "Path(" not in ln and "None" not in ln]
    print(f"[audit] CONFIG セルの非 Path 変数: {bad if bad else 'なし OK'}")
    import json as _j
    for _v, _c in VARIANTS.items():
        _nb = _j.loads((HERE / _c["nb"]).read_text())
        _cells = [''.join(x["source"]) for x in _nb["cells"]]
        _shim = "except NameError:" in _cells[1] and "__file__ =" in _cells[1]
        _uses = sum(c.count("__file__") for c in _cells[2:])
        print(f"[audit] {_c['nb']}: __file__ シム={'OK' if _shim else '★NG'} / "
              f"エンジン内の __file__ 参照={_uses}箇所")
        assert _shim, f"{_c['nb']} に __file__ シムが無い"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
