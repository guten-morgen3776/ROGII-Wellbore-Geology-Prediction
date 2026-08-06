#!/usr/bin/env python3
"""exp289 deploy — 提出用 NB を生成する.

[exp287/deploy/infer_exp287.py](../../exp287/deploy/infer_exp287.py)(LB 5.822 のエンジン)を
**読み込んで文字列パッチする**方式。exp287 からの差分は4点だけ:

  1. ModelB を 411列 → **421列**(UPF10 追加)にし、モデルを exp289 `upf10_s42` に差し替え
  2. `main()` に **UPF10 を test 上で作る処理**を挿入(yiyu 自身の `build_upf_sidecar` を呼ぶ)
  3. `BLEND_W` / `BLEND_CUBIC` を exp289 の full-fit 値に差し替え
  4. CONFIG に `UPF_CODE`(yiyu upf_fg2_deploy)と `V5NA_ASSET`(exp289 モデル)を追加

  773 honest CV: ModelB 単体 6.6913(exp287 の 6.7735 から −0.082)
                 4アーム P3 ブレンド **6.4432**(exp287 の 6.4932 から −0.050)

使い方:
  EXP/exp008/.venv/bin/python EXP/exp289/deploy/build_nb.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
E287 = REPO / "EXP" / "exp287" / "deploy"
ENGINE_SRC = E287 / "infer_exp287.py"
NB_NAME = "submission_exp289_upf10_p3.ipynb"

# ★exp287/deploy/build_nb.py と同一の切り出しマーク。
#   エンジン内蔵の CONFIG ブロック(_first_existing による旧パス探索)を切り落とし、
#   CONFIG セルの _CFG を返すスタブに置き換える。これを忘れると
#   「BASE_ASSET not found」でエンジンが自前のパスを探しにいく(2026-07-31 に実害)。
HEAD_MARK = "# =====================================================================\n# CONFIG"
HMM_MARK = "# =====================================================================\n# HMM exp224"
TRAILER_MARK = 'if __name__ == "__main__":'

# ---- exp289 の full-fit ブレンド定数 ----
# ★丸めない。artifacts/blend_transfer.json を唯一の出所にする
#   ([[simplex-grid-must-be-cross-checked-with-slsqp]] の「重み和 0.99 バグ」対策。
#    手で桁を落とすと和が 1 からズレる)
_BT = json.loads((HERE.parent / "artifacts" / "blend_transfer.json").read_text(encoding="utf-8"))
_V289 = _BT["variants"]["upf10_s42"]
BLEND_W_289 = tuple(_V289["fullfit_weights"])
BLEND_CUBIC_289 = tuple(_V289["fullfit_cubic"])
CV_289 = float(_V289["blend"])
assert abs(sum(BLEND_W_289) - 1.0) < 1e-12, f"重みの和が 1 でない: {sum(BLEND_W_289)!r}"

UPF_NAMES = ["upf_path_d", "upf_level_d", "upf_level_vs_full249_base", "upf_level_vs_pf_ancc",
             "upf_mode_std", "upf_mode_range", "upf_entropy", "upf_top_prob",
             "upf_top2_gap_ft", "upf_neartie_10_25"]

# ---------------------------------------------------------------- パッチ定義
UPF_BLOCK = '''
    # ========================================================================
    # ★exp289 — UPF10 を test 上で作る(yiyu 自身の deploy 関数をそのまま呼ぶ)
    #   4ファミリの構造ハイブリッド PF(16-32seed x 120-300粒子)を test 井に対して回す。
    #   structural cloud は **train 773井すべて**から作る(= deploy 条件。test 井は
    #   cloud に含まれないので自井除外は自動的に成立する)。
    #   ⚠ 773CV では base_pred に exp270 full249_geo OOF を使ったが、ここは
    #     fullfit の full249_d を使う。yiyu TECHNICAL_SPEC §7 が明示している既知の差
    #     ("kernel fullfit != formal CV number")。UPF10 のうち影響するのは
    #     upf_level_vs_full249_base 1列のみ。
    # ========================================================================
    import sys as _sys
    _upf_code = str(cfg["UPF_CODE"])
    if _upf_code not in _sys.path:
        _sys.path.insert(0, _upf_code)
    import os as _os
    _os.environ.setdefault("ROGII_ROOT", str(cfg["COMP_DIR"]))
    _os.environ.setdefault("DATA_DIR", str(cfg["COMP_DIR"]))
    import cv_runner as _cvr
    import pf_torch_motion_prior_exact as _motion
    import upf_torch_deploy as _upfd
    _cvr.DATA_ROOT = Path(cfg["COMP_DIR"])
    _upf_names = %(names)s
    print(f"[upf] device={_motion.DEV} SUBW={_motion.SUBW} KQ={_motion.KQ} "
          f"families=4 rows={len(test_df)}", flush=True)
    _upf_frame = test_df[["id", "well", "pf_ancc_d"]].reset_index(drop=True)
    _upf_df = _upfd.build_upf_sidecar(_upf_frame, Path(cfg["COMP_DIR"]),
                                      full249_d.astype(np.float64), _upf_names)
    if list(_upf_df.columns) != _upf_names or len(_upf_df) != len(test_df):
        raise RuntimeError(f"UPF sidecar shape/columns mismatch: {_upf_df.shape}")
    for _c in _upf_names:
        test_df[_c] = _upf_df[_c].to_numpy(np.float32)
    if not np.isfinite(test_df[_upf_names].to_numpy()).all():
        raise RuntimeError("UPF10 に非有限値")
    _upf_path = test_df["upf_path_d"].to_numpy(np.float64)
    _nconst = int((test_df.groupby(test_df["well"].astype(str))[_upf_names[1:]]
                   .nunique().to_numpy() == 1).all())
    print(f"[upf] upf_path_d mean={_upf_path.mean():+.3f} sd={_upf_path.std():.3f} "
          f"p1={np.percentile(_upf_path,1):+.2f} p99={np.percentile(_upf_path,99):+.2f} "
          f"| 9列が井ごとに定数={bool(_nconst)}", flush=True)
    if not _nconst:
        raise RuntimeError("UPF の 9列が井ごとに定数になっていない(仕様違反)")
    t = stamp("upf10_sidecar", t)

'''

PATCHES = [
    # 1) ブレンド定数
    ("BLEND_W = (0.44881312930851425, 0.09198748673199132, 0.09155899789915678, 0.3676403860603376)",
     f"BLEND_W = {BLEND_W_289!r}          # ★exp289 upf10_s42 full-fit"),
    ("BLEND_CUBIC = (1.1023104272546658, -0.005959078197605541, 0.00013105427643571822)",
     f"BLEND_CUBIC = {BLEND_CUBIC_289!r}  # ★exp289 upf10_s42 full-fit"),
    # 2) 列数ゲート 411 → 421
    ('    if len(final_features) != 411:\n'
     '        raise RuntimeError(f"v5na features.json expected 411 cols, got {len(final_features)}")',
     '    if len(final_features) != 421:\n'
     '        raise RuntimeError(f"exp289 features.json expected 421 cols(411+UPF10), got {len(final_features)}")\n'
     '    _tail = final_features[-10:]\n'
     f'    if _tail != {UPF_NAMES!r}:\n'
     '        raise RuntimeError(f"末尾10列が UPF10 でない: {_tail}")'),
    # 3) 特徴監査の直前に UPF10 を作る
    ('    # 特徴監査 — 411列すべて存在するか(sdf_base_d/hmm_base_d passthrough 含む)',
     (UPF_BLOCK % {"names": repr(UPF_NAMES)})
     + '    # 特徴監査 — 421列すべて存在するか(sdf_base_d/hmm_base_d passthrough + UPF10 含む)'),
]


def build_engine_source() -> str:
    raw = ENGINE_SRC.read_text(encoding="utf-8")
    # ① exp287 と同じ切り出し: CONFIG ブロックを捨ててスタブに置き換える
    head = raw[: raw.index(HEAD_MARK)].rstrip("\n")
    from_hmm = raw[raw.index(HMM_MARK):].split(TRAILER_MARK)[0].rstrip("\n")
    stub = "def build_config():\n    # paths come from the CONFIG cell above\n    return _CFG"
    src = head + "\n\n\n" + stub + "\n\n\n" + from_hmm + "\n"
    # ② exp289 のパッチを当てる
    for old, new in PATCHES:
        if old not in src:
            raise SystemExit(f"パッチのアンカーが見つからない:\n---\n{old[:160]}\n---")
        if src.count(old) != 1:
            raise SystemExit(f"アンカーが {src.count(old)} 箇所ある(一意でない): {old[:80]}")
        src = src.replace(old, new)
    return src.rstrip() + "\n"


ATTACH_MD = f"""# exp289 提出 — ModelB に **UPF10** を足した4アーム P3 ブレンド

[exp287](../../exp287/deploy/) (public LB **5.822**) のエンジンをそのまま使い、
**ModelB の特徴に nested UPF 10列を足した**もの。

| | 773 honest CV | public LB |
|---|---:|---:|
| exp287(ModelB 411列) | 6.4932 | **5.822**(team 最良) |
| **本 NB(ModelB 421列 = +UPF10)** | **{CV_289:.4f}** | 未提出 |

ModelB 単体は 6.7735 → **6.6913**(Δ −0.082、seed3本平均 t=8.2)。
効果は **100% が UPF10 由来**で、生 path 7列は null だった([../README.md](../README.md) §0)。

---

## 🗂️ アタッチが必要なデータセット

| # | 名前 | Kaggle 上の絶対パス | 状態 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須 |
| 2 | `rogii-exp276-geo-assets` | `/kaggle/input/rogii-exp276-geo-assets` | **既存**(exp287 と同じ) |
| 3 | `rogii-cnn-sdf-v31` | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | **既存** |
| 4 | `rogii-cnn-sdf-v351` | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | **既存**(exp287 で使用) |
| 5 | **`rogii-upf-code-geo5`** | `/kaggle/input/rogii-upf-code-geo5` | ★**新規**。`EXP/exp289/kaggle/upload/` を上げる(300KB) |
| 6 | **`rogii-exp289-modelb-upf10`** | `/kaggle/input/rogii-exp289-modelb-upf10` | ★**新規**。`EXP/exp289/deploy/datasets/` を上げる(29MB) |

★ #5 は特徴量生成 NB で使ったものと**同一データセットを流用できる**。

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 / L4**。P100 は UPF が CPU に落ちて +20分 |
| Internet | 不要 |
| 出力 | `submission.csv` |
| exp287 からの追加コスト | UPF 4ファミリ PF(test 井のみ)= GPU で約1分 |

## 実行時に見るべきログ

```
[cfg] ...                     全パスが OK
[asset] final_features=421    ★421 であること(411 なら旧モデルを指している)
[upf] device=cuda ...         ★cuda であること(cpu なら P100 を引いている)
[upf] upf_path_d mean=... | 9列が井ごとに定数=True
[audit] feature_missing_count=0
[blend] w={{'modelb': 0.4884, 'warp': 0.0868, 'hmm': 0.0798, 'sdf_arm': 0.345}}
[sanity] rows=... wells=...
```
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

# ---- #2 自己完結アセット(exp276/exp287 と共有)----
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

# ---- #5 ★exp289 新規: UPF コード(yiyu upf_fg2_deploy 一式)----
UPF_CODE = Path("/kaggle/input/rogii-upf-code-geo5")
_UPF_LOCAL = Path("{local_upf}")
if not UPF_CODE.exists() and _UPF_LOCAL.exists():
    UPF_CODE = _UPF_LOCAL

# ---- #6 ★exp289 新規: ModelB 421列(411 + UPF10)----
V5NA_ASSET = Path("/kaggle/input/rogii-exp289-modelb-upf10")
_MB_LOCAL = Path("{local_modelb}")
if not V5NA_ASSET.exists() and _MB_LOCAL.exists():
    V5NA_ASSET = _MB_LOCAL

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
CROSS_LIB    = ASSETS / "cross"             # build_cross_features.py(with_sdf 対応)

_CFG = {{
    "COMP_DIR": COMP_DIR, "BASE_ASSET": BASE_ASSET, "MEMBER_ASSET": MEMBER_ASSET,
    "V5NA_ASSET": V5NA_ASSET, "SDF_ASSET": SDF_ASSET, "SDF_ASSET2": SDF_ASSET2,
    "WARP_CODE": WARP_CODE, "WARP_BUNDLE": WARP_BUNDLE, "CROSS_LIB": CROSS_LIB,
    "UPF_CODE": UPF_CODE,
}}

_checks = [("COMP_DIR", COMP_DIR), ("  COMP/train", COMP_DIR / "train"), ("  COMP/test", COMP_DIR / "test"),
           ("BASE_ASSET", BASE_ASSET), ("MEMBER_ASSET", MEMBER_ASSET),
           ("V5NA_ASSET", V5NA_ASSET), ("  features.json", V5NA_ASSET / "features.json"),
           ("SDF v3.1", SDF_ASSET), ("  SDF code", SDF_ASSET / "code"),
           ("  SDF weights", SDF_ASSET / "weights"),
           ("SDF v3.51", SDF_ASSET2), ("  SDF2 weights", SDF_ASSET2 / "weights"),
           ("WARP_CODE", WARP_CODE), ("WARP_BUNDLE", WARP_BUNDLE), ("CROSS_LIB", CROSS_LIB),
           ("UPF_CODE", UPF_CODE),
           ("  upf_torch_deploy", UPF_CODE / "upf_torch_deploy.py"),
           ("  pf_torch_motion", UPF_CODE / "pf_torch_motion_prior_exact.py")]
print("[cfg] exp289 4arm blend + UPF10  WARP_VARIANT=e207  SDF_DECODE=argmin  CV_ref={cv:.4f}")
for _k, _p in _checks:
    print(f"[cfg] {{_k:18s}} {{'OK       ' if os.path.exists(_p) else '⚠ MISSING'}} {{_p}}")
assert all(os.path.exists(_p) for _, _p in _checks), "some assets MISSING — 上のパスを直してください"
'''


def md_cell(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code_cell(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": t.rstrip("\n").splitlines(True)}


def build_notebook() -> dict:
    config = CONFIG_TMPL.format(
        nb=NB_NAME, cv=CV_289,
        local_assets=str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets"),
        local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
        local_sdf2=str(REPO / "wody_wody/kaggle_infer_v3.51"),
        local_upf=str(REPO / "EXP/exp289/kaggle/upload"),
        local_modelb=str(HERE / "datasets" / "rogii-exp289-modelb-upf10"),
        local_pseudo=str(REPO / "EXP/exp262/artifacts/pseudo_root"),
    )
    cells = [md_cell(ATTACH_MD), code_cell(config), code_cell(build_engine_source()),
             code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n")]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    engine = build_engine_source()
    feats = json.loads((HERE / "datasets" / "rogii-exp289-modelb-upf10" / "features.json")
                       .read_text(encoding="utf-8"))
    models = sorted((HERE / "datasets" / "rogii-exp289-modelb-upf10").glob("model_fold*.txt"))

    checks = [
        ("ブレンド重みの和が 1(1e-12)", abs(sum(BLEND_W_289) - 1.0) < 1e-12),
        ("ModelB 重みが最大", BLEND_W_289[0] == max(BLEND_W_289)),
        ("features.json が 421列", len(feats) == 421),
        ("末尾10列が UPF10", feats[-10:] == UPF_NAMES),
        ("fold モデル5本", len(models) == 5),
        ("エンジンに UPF ブロックが入った", "build_upf_sidecar" in engine),
        ("エンジンの列数ゲートが 421", "!= 421" in engine and "!= 411" not in engine),
        ("BLEND_W が差し替わった", repr(BLEND_W_289) in engine),
        ("BLEND_CUBIC が差し替わった", repr(BLEND_CUBIC_289) in engine),
        ("build_config が _CFG を返すスタブ", "return _CFG" in engine),
        ("★エンジン内蔵の旧パス探索を除去", "_first_existing" not in engine),
        # 残る /kaggle/input は docstring・存在チェック・verify_cross()(=__main__ からのみ
        # 呼ばれる dead code)だけ。資産解決に使われていないことを確認する
        ("資産解決に使うのは _CFG だけ",
         'cfg["BASE_ASSET"]' not in engine.split("def build_config()")[0]),
        ("main() が verify_cross を呼んでいない",
         "verify_cross()" not in engine.split("def main()")[1].split("def ")[0]),
        ("__main__ トレーラを除去", 'if __name__ == "__main__":' not in engine),
        ("UPF_CODE が CONFIG にある", "UPF_CODE" in CONFIG_TMPL),
    ]
    ok = True
    for name, cond in checks:
        print(f"[check] {'OK  ' if cond else '✗ NG'} {name}")
        ok &= bool(cond)
    if not ok:
        raise SystemExit("事前チェックに失敗した")

    nb = build_notebook()
    out = HERE / NB_NAME
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n[write] {out}  cells={len(nb['cells'])}  engine={len(engine)} chars")
    print(f"[blend] w={BLEND_W_289} cubic={BLEND_CUBIC_289}  CV={CV_289}")


if __name__ == "__main__":
    main()
