#!/usr/bin/env python3
"""exp295 deploy — 提出用 NB を生成する(★**V5 × `avg2b`** = 773 CV **6.2593**)。

ユーザ依頼(2026-08-04):「avg2b(v3.51+v3.7)(exp292ベース)の方についても提出用 ipynb を作成」

[build_nb.py](build_nb.py) が [exp293](../../exp293/README.md) **F6**(6アーム, private 枠)に
同じ差し替えを当てたのに対し、本ファイルは [exp292](../../exp292/README.md) **V5**
(5アーム = ModelB421 / WARP / HMM / CNN-SDF / TabM。**public LB 5.789 = team 最良**)に当てる。

  arm = mean(v3.1, v3.51) の 10モデル場平均   →   **mean(v3.51, v3.7)** の 10モデル場平均

  773 honest CV: exp292 V5 **6.3134** → 本 NB **6.2593**(−0.0541、井 bootstrap P(改善)=0.956)

★**こちらが public 系列**: 土台の exp292 は team 最良 public 5.789。F6 系列(exp293 = 5.957)より
  public では 0.168 良い。[exp291](../../exp291/README.md) の gap モデルでは v3.7 は新材料ではなく
  **既存 SDF アームの内部差し替え**なので w_eff が増えず ΔLB ≈ ΔCV と読める。
  → **public 更新を狙うならこちら**(F6 版は 773CV 基準の private 枠)。

★SDF 経路のパッチは [sdf_avg2b.py](sdf_avg2b.py) に1本化して F6 版と共有する
  (exp292 と exp293 の `compute_sdf_drift` はバイト同一。fork すると片方だけ直す事故が起きる)。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp295/deploy/build_nb_v5.py
"""
from __future__ import annotations

import importlib.util as _ilu
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E295 = HERE.parent
REPO = E295.parents[1]
E292 = REPO / "EXP" / "exp292" / "deploy"
E289 = REPO / "EXP" / "exp289" / "deploy"
NB_NAME = "submission_exp295_v5_avg2b.ipynb"

sys.path.insert(0, str(HERE))
from sdf_avg2b import SDF_PATCHES, apply_patches, patch_config, sdf_checks  # noqa: E402


def _load(path: Path, name: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B292 = _load(E292 / "build_nb.py", "exp292_build_nb")

# ---- 本 NB の full-fit ブレンド定数(blend295.json が唯一の出所。丸めない)----
VARIANT = "avg2b(v351+v37)"
_B = json.loads((E295 / "artifacts" / "blend295.json").read_text(encoding="utf-8"))
_V5 = _B["blend"]["V5"][VARIANT]
BLEND_W = tuple(_V5["fullfit_weights"])
BLEND_CUBIC = tuple(_V5["fullfit_cubic"])
CV = float(_V5["cv"])
CV_BASE = float(_B["blend"]["V5"]["avg2(現行base)"]["cv"])
CV_AVG3 = float(_B["blend"]["V5"]["avg3★"]["cv"])
BOOT = _B["bootstrap"]["V5"][VARIANT]
assert abs(sum(BLEND_W) - 1.0) < 1e-12, f"重みの和が 1 でない: {sum(BLEND_W)!r}"
assert len(BLEND_W) == 5, f"アームが5本でない: {len(BLEND_W)}"
assert abs(CV - 6.2593) < 5e-4, f"CV が 6.2593 でない: {CV}"

# ---- exp292 固有のパッチ(ブレンド定数のみ。SDF 経路は SDF_PATCHES)----
PATCHES = [
    (f"BLEND_W = {B292.BLEND_W!r}   # ★exp292 5arm full-fit",
     f"BLEND_W = {BLEND_W!r}   # ★exp295 V5xavg2b 5arm full-fit"),
    (f"BLEND_CUBIC = {B292.BLEND_CUBIC!r}   # ★exp292 5arm full-fit",
     f"BLEND_CUBIC = {BLEND_CUBIC!r}   # ★exp295 V5xavg2b 5arm full-fit"),
    ('        "mode": "exp292 5arm (exp289 ModelB421 + TabM): winsor(1.25) -> convex -> odd cubic",',
     '        "mode": "★exp295 V5xavg2b 5arm (exp289 ModelB421 + TabM, SDF=v3.51+v3.7): '
     'winsor(1.25) -> convex -> odd cubic",'),
]


def build_engine_source() -> str:
    return apply_patches(B292.build_engine_source(), SDF_PATCHES + PATCHES).rstrip() + "\n"


# =====================================================================
# CONFIG セル — ★パスは全部ここ1つに集約(CLAUDE.md の運用ルール)
# =====================================================================
CONFIG_TMPL = patch_config(B292.CONFIG_TMPL).replace(
    'print("[cfg] exp292 5arm (exp289 ModelB421 + TabM)  WARP=e207  '
    'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")',
    'print("[cfg] ★exp295 V5xavg2b 5arm (exp289 ModelB421 + TabM)  WARP=e207  '
    '★SDF arm=v3.51+v3.7 argmin(savgol 無し)  CV_ref={cv:.4f}")')


ATTACH_MD = f"""# exp295 提出 — **V5 × `avg2b`**(exp292 ベース。CNN-SDF アームを **v3.51 + v3.7** に)

**team public 最良の [exp292](../../exp292/deploy/)(5アーム、public LB 5.789)** の
**CNN-SDF アームの中身だけ**を `avg2`(v3.1+v3.51)から **`avg2b`(v3.51+**v3.7**)** に差し替えたもの。
他のアーム・特徴・後処理・重みの求め方は 1 バイトも変えていない。

| 構成 | 773 honest CV | public LB |
|---|---:|---:|
| exp289(4アーム) | 6.4432 | 5.814 |
| **exp292 V5(SDF = avg2)** | {CV_BASE:.4f} | **5.789**(team 最良) |
| exp295 V5 × avg3(3版平均) | {CV_AVG3:.4f} | — |
| **本 NB = V5 × `avg2b`** | **{CV:.4f}** | 未提出 |
| (参考)exp293 F6 × avg2b | 6.0263 | 未提出(private 枠) |

ΔCV = **{CV - CV_BASE:+.4f}**、井単位 paired bootstrap **P(改善) = {BOOT['p_improve']:.3f}**
(Δ p05/p50/p95 = {BOOT['delta_p05']:+.4f}/{BOOT['delta_p50']:+.4f}/{BOOT['delta_p95']:+.4f})。

## ★何が変わったのか(1点だけ)

```
feat(ModelB 421列 / TabM 421列 が使う sdf_base_d と cross 列)
    = v3.1 のみ 5fold 場平均 → argmin          ← ★変更なし(ここを変えると再学習が要る)

arm(線形層の第4アーム sdf_arm)
    旧: mean(v3.1, v3.51) の 10モデル場平均 → argmin
    新: mean(v3.51, v3.7) の 10モデル場平均 → argmin    ★v3.1 を抜いた
```

**なぜ v3.1 を抜くと良くなるか**: ModelB は 411列の SDF 43列を **v3.1 由来**で持っている
= v3.1 は既にスタックの中に居る。線形アームにも入れると二重計上になる。
実測 ρ\\_level(vs ModelB) = **v3.1 0.7538 > v3.51 0.7312 > v3.7 0.6883**。
だから「3本目を足す」({CV_AVG3:.4f})より「**v3.1 を捨てる**」({CV:.4f})ほうが効く。
詳細 → [../README.md](../README.md) §7-5。

⚠ **CNN-SDF の forward は 15モデルになる**(exp292 は 10モデル)。
feat 用に v3.1 の 5fold が引き続き必要なため。CNN-SDF 部分の推論時間が **1.5倍**。

---

## ★位置づけ — **public 更新を狙う枠はこちら**

土台の exp292 は **public 5.789 = team 最良**。F6 系列(exp293 = 5.957)より public で 0.168 良い。

- [exp291](../../exp291/README.md) の gap モデルでは、v3.7 は**新材料ではなく既存 SDF アームの内部差し替え**
  なので **w\\_eff が増えない** → 理屈上は ΔLB ≈ ΔCV(ほぼ全通し)。
- 一方 [exp285](../../exp285/README.md) は**同種の差し替えを GBDT 層で実測して転移 0%**だった。
  ただしそれは **GBDT 特徴層**での差し替えで、**線形アーム層での SDF 差し替えは一度も提出されていない**。
- ΔCV −{CV - CV_BASE:.4f} の絶対値は public 52井のノイズ **±0.09 より小さい**。
  **1回の提出で「効いた/効かない」を判定することはできない**点に注意。

→ **本 NB は「gap モデルの予言(既存アームの内部差し替えは w_eff を増やさない)」を
   初めて検証する1点**でもある。ΔLB が −0.05 前後なら理屈が勝ち、0 なら exp285 の実測が勝つ。

---

## 🗂️ アタッチが必要なデータセット

| # | 名前 | Kaggle 上の絶対パス | 状態 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須 |
| 2 | `rogii-exp276-geo-assets` | `/kaggle/input/rogii-exp276-geo-assets` | **既存** |
| 3 | `rogii-cnn-sdf-v31` | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | **既存**(★feat 用に必須。arm には使わない) |
| 4 | `rogii-cnn-sdf-v351` | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | **既存** |
| 5 | ★**`rogii-cnn-sdf-v37`** | `/kaggle/input/rogii-cnn-sdf-v37/kaggle_infer_v3.7` | ★**新規**。`wody_wody/kaggle_infer_v3.7/` をそのまま上げる(314MB)。**weights のみ使用**(code は #3 と byte 同一) |
| 6 | `rogii-upf-code-geo5` | `/kaggle/input/rogii-upf-code-geo5` | **既存** |
| 7 | `rogii-exp289-modelb-upf10` | `/kaggle/input/rogii-exp289-modelb-upf10` | **既存**(★421列。F6 版の `rogii-exp293-modelb-m2` とは**別物**) |
| 8 | `rogii-exp292-tabm` | `/kaggle/input/rogii-exp292-tabm` | **既存**(101MB) |

★**新規アタッチは #5 の1つだけ**。他はすべて exp292 の提出でアタッチ済のものと同一。
★**M2 は使わない**ので `rogii-exp283-m2lib` / `rogii-exp293-modelb-m2` は**不要**。

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 / L4**。P100 は UPF が CPU に落ちて +20分 |
| Internet | 不要 |
| 出力 | `submission.csv` |
| exp292 からの追加コスト | CNN-SDF の forward が 10 → **15モデル**(+50%)。M2 が無い分 F6 版より軽い |

## 実行時に見るべきログ

```
[cfg] ★exp295 V5xavg2b ...                     全パスが OK(★SDF v3.7 も OK)
[asset] final_features=421                     ★421(411 + UPF10)。441 ではない
[sdf] ... folds=5+5+5 (feat=v3.1 argmin / ★arm=v3.51+v3.7 の10モデル平均 ...)   ★5+5+5
[sdf:feat_v31_argmin] ...
[sdf:arm_avg2b_argmin] ...                     ★"avg2b" になっている
[upf] 9列が井ごとに定数=True
[tabm] models=10 ...
[blend] w={{'modelb': {BLEND_W[0]:.3f}, 'warp': {BLEND_W[1]:.3f}, 'hmm': {BLEND_W[2]:.3f}, 'sdf_arm': {BLEND_W[3]:.3f}, 'tabm': {BLEND_W[4]:.3f}}}
[sanity] rows=... wells=...
```
"""


def md_cell(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code_cell(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": t.rstrip("\n").splitlines(True)}


def build_notebook() -> dict:
    config = CONFIG_TMPL.format(
        nb=NB_NAME, cv=CV,
        local_assets=str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets"),
        local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
        local_sdf2=str(REPO / "wody_wody/kaggle_infer_v3.51"),
        local_sdf3=str(REPO / "wody_wody/kaggle_infer_v3.7"),
        local_upf=str(REPO / "EXP/exp289/kaggle/upload"),
        local_modelb=str(E289 / "datasets" / "rogii-exp289-modelb-upf10"),
        local_tabm=str(E292 / "datasets" / "rogii-exp292-tabm"),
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
    config = CONFIG_TMPL

    checks = sdf_checks(engine, config) + [
        # --- ブレンド定数 ---
        ("BLEND_W が差し替わった", repr(BLEND_W) in engine),
        ("BLEND_CUBIC が差し替わった", repr(BLEND_CUBIC) in engine),
        ("重みの和が 1(1e-12)", abs(sum(BLEND_W) - 1.0) < 1e-12),
        ("CV = 6.2593", abs(CV - 6.2593) < 5e-4),
        # --- exp292 V5 の構成が保たれている(退行チェック)---
        ("★アームが5本", "!= (5, len(test_df))" in engine and "!= (6, len(test_df))" not in engine),
        ("★M2 は入っていない", "fit_m2" not in engine and "add_cross_m2" not in engine),
        ("★ModelB は 421列", "!= 421" in engine and "!= 441" not in engine),
        ("★V5NA_ASSET は exp289(421列)", "rogii-exp289-modelb-upf10" in config
         and "rogii-exp293-modelb-m2" not in config),
        ("★M2_LIB は CONFIG に無い", "M2_LIB" not in config),
        ("TabM は残っている", "def compute_tabm_arm" in engine),
        ("UPF10 は残っている", "build_upf_sidecar" in engine),
        ("clip_rate が 5本", "for j in range(5)]" in engine),
        # --- ローカル重みが実在する(★アタッチ漏れの事前検知)---
        ("wody_wody/kaggle_infer_v3.7/weights がある",
         (REPO / "wody_wody/kaggle_infer_v3.7/weights/fold_0_best.pth").exists()),
    ]
    ok = True
    for name, cond in checks:
        print(f"[check] {'OK  ' if cond else '✗ NG'} {name}")
        ok &= bool(cond)

    # ★CLAUDE.md の型ゲート: 文字列変数を `/` 演算子で使っていないか
    bad_div = [ln for ln in config.splitlines()
               if "/ \"weights\"" in ln and "Path(" not in ln and "ASSET" not in ln]
    print(f"[check] {'OK  ' if not bad_div else '✗ NG'} str に `/` を使っていない({len(bad_div)}件)")
    ok &= not bad_div

    if not ok:
        raise SystemExit("事前チェックに失敗した")

    nb = build_notebook()
    out = HERE / NB_NAME
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n[write] {out}  cells={len(nb['cells'])}  engine={len(engine)} chars")
    print(f"[blend] arms={_V5['weights']}")
    print(f"        w={BLEND_W}")
    print(f"        cubic={BLEND_CUBIC}")
    print(f"        CV={CV:.4f}  (exp292 V5 base {CV_BASE:.4f} から {CV - CV_BASE:+.4f}, "
          f"P(改善)={BOOT['p_improve']:.3f})")


if __name__ == "__main__":
    main()
