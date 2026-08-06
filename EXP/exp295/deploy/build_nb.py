#!/usr/bin/env python3
"""exp295 deploy — 提出用 NB を生成する(★F6 × `avg2b` = 773 CV **6.0263**)。

ユーザ依頼(2026-08-04):「avg2b(v3.51+v3.7) CV 6.0263 の提出用 ipynb を作成」

構成 = [exp293/deploy/build_nb.py](../../exp293/deploy/build_nb.py) が作る F6 エンジン
      (ModelB441+M2 / WARP / HMM / CNN-SDF / TabM / M2 の6アーム)に対し、
      **CNN-SDF アームの中身だけ**を差し替える:

      arm = mean(v3.1, v3.51) の 10モデル場平均   →   **mean(v3.51, v3.7)** の 10モデル場平均

  773 honest CV: exp293 F6 **6.0744** → 本 NB **6.0263**(−0.0481、井 bootstrap P(改善)=0.945)

★★**v3.1 は消せない**: ModelB(441列)と TabM(421列)が使う `sdf_base_d` および cross 列は
  **v3.1 のみ 5fold 場平均 → argmin** で作られる(exp276 geo_v5na の正準経路)。
  ここを変えると ModelB / TabM を再学習しないと整合しない。
  → 本 NB は **feat = v3.1 / arm = v3.51+v3.7** の非対称構成で、**forward は 15モデル**になる
    (exp293 は 10モデル)。CNN-SDF 部分の推論時間が **1.5倍**になる点に注意。

★なぜ v3.1 を arm から抜くと良くなるか([../README.md](../README.md) §7-5):
  ModelB は 411列の SDF 43列を **v3.1 由来**で持っている = v3.1 は既にスタック内に居る。
  実測 ρ_level(vs ModelB) = v3.1 **0.7538** > v3.51 0.7312 > v3.7 **0.6883**。
  だから「3本目を足す(avg3, 6.0534)」より「v3.1 を捨てる(avg2b, 6.0263)」ほうが効く。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp295/deploy/build_nb.py
"""
from __future__ import annotations

import importlib.util as _ilu
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E295 = HERE.parent
REPO = E295.parents[1]
E293 = REPO / "EXP" / "exp293" / "deploy"
E292 = REPO / "EXP" / "exp292" / "deploy"
NB_NAME = "submission_exp295_f6_avg2b.ipynb"


def _load(path: Path, name: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(HERE))
from sdf_avg2b import SDF_PATCHES, apply_patches, patch_config, sdf_checks  # noqa: E402

B293 = _load(E293 / "build_nb.py", "exp293_build_nb")

# ---- 本 NB の full-fit ブレンド定数(blend295.json が唯一の出所。丸めない)----
VARIANT = "avg2b(v351+v37)"
_B = json.loads((E295 / "artifacts" / "blend295.json").read_text(encoding="utf-8"))
_F6 = _B["blend"]["F6"][VARIANT]
BLEND_W = tuple(_F6["fullfit_weights"])
BLEND_CUBIC = tuple(_F6["fullfit_cubic"])
CV = float(_F6["cv"])
CV_BASE = float(_B["blend"]["F6"]["avg2(現行base)"]["cv"])
CV_AVG3 = float(_B["blend"]["F6"]["avg3★"]["cv"])
BOOT = _B["bootstrap"]["F6"][VARIANT]
assert abs(sum(BLEND_W) - 1.0) < 1e-12, f"重みの和が 1 でない: {sum(BLEND_W)!r}"
assert len(BLEND_W) == 6, f"アームが6本でない: {len(BLEND_W)}"
assert abs(CV - 6.0263) < 5e-4, f"CV が 6.0263 でない: {CV}"

# =====================================================================
# パッチ(すべてアンカー一意を検査してから置換)
# =====================================================================
PATCHES = [
    # ---- 10) ブレンド定数 ----
    (f"BLEND_W = {B293.BLEND_W!r}   # ★exp293 F6 6arm full-fit",
     f"BLEND_W = {BLEND_W!r}   # ★exp295 F6xavg2b 6arm full-fit"),
    (f"BLEND_CUBIC = {B293.BLEND_CUBIC!r}   # ★exp293 F6 6arm full-fit",
     f"BLEND_CUBIC = {BLEND_CUBIC!r}   # ★exp295 F6xavg2b 6arm full-fit"),
    ('        "mode": "exp293 F6 6arm (ModelB441+M2, TabM, M2 arm): winsor(1.25) -> convex -> odd cubic",',
     '        "mode": "★exp295 F6xavg2b 6arm (ModelB441+M2, TabM, M2 arm, SDF=v3.51+v3.7): '
     'winsor(1.25) -> convex -> odd cubic",'),
]


def build_engine_source() -> str:
    src = apply_patches(B293.build_engine_source(), SDF_PATCHES + PATCHES)
    return src.rstrip() + "\n"


# =====================================================================
# CONFIG セル — ★パスは全部ここ1つに集約(CLAUDE.md の運用ルール)
# =====================================================================
CONFIG_TMPL = patch_config(B293.CONFIG_TMPL).replace(
    'print("[cfg] ★exp293 F6 6arm (ModelB441+M2 / TabM / M2 arm)  WARP=e207  '
    'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")',
    'print("[cfg] ★exp295 F6xavg2b 6arm (ModelB441+M2 / TabM / M2 arm)  WARP=e207  '
    '★SDF arm=v3.51+v3.7 argmin(savgol 無し)  CV_ref={cv:.4f}")')


ATTACH_MD = f"""# exp295 提出 — F6 × **`avg2b`**(CNN-SDF アームを **v3.51 + v3.7** に差し替え)

[exp293](../../exp293/deploy/) F6(6アーム、773 CV 6.0744)の **CNN-SDF アームの中身だけ**を
`avg2`(v3.1+v3.51)から **`avg2b`(v3.51+**v3.7**)** に差し替えたもの。
他のアーム・特徴・後処理・重みの求め方は 1 バイトも変えていない。

| 構成 | 773 honest CV | public LB |
|---|---:|---:|
| exp292(5アーム) | 6.3134 | **5.789**(team 最良) |
| exp293 F6(SDF = avg2) | {CV_BASE:.4f} | 5.957 |
| exp295 F6 × avg3(3版平均) | {CV_AVG3:.4f} | — |
| **本 NB = F6 × `avg2b`** | **{CV:.4f}** | 未提出 |

ΔCV = **{CV - CV_BASE:+.4f}**、井単位 paired bootstrap **P(改善) = {BOOT['p_improve']:.3f}**
(Δ p05/p50/p95 = {BOOT['delta_p05']:+.4f}/{BOOT['delta_p50']:+.4f}/{BOOT['delta_p95']:+.4f})。

## ★何が変わったのか(1点だけ)

```
feat(ModelB 441列 / TabM 421列 が使う sdf_base_d と cross 列)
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

⚠ **CNN-SDF の forward は 15モデルになる**(exp293 は 10モデル)。
feat 用に v3.1 の 5fold が引き続き必要なため。CNN-SDF 部分の推論時間が **1.5倍**。

---

## ⚠ 位置づけ — public は未知数。**private(773CV 基準)狙いの枠**

土台の exp293 F6 は public **5.957**(team 最良 exp292 5.789 より +0.168 悪い)。
本 NB はそこから CV を −{CV_BASE - CV:.4f} 下げたもので、**public も同じだけ良くなる保証はない**:

- [exp291](../../exp291/README.md) の gap モデルでは、v3.7 は**新材料ではなく既存 SDF アームの内部差し替え**
  なので **w\\_eff が増えない** → 理屈上は ΔLB ≈ ΔCV(ほぼ全通し)。
- 一方 [exp285](../../exp285/README.md) は**同種の差し替えを GBDT 層で実測して転移 0%**。
- ΔCV −{CV_BASE - CV:.4f} は public 52井のノイズ ±0.09 より小さく、**1回の提出では判定できない**。

→ **public 枠は exp292(5.789)のまま**。本 NB は 773CV 基準の private 枠([[exp175]])。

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
| 7 | `rogii-exp292-tabm` | `/kaggle/input/rogii-exp292-tabm` | **既存**(101MB) |
| 8 | `rogii-exp283-m2lib` | `/kaggle/input/rogii-exp283-m2lib` | **既存**(exp293 で作成。`m2_arm.py` + `build_cross_features.py`) |
| 9 | `rogii-exp293-modelb-m2` | `/kaggle/input/rogii-exp293-modelb-m2` | **既存**(exp293 で作成、40MB) |

★**新規アタッチは #5 の1つだけ**。他はすべて exp293 の提出でアタッチ済のものと同一。

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 / L4**。P100 は UPF が CPU に落ちて +20分 |
| Internet | 不要 |
| 出力 | `submission.csv` |
| exp293 からの追加コスト | CNN-SDF の forward が 10 → **15モデル**(+50%) |

## 実行時に見るべきログ

```
[cfg] ★exp295 F6xavg2b ...                     全パスが OK(★SDF v3.7 も OK)
[asset] final_features=441                     441(421 + M2 20列)
[sdf] ... folds=5+5+5 (feat=v3.1 argmin / ★arm=v3.51+v3.7 の10モデル平均 ...)   ★5+5+5
[sdf:feat_v31_argmin] ...
[sdf:arm_avg2b_argmin] ...                     ★"avg2b" になっている
[upf] 9列が井ごとに定数=True
[m2] cross_m2 generated 19 cols (expect 19)
[tabm] models=10 ...
[blend] w={{'modelb': {BLEND_W[0]:.3f}, 'warp': {BLEND_W[1]:.3f}, 'hmm': {BLEND_W[2]:.3f}, 'sdf_arm': {BLEND_W[3]:.3f}, 'tabm': {BLEND_W[4]:.3f}, 'm2': {BLEND_W[5]:.3f}}}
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
        local_tabm=str(REPO / "EXP/exp292/deploy/datasets/rogii-exp292-tabm"),
        local_modelb=str(E293 / "datasets" / "rogii-exp293-modelb-m2"),
        local_m2lib=str(REPO / "EXP/exp283/deploy"),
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
        ("CV = 6.0263", abs(CV - 6.0263) < 5e-4),
        # --- exp293 の資産が壊れていない(退行チェック)---
        ("アームが6本", "!= (6, len(test_df))" in engine and "!= (5, len(test_df))" not in engine),
        ("BLEND_ARMS に m2", '"m2")' in engine),
        ("ModelB は 441列", "!= 441" in engine and "!= 421" not in engine),
        ("M2 を test 上で計算する", "fit_m2" in engine and "add_cross_m2" in engine),
        ("TabM は残っている", "def compute_tabm_arm" in engine),
        ("savgol は外れたまま", "_savgol_future(_decode_to_full" not in engine),
        ("UPF10 は残っている", "build_upf_sidecar" in engine),
        ("clip_rate が 6本", "for j in range(6)]" in engine),
        ("__main__ トレーラを除去", 'if __name__ == "__main__":' not in engine),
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
    print(f"[blend] arms={_F6['weights']}")
    print(f"        w={BLEND_W}")
    print(f"        cubic={BLEND_CUBIC}")
    print(f"        CV={CV:.4f}  (exp293 F6 base {CV_BASE:.4f} から {CV - CV_BASE:+.4f}, "
          f"P(改善)={BOOT['p_improve']:.3f})")


if __name__ == "__main__":
    main()
