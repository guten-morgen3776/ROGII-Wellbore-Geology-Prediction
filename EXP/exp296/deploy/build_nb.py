#!/usr/bin/env python3
"""exp296 deploy — 提出用 NB を生成する(★V5 5アーム + **C354** = 6アーム、773CV **6.0714**)。

ユーザ依頼(2026-08-04):「手元に重みがある old 版で提出用の ipynb を作成してください(exp296/exp297)」

土台 = [exp292/deploy/build_nb.py](../../exp292/deploy/build_nb.py) が作る V5 エンジン
      (ModelB421 / WARP / HMM / CNN-SDF / TabM の5アーム、public LB **5.789** = team 最良)。
そこに **C354 を第6アーム**として足し、`BLEND_W`/`BLEND_CUBIC` を A1o の full-fit に差し替える。

  773 honest CV: exp292 V5 **6.3134** → 本 NB **6.0714**(Δ −0.2421、井 bootstrap P(改善)=1.000)

★**C354 は old/CV609 版**(単体 6.9563)。strict 版(6.9715)の重みは存在しないが、
  ブレンド後の差は 6.0714 vs 6.0731 = **−0.0017 で MDE(0.0132)以下**([../README.md](../README.md) §7 / deploy/README §0)。

★**full-fit で modelb w=0 / hmm w=0**。ただし **ModelB と HMM の計算は残す**:
  - ModelB の 421特徴生成は **TabM の入力**として必須
  - HMM の drift は **C354 の A2 ブロック(`path_hmm_d`)の入力**として必須
  → 省けるのは「ModelB の LGBM 予測」と「HMM をアームとして使うこと」だけで、実質的な短縮にならない。
    重み 0 のまま vstack に入れておく方が安全(構造をエンジンと一致させる)。

使い方:
  python3 EXP/exp296/deploy/build_nb.py
"""
from __future__ import annotations

import importlib.util as _ilu
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E296 = HERE.parent
REPO = E296.parents[1]
E292 = REPO / "EXP" / "exp292" / "deploy"
NB_NAME = "submission_exp296_v5_c354_6arm.ipynb"


def _load(path: Path, name: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(HERE))
import c354_block as CB  # noqa: E402

B292 = _load(E292 / "build_nb.py", "exp292_build_nb")

# ---- A1o(old C354)の full-fit 定数(deploy_constants_old.json が唯一の出所。丸めない)----
_D = json.loads((E296 / "artifacts" / "deploy_constants_old.json").read_text(encoding="utf-8"))["A1o"]
BLEND_W = tuple(_D["fullfit_weights"])
BLEND_CUBIC = tuple(_D["fullfit_cubic"])
CV = float(_D["cv"])
assert _D["arms"] == ["modelb", "warp", "hmm", "sdf", "tabm", "c354"], f"アーム順が違う: {_D['arms']}"
assert abs(sum(BLEND_W) - 1.0) < 1e-12, f"重みの和が 1 でない: {sum(BLEND_W)!r}"
assert len(BLEND_W) == 6, f"アームが6本でない: {len(BLEND_W)}"
assert abs(CV - 6.0714) < 5e-4, f"CV が 6.0714 でない: {CV}"

PATCHES = [
    # 1) C354 の計算ブロックを arms 組み立ての直前に差し込む
    (CB.ENGINE_ANCHOR, CB.ENGINE_BLOCK + CB.ENGINE_ANCHOR),
    # 2) アームを6本にする
    ('BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm", "tabm")   # ★exp292',
     'BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm", "tabm", "c354")   # ★exp296 V5+C354'),
    (f"BLEND_W = {B292.BLEND_W!r}   # ★exp292 5arm full-fit",
     f"BLEND_W = {BLEND_W!r}   # ★exp296 A1o 6arm full-fit(old C354)"),
    (f"BLEND_CUBIC = {B292.BLEND_CUBIC!r}   # ★exp292 5arm full-fit",
     f"BLEND_CUBIC = {BLEND_CUBIC!r}   # ★exp296 A1o 6arm full-fit(old C354)"),
    ('        tabm_d,                                       # ★exp292 TabM(421列, 10モデル平均)\n'
     '    ])\n'
     '    if arms.shape != (5, len(test_df)):',
     '        tabm_d,                                       # exp292 TabM(421列, 10モデル平均)\n'
     '        c354_d,                                       # ★exp296 C354(yiyu FG2_NUPF_A2_M2, old版)\n'
     '    ])\n'
     '    if arms.shape != (6, len(test_df)):'),
    ('    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(5)]',
     '    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(6)]'),
    ('        "mode": "exp292 5arm (exp289 ModelB421 + TabM): winsor(1.25) -> convex -> odd cubic",',
     '        "mode": "★exp296 A1o 6arm (V5 + C354 old/CV609): winsor(1.25) -> convex -> odd cubic",'),
]


def build_engine_source() -> str:
    return CB.apply(B292.build_engine_source(), PATCHES).rstrip() + "\n"


def build_config() -> str:
    cfg = B292.CONFIG_TMPL
    for old, new in CB.config_patches(str(REPO), cfg):
        if cfg.count(old) != 1:
            raise SystemExit(f"CONFIG のアンカーが一意でない: {old[:120]}")
        cfg = cfg.replace(old, new)
    cfg = cfg.replace(
        'print("[cfg] exp292 5arm (exp289 ModelB421 + TabM)  WARP=e207  '
        'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")',
        'print("[cfg] ★exp296 A1o 6arm (V5 + C354 old/CV609)  WARP=e207  '
        'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")')
    return cfg.format(
        nb=NB_NAME, cv=CV,
        local_assets=str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets"),
        local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
        local_sdf2=str(REPO / "wody_wody/kaggle_infer_v3.51"),
        local_upf=str(REPO / "EXP/exp289/kaggle/upload"),
        local_modelb=str(REPO / "EXP/exp289/deploy/datasets/rogii-exp289-modelb-upf10"),
        local_tabm=str(REPO / "EXP/exp292/deploy/datasets/rogii-exp292-tabm"),
        local_pseudo=str(REPO / "EXP/exp262/artifacts/pseudo_root"),
    )


ATTACH_MD = f"""# exp296 提出 — **V5(5アーム) + C354 = 6アーム**(773CV **{CV:.4f}**)

[exp292](../../exp292/deploy/)(public LB **5.789** = team 最良)のエンジンに、
チームメイト yiyu の **C354(`FG2_NUPF_A2_M2` = 354特徴 LightGBM、単体 6.9563)を第6アーム**として追加。
**他のアーム・特徴・後処理は 1 バイトも変えていない**(足しただけ)。

| 構成 | 773 honest CV | public LB |
|---|---:|---:|
| exp292 V5(5アーム) | 6.3134 | **5.789**(team 最良) |
| exp293 F6(6アーム, +M2) | 6.0744 | 5.957 |
| **本 NB = V5 + C354** | **{CV:.4f}** | 未提出 |
| [exp297](../../exp297/deploy/) = F6 + C354(7アーム) | 5.9909 | 未提出 |

ΔCV = **−0.2421**、井単位 paired bootstrap **P(改善) = 1.000**(CI90 [−0.351, −0.145])。

## ★何が起きるのか

C354 は **CNN-SDF / GSN 由来の列を1列も持たない**ため、我々の CNN-SDF アームとの
ρ_level が **0.552** しかない(ModelB は 0.74)。その結果:

```
ModelB421  w .193 → 0.000   ← C354 が置き換える(SDF と重複していた分)
CNN-SDF    w .311 → .392    ← 解放される
C354                 .376
```

⚠ **ModelB と HMM は重み 0 でも計算を残している**:
ModelB の **421特徴は TabM の入力**、HMM の drift は **C354 の A2 ブロック(`path_hmm_d`)の入力**。

## ⚠ 位置づけ — public は未知数

C354 は**一度も提出されていない**ので gap(LB−CV)が未知。gap モデル
`gap_new = (1−w_eff)·gap_old + w_eff·gap_arm`(w_eff = **0.376**、gap_old = −0.524)から、
**exp292 の LB 5.789 を更新する分岐点は gap_C354 ≈ +0.13**。
[../README.md](../README.md) §7 の 52井 draw 模擬では **LB 5.88 前後**(exp292 と exp293 の間)と読める。
→ **public 枠は exp292 据え置きが原則。本 NB は private 枠(773CV 基準 [[exp175]])**。

---

## 🗂️ アタッチが必要なデータセット

| # | 名前 | Kaggle 上の絶対パス | 状態 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須 |
| 2 | `rogii-exp276-geo-assets` | `/kaggle/input/rogii-exp276-geo-assets` | **既存** |
| 3 | `rogii-cnn-sdf-v31` | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | **既存** |
| 4 | `rogii-cnn-sdf-v351` | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | **既存** |
| 5 | `rogii-upf-code-geo5` | `/kaggle/input/rogii-upf-code-geo5` | **既存** |
| 6 | `rogii-exp289-modelb-upf10` | `/kaggle/input/rogii-exp289-modelb-upf10` | **既存**(29MB) |
| 7 | `rogii-exp292-tabm` | `/kaggle/input/rogii-exp292-tabm` | **既存**(101MB) |
| 8 | {CB.ATTACH_ROWS[2:]}

★**新規アタッチは #8 の1つだけ**。他はすべて exp292 の提出でアタッチ済のものと同一。

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 / L4**。P100 は UPF が CPU に落ちて +20分 |
| Internet | 不要 |
| 出力 | `submission.csv` |
| exp292 からの追加コスト | ★**C354 チェーン**(yiyu M2 + STRIDE + yiyu WARP + full249×5 + FG2×5 + C354×5)。
yiyu の Kaggle 実測(3井)では 464秒中 **C354 部分が 330秒**(うち fold0 284秒 = 特徴構築 + JIT) |

## 実行時に見るべきログ

```
[cfg] ★exp296 A1o 6arm ...            全パスが OK(★C354_A2/FG2/D/WARP も OK)
[asset] final_features=421            421(411 + UPF10)
[c354:m2]     mean=... std=...        ★3井 smoke では mean=-0.832784 std=7.129217
[c354:stride] mean=... std=...        ★3井 smoke では mean=-2.502622 std=10.203408
[c354] total=...s mean=... std=...
[blend] w={{'modelb': 0.0, 'warp': {BLEND_W[1]:.3f}, 'hmm': 0.0, 'sdf_arm': {BLEND_W[3]:.3f}, 'tabm': {BLEND_W[4]:.3f}, 'c354': {BLEND_W[5]:.3f}}}
[sanity] rows=... wells=...
```
"""


def md_cell(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code_cell(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": t.rstrip("\n").splitlines(True)}


def build_notebook() -> dict:
    cells = [md_cell(ATTACH_MD), code_cell(build_config()), code_cell(build_engine_source()),
             code_cell("# ============ 推論を実行し submission.csv を書き出す ============\nmain()\n")]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    engine, config = build_engine_source(), build_config()
    checks = [
        ("ブレンド重みの和が 1(1e-12)", abs(sum(BLEND_W) - 1.0) < 1e-12),
        ("アームが6本", "!= (6, len(test_df))" in engine and "!= (5, len(test_df))" not in engine),
        ("BLEND_ARMS に c354", '"c354")' in engine),
        ("c354_d が vstack に入る", "        c354_d," in engine),
        ("C354 ブロックが入った", "def _load_named_c354" in engine and "_pc354(" in engine),
        ("★C354 は hmm_d を使う", "np.asarray(hmm_d, np.float32), _cst, _cm2" in engine),
        ("★C354 は arms の直前", engine.index("_pc354(") < engine.index("    arms = np.vstack([")),
        ("★m2_arm を一意名でロード", '"yiyu_m2_arm"' in engine),
        ("★deploy_warp を一意名でロード", '"yiyu_deploy_warp"' in engine),
        ("clip_rate が 6本", "for j in range(6)]" in engine),
        ("BLEND_W が差し替わった", repr(BLEND_W) in engine),
        ("BLEND_CUBIC が差し替わった", repr(BLEND_CUBIC) in engine),
        ("ModelB は 421列のまま", "!= 421" in engine),
        ("CONFIG に C354 の4パス", all(k in config for k in ("C354_A2", "C354_FG2", "C354_D", "C354_WARP"))),
        ("CONFIG に存在チェック", 'C354_D / "fg2_nupf_a2_m2_models"' in config),
        ("★CONFIG は Path 型", 'C354_ROOT = Path(' in config),
        ("__main__ トレーラを除去", 'if __name__ == "__main__":' not in engine),
        ("build_config が _CFG を返すスタブ", "return _CFG" in engine),
    ]
    ok = all(c for _, c in checks)
    for name, cond in checks:
        print(f"[check] {'OK  ' if cond else '✗ NG'} {name}")
    if not ok:
        raise SystemExit("事前チェックに失敗した")

    nb = build_notebook()
    out = HERE / NB_NAME
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n[write] {out}  cells={len(nb['cells'])}  engine={len(engine)} chars")
    print(f"[blend] arms={_D['arms']}\n        w={BLEND_W}\n        cubic={BLEND_CUBIC}  CV={CV:.4f}")


if __name__ == "__main__":
    main()
