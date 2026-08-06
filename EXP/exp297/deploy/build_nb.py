#!/usr/bin/env python3
"""exp297 deploy — 提出用 NB を生成する(★F6 6アーム + **C354** = 7アーム、773CV **5.9909**)。

ユーザ依頼(2026-08-04):「手元に重みがある old 版で提出用の ipynb を作成してください(exp296/exp297)」

土台 = [exp293/deploy/build_nb.py](../../exp293/deploy/build_nb.py) が作る F6 エンジン
      (ModelB441+M2 / WARP / HMM / CNN-SDF / TabM / M2 の6アーム、773CV 6.0744 = 従来の最良 CV)。
そこに **C354 を第7アーム**として足し、`BLEND_W`/`BLEND_CUBIC` を B1o の full-fit に差し替える。

  773 honest CV: exp293 F6 **6.0744** → 本 NB **5.9909**(Δ −0.0836、井 bootstrap P(改善)=0.992)
  ★**773 honest CV が初めて 6.0 を切った構成**(全 exp 通じて最良)

★C354 は **old/CV609 版**(単体 6.9563)。strict 版(6.9715)との差はブレンド後で
  5.9909 vs 5.9947 = **−0.0038 で MDE(0.0132)以下**。
  C354 のアーム定義・移植の詳細は [exp296/deploy/c354_block.py](../../exp296/deploy/c354_block.py)。

使い方:
  python3 EXP/exp297/deploy/build_nb.py
"""
from __future__ import annotations

import importlib.util as _ilu
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E297 = HERE.parent
REPO = E297.parents[1]
E296D = REPO / "EXP" / "exp296" / "deploy"
E293 = REPO / "EXP" / "exp293" / "deploy"
NB_NAME = "submission_exp297_f6_c354_7arm.ipynb"


def _load(path: Path, name: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(E296D))
import c354_block as CB  # noqa: E402

B293 = _load(E293 / "build_nb.py", "exp293_build_nb")

# ---- B1o(old C354)の full-fit 定数(deploy_constants_old.json が唯一の出所。丸めない)----
_D = json.loads((REPO / "EXP/exp296/artifacts/deploy_constants_old.json").read_text(encoding="utf-8"))["B1o"]
BLEND_W = tuple(_D["fullfit_weights"])
BLEND_CUBIC = tuple(_D["fullfit_cubic"])
CV = float(_D["cv"])
assert _D["arms"] == ["modelb441", "warp", "hmm", "sdf", "tabm", "m2", "c354"], f"アーム順が違う: {_D['arms']}"
assert abs(sum(BLEND_W) - 1.0) < 1e-12, f"重みの和が 1 でない: {sum(BLEND_W)!r}"
assert len(BLEND_W) == 7, f"アームが7本でない: {len(BLEND_W)}"
assert abs(CV - 5.9909) < 5e-4, f"CV が 5.9909 でない: {CV}"

PATCHES = [
    # 1) C354 の計算ブロックを arms 組み立ての直前に差し込む
    (CB.ENGINE_ANCHOR, CB.ENGINE_BLOCK + CB.ENGINE_ANCHOR),
    # 2) アームを7本にする
    ('BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm", "tabm", "m2")   # ★exp293 F6',
     'BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm", "tabm", "m2", "c354")   # ★exp297 F6+C354'),
    (f"BLEND_W = {B293.BLEND_W!r}   # ★exp293 F6 6arm full-fit",
     f"BLEND_W = {BLEND_W!r}   # ★exp297 B1o 7arm full-fit(old C354)"),
    (f"BLEND_CUBIC = {B293.BLEND_CUBIC!r}   # ★exp293 F6 6arm full-fit",
     f"BLEND_CUBIC = {BLEND_CUBIC!r}   # ★exp297 B1o 7arm full-fit(old C354)"),
    ('        _m2d,                                         # ★exp293 M2(exp233 局所線形 path-integral)\n'
     '    ])\n'
     '    if arms.shape != (6, len(test_df)):',
     '        _m2d,                                         # exp293 M2(exp233 局所線形 path-integral)\n'
     '        c354_d,                                       # ★exp297 C354(yiyu FG2_NUPF_A2_M2, old版)\n'
     '    ])\n'
     '    if arms.shape != (7, len(test_df)):'),
    ('    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(6)]',
     '    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(7)]'),
    ('        "mode": "exp293 F6 6arm (ModelB441+M2, TabM, M2 arm): winsor(1.25) -> convex -> odd cubic",',
     '        "mode": "★exp297 B1o 7arm (F6 + C354 old/CV609): winsor(1.25) -> convex -> odd cubic",'),
]


def build_engine_source() -> str:
    return CB.apply(B293.build_engine_source(), PATCHES).rstrip() + "\n"


def build_config() -> str:
    # ★土台は **exp293 の** CONFIG_TMPL(M2_LIB と V5NA_ASSET=441列版を含む)。
    #   2026-08-05: ここを B292 のものにしていたため Kaggle で `KeyError: 'M2_LIB'`。
    cfg = B293.CONFIG_TMPL
    for old, new in CB.config_patches(str(REPO), cfg):
        if cfg.count(old) != 1:
            raise SystemExit(f"CONFIG のアンカーが一意でない: {old[:120]}")
        cfg = cfg.replace(old, new)
    cfg = cfg.replace(
        'print("[cfg] ★exp293 F6 6arm (ModelB441+M2 / TabM / M2 arm)  WARP=e207  '
        'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")',
        'print("[cfg] ★exp297 B1o 7arm (F6 + C354 old/CV609)  WARP=e207  '
        'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")')
    return cfg.format(
        nb=NB_NAME, cv=CV,
        local_m2lib=str(REPO / "EXP/exp283/deploy"),
        local_assets=str(REPO / "EXP/exp276/deploy/datasets/rogii-exp276-geo-assets"),
        local_sdf=str(REPO / "wody_wody/kaggle_infer_v3.1"),
        local_sdf2=str(REPO / "wody_wody/kaggle_infer_v3.51"),
        local_upf=str(REPO / "EXP/exp289/kaggle/upload"),
        local_modelb=str(E293 / "datasets" / "rogii-exp293-modelb-m2"),
        local_tabm=str(REPO / "EXP/exp292/deploy/datasets/rogii-exp292-tabm"),
        local_pseudo=str(REPO / "EXP/exp262/artifacts/pseudo_root"),
    )


ATTACH_MD = f"""# exp297 提出 — **F6(6アーム) + C354 = 7アーム**(773CV **{CV:.4f}** = ★全 exp 最良)

[exp293](../../exp293/deploy/)(F6 = ModelB441+M2 / WARP / HMM / CNN-SDF / TabM / M2、773CV 6.0744)の
エンジンに、チームメイト yiyu の **C354(`FG2_NUPF_A2_M2` = 354特徴 LightGBM、単体 6.9563)を第7アーム**
として追加。**他のアーム・特徴・後処理は 1 バイトも変えていない**(足しただけ)。

| 構成 | 773 honest CV | public LB |
|---|---:|---:|
| exp292 V5(5アーム) | 6.3134 | **5.789**(team 最良) |
| exp293 F6(6アーム) | 6.0744 | 5.957 |
| [exp296](../../exp296/deploy/) = V5 + C354(6アーム) | 6.0714 | 未提出 |
| **本 NB = F6 + C354(7アーム)** | **{CV:.4f}** | 未提出 |

ΔCV = **−0.0836**、井単位 paired bootstrap **P(改善) = 0.992**(CI90 [−0.145, −0.025])。
★**773 honest CV が初めて 6.0 を切った**。

## ★何が起きるのか

C354 は **CNN-SDF / GSN 由来の列を1列も持たない**ため、我々の CNN-SDF アームとの
ρ_level が **0.552** しかない(ModelB441 は 0.868)。その結果:

```
ModelB441  w .147 → .006    ← C354 が置き換える(SDF と重複していた分)
CNN-SDF    w .288 → .360    ← 解放される
C354                 .241
```

⚠ **ModelB441 は重み .006 でも計算を残す**: **441特徴は TabM の入力**(TabM は 421列を使う)であり、
HMM の drift は **C354 の A2 ブロック(`path_hmm_d`)の入力**でもある。

## ⚠ 位置づけ — **private 枠(773CV 基準)**

土台の exp293 F6 は public **5.957**(team 最良 exp292 5.789 より +0.168 悪い)。gap モデル
`gap_new = (1−w_eff)·gap_old + w_eff·gap_arm`(w_eff = **0.241**、gap_old = −0.117)から、
**exp292 の 5.789 を更新する分岐点は gap_C354 ≈ −0.53** と厳しい。
→ **public 狙いなら [exp296](../../exp296/deploy/)(分岐点 +0.13)の方が有利。
本 NB は 773CV 基準の private 枠**([[exp175]])。

---

## 🗂️ アタッチが必要なデータセット

| # | 名前 | Kaggle 上の絶対パス | 状態 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須 |
| 2 | `rogii-exp276-geo-assets` | `/kaggle/input/rogii-exp276-geo-assets` | **既存** |
| 3 | `rogii-cnn-sdf-v31` | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | **既存** |
| 4 | `rogii-cnn-sdf-v351` | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | **既存** |
| 5 | `rogii-upf-code-geo5` | `/kaggle/input/rogii-upf-code-geo5` | **既存** |
| 6 | `rogii-exp292-tabm` | `/kaggle/input/rogii-exp292-tabm` | **既存**(101MB) |
| 7 | `rogii-exp283-m2lib` | `/kaggle/input/rogii-exp283-m2lib` | **既存**(exp293 で作成) |
| 8 | `rogii-exp293-modelb-m2` | `/kaggle/input/rogii-exp293-modelb-m2` | **既存**(exp293 で作成、40MB) |
| 9 | {CB.ATTACH_ROWS[2:]}

★**新規アタッチは #9 の1つだけ**。他はすべて exp293 の提出でアタッチ済のものと同一。

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 / L4**。P100 は UPF が CPU に落ちて +20分 |
| Internet | 不要 |
| 出力 | `submission.csv` |
| exp293 からの追加コスト | ★**C354 チェーン**(yiyu M2 + STRIDE + yiyu WARP + full249×5 + FG2×5 + C354×5)。
yiyu の Kaggle 実測(3井)では 464秒中 **C354 部分が 330秒**(うち fold0 284秒 = 特徴構築 + JIT) |

## 実行時に見るべきログ

```
[cfg] ★exp297 B1o 7arm ...            全パスが OK(★C354_A2/FG2/D/WARP も OK)
[asset] final_features=441            441(421 + M2 20列)
[m2] cross_m2 generated 19 cols
[c354:m2]     mean=... std=...        ★3井 smoke では mean=-0.832784 std=7.129217
[c354:stride] mean=... std=...        ★3井 smoke では mean=-2.502622 std=10.203408
[c354] total=...s mean=... std=...
[blend] w={{'modelb': {BLEND_W[0]:.3f}, 'warp': {BLEND_W[1]:.3f}, 'hmm': {BLEND_W[2]:.3f}, 'sdf_arm': {BLEND_W[3]:.3f}, 'tabm': {BLEND_W[4]:.3f}, 'm2': {BLEND_W[5]:.3f}, 'c354': {BLEND_W[6]:.3f}}}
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
        ("アームが7本", "!= (7, len(test_df))" in engine and "!= (6, len(test_df))" not in engine),
        ("BLEND_ARMS に c354", '"c354")' in engine),
        ("c354_d が vstack に入る", "        c354_d," in engine),
        ("M2 アームも残っている", "        _m2d," in engine),
        ("C354 ブロックが入った", "def _load_named_c354" in engine and "_pc354(" in engine),
        ("★C354 は hmm_d を使う", "np.asarray(hmm_d, np.float32), _cst, _cm2" in engine),
        ("★C354 は arms の直前", engine.index("_pc354(") < engine.index("    arms = np.vstack([")),
        ("★C354 の M2 は exp283 版と別名", '"yiyu_m2_arm"' in engine and "import m2_arm as _m2" in engine),
        ("★deploy_warp を一意名でロード", '"yiyu_deploy_warp"' in engine),
        ("clip_rate が 7本", "for j in range(7)]" in engine),
        ("BLEND_W が差し替わった", repr(BLEND_W) in engine),
        ("BLEND_CUBIC が差し替わった", repr(BLEND_CUBIC) in engine),
        ("ModelB は 441列", "!= 441" in engine and "!= 421" not in engine),
        ("CONFIG に C354 の4パス", all(k in config for k in ("C354_A2", "C354_FG2", "C354_D", "C354_WARP"))),
        ("★CONFIG に M2_LIB(exp293 土台)", '"M2_LIB": M2_LIB' in config and "M2_LIB = Path(" in config),
        ("★V5NA_ASSET が exp293(441列)", "rogii-exp293-modelb-m2" in config),
        ("★engine が参照する cfg キーが全て CONFIG にある",
         all((f'"{k}"' in config) for k in
             sorted(set(__import__("re").findall(r'cfg\["([A-Z0-9_]+)"\]', engine))))),
        ("★CONFIG は Path 型", 'C354_ROOT = Path(' in config),
        ("__main__ トレーラを除去", 'if __name__ == "__main__":' not in engine),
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
