#!/usr/bin/env python3
"""exp293 deploy — 提出用 NB を生成する(★最良 CV 版 = F6: 6アーム + M2 入り ModelB)。

ユーザ依頼(2026-08-03):「TabM を再学習させるのは面倒なので提出用の ipynb を作成。最良 CV 版」

構成 = [exp292/deploy/build_nb.py](../../exp292/deploy/build_nb.py) が作るエンジン
      (exp289 ModelB421+UPF10 → savgol オフ → TabM 第5アーム)に、さらに3点パッチ:

  1. **ModelB を 441列**に差し替え(421 + `m2_base_d` + cross_m2 19列)。
     資産は `rogii-exp293-modelb-m2`([../artifacts/modelb/arm_upf_s42](../artifacts/modelb/arm_upf_s42))。
  2. **M2 を test 上で計算**([exp283/deploy/m2_arm.py](../../exp283/deploy/m2_arm.py) をそのまま使う)。
     ★M2 は学習済み重みを持たず、提出時に `train/` 773井から場と κ をその場フィットする(約40秒)。
     `add_cross_m2` は exp283 の `build_cross_features.py` にある(exp292 が既に CROSS_LIB を持つ)。
  3. **M2 を第6アーム**として線形層に追加。`BLEND_W`/`BLEND_CUBIC` を F6 の full-fit に差し替え。

  773 honest CV: exp292 5アーム **6.3134** → **F6 6.0744**(−0.2390)

⚠**public LB は悪化する見込み**(予測 5.93 前後 vs exp292 実測 **5.789**)。
  M2 の gap(LB−CV)は +1.107 で、我々のブレンド(実測 −0.524)と 1.63 離れている。
  → **本 NB は private(773CV 基準 [[exp175]])狙いの枠**。public 最良は exp292 のまま。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp293/deploy/build_nb.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E293 = HERE.parent
REPO = E293.parents[1]
E292 = REPO / "EXP" / "exp292" / "deploy"
E283 = REPO / "EXP" / "exp283" / "deploy"
NB_NAME = "submission_exp293_f6_m2_6arm.ipynb"
MODELB_DS = HERE / "datasets" / "rogii-exp293-modelb-m2"

# ★exp292/exp289 の build_nb.py も同じモジュール名なので、素の import だと循環する
#   (sys.modules['build_nb'] が先に自分/exp292 で埋まり、exp289 を取りに行けない)。
#   → **明示パス + 一意なモジュール名**でロードする。
#     exp292 側の `import build_nb as B289` は sys.modules に 'build_nb' が無い状態で
#     走るので、sys.path 先頭の exp289 を正しく拾う。
import importlib.util as _ilu  # noqa: E402


def _load(path: Path, name: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B292 = _load(E292 / "build_nb.py", "exp292_build_nb")

# ---- F6 の full-fit ブレンド定数(blend_f56.json が唯一の出所。丸めない)----
_F = json.loads((E293 / "artifacts" / "blend_f56.json").read_text(encoding="utf-8"))["F6"]
BLEND_W = tuple(_F["fullfit_weights"])
BLEND_CUBIC = tuple(_F["fullfit_cubic"])
CV = float(_F["cv"])
assert abs(sum(BLEND_W) - 1.0) < 1e-12, f"重みの和が 1 でない: {sum(BLEND_W)!r}"
assert len(BLEND_W) == 6, f"アームが6本でない: {len(BLEND_W)}"
assert _F["modelb_cols"] == 441, f"ModelB が 441列でない: {_F['modelb_cols']}"

M2_BLOCK = '''
    # ========================================================================
    # ★exp293 — M2(exp233 局所線形 path-integral)を test 上で計算する
    #   [exp283/deploy/m2_arm.py](../../exp283/deploy/m2_arm.py) をそのまま呼ぶ。
    #   ★M2 は学習済み重みを持たない。提出時に train/ 773井から場と κ をフィットする(~40秒)。
    #   ⚠この井は test なので own_wi=-1(自己除外は自動的に成立)。
    # ========================================================================
    import sys as _sys2
    _m2lib = str(cfg["M2_LIB"])
    if _m2lib not in _sys2.path:
        _sys2.path.insert(0, _m2lib)
    import m2_arm as _m2
    _m2_fit = _m2.fit_m2(str(cfg["COMP_DIR"]))
    _m2_cols = _m2.attach_to_test_df(test_df, _m2_fit, Path(cfg["COMP_DIR"]),
                                     add_arm=True, add_materials=False, add_m3=False)
    if "m2_base_d" not in test_df.columns:
        raise RuntimeError("m2_base_d が作られていない")
    _m2d = test_df["m2_base_d"].to_numpy(np.float64)
    if not np.isfinite(_m2d).all():
        raise RuntimeError("m2_base_d に非有限値")
    print(f"[m2] cols={_m2_cols} drift mean={_m2d.mean():+.4f} std={_m2d.std():.4f} "
          f"p1={np.percentile(_m2d,1):+.2f} p99={np.percentile(_m2d,99):+.2f}", flush=True)
    # ★cross_m2 19列(exp283 train_modelb.add_cross_m2(with_sg=False) と同一式)
    #   ⚠エンジンが import 済みの `bcf` は **exp276 の CROSS_LIB** 版で add_cross_m2 を持たない
    #     (2026-08-03 の e2e で AttributeError を実測)。exp283 版を **別名でロード**して呼ぶ。
    import importlib.util as _ilu2
    _bcm_path = Path(cfg["M2_LIB"]) / "build_cross_features.py"
    if not _bcm_path.exists():
        raise RuntimeError(f"exp283 版 build_cross_features.py が無い: {_bcm_path}")
    _spec2 = _ilu2.spec_from_file_location("exp283_cross", _bcm_path)
    _bcm = _ilu2.module_from_spec(_spec2)
    _spec2.loader.exec_module(_bcm)
    _m2x = _bcm.add_cross_m2(test_df, anchor_label="exp249", with_sg=False)
    print(f"[m2] cross_m2 generated {len(_m2x)} cols (expect 19)", flush=True)
    if len(_m2x) != 19:
        raise RuntimeError(f"cross_m2 が 19列でない: {len(_m2x)}")
    t = stamp("m2_arm_and_cross", t)

'''

PATCHES = [
    # 1) ModelB の列数ゲート 421 → 441
    ('    if len(final_features) != 421:',
     '    if len(final_features) != 441:'),
    ('        raise RuntimeError(f"exp289 features.json expected 421 cols(411+UPF10), got {len(final_features)}")',
     '        raise RuntimeError(f"exp293 features.json expected 441 cols(421+M2 20列), got {len(final_features)}")'),
    # 2) M2 を UPF10 の直後(=特徴監査の直前)に作る
    #    ★アンカーは exp289 のパッチ適用**後**の文言。bcf は 1245行で import 済み、
    #      UPF10 は直前の 1387行で完了しているので、この位置なら両方に依存できる。
    ('    # 特徴監査 — 421列すべて存在するか(sdf_base_d/hmm_base_d passthrough + UPF10 含む)',
     M2_BLOCK + '    # 特徴監査 — 441列すべて存在するか(M2 20列 + UPF10 を含む)'),
    # 3) アームを6本にする
    ('BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm", "tabm")   # ★exp292',
     'BLEND_ARMS = ("modelb", "warp", "hmm", "sdf_arm", "tabm", "m2")   # ★exp293 F6'),
    (f"BLEND_W = {B292.BLEND_W!r}   # ★exp292 5arm full-fit",
     f"BLEND_W = {BLEND_W!r}   # ★exp293 F6 6arm full-fit"),
    (f"BLEND_CUBIC = {B292.BLEND_CUBIC!r}   # ★exp292 5arm full-fit",
     f"BLEND_CUBIC = {BLEND_CUBIC!r}   # ★exp293 F6 6arm full-fit"),
    ('        tabm_d,                                       # ★exp292 TabM(421列, 10モデル平均)\n'
     '    ])\n'
     '    if arms.shape != (5, len(test_df)):',
     '        tabm_d,                                       # exp292 TabM(421列, 10モデル平均)\n'
     '        _m2d,                                         # ★exp293 M2(exp233 局所線形 path-integral)\n'
     '    ])\n'
     '    if arms.shape != (6, len(test_df)):'),
    ('    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(5)]',
     '    clip_rate = [float(np.mean(np.abs(arms[j] - clipped[j]) > 1e-9)) for j in range(6)]'),
    ('        "mode": "exp292 5arm (exp289 ModelB421 + TabM): winsor(1.25) -> convex -> odd cubic",',
     '        "mode": "exp293 F6 6arm (ModelB441+M2, TabM, M2 arm): winsor(1.25) -> convex -> odd cubic",'),
    # 4) ★TabM は **自分の 421列** を使う(ModelB は 441列になったので分離した)
    #    exp292 では両者が偶然一致していたため final_features をそのまま渡していたが、
    #    exp293 では ModelB 441 / TabM 421 で食い違う(2026-08-03 の e2e で実測)。
    ('    cols = list(final_features)\n'
     '    if cols != meta["feats"]:\n'
     '        bad = [(i, a, b) for i, (a, b) in enumerate(zip(cols, meta["feats"])) if a != b][:5]\n'
     '        raise RuntimeError(f"TabM の列順が学習時と不一致(len {len(cols)} vs {len(meta[\'feats\'])}, "\n'
     '                           f"先頭5件 {bad})")',
     '    # ★TabM は学習時の 421列を meta.json から取る(ModelB の final_features とは別物)\n'
     '    cols = list(meta["feats"])\n'
     '    _miss = [c for c in cols if c not in test_df.columns]\n'
     '    if _miss:\n'
     '        raise RuntimeError(f"TabM の特徴が test_df に無い({len(_miss)}件): {_miss[:5]}")\n'
     '    print(f"[tabm] cols={len(cols)}(ModelB は {len(final_features)}列)", flush=True)'),
]


def build_engine_source() -> str:
    """★exp292 のエンジン(exp289 + savgol オフ + TabM)を土台に exp293 の差分を当てる."""
    src = B292.build_engine_source()
    for old, new in PATCHES:
        if old not in src:
            raise SystemExit(f"パッチのアンカーが見つからない:\n---\n{old[:200]}\n---")
        if src.count(old) != 1:
            raise SystemExit(f"アンカーが {src.count(old)} 箇所ある(一意でない): {old[:80]}")
        src = src.replace(old, new)
    return src.rstrip() + "\n"


ATTACH_MD = f"""# exp293 提出 — ★**最良 CV 版**(F6 = 6アーム + M2 入り ModelB)

[exp292](../../exp292/deploy/)(public LB **5.789** = team 最良)のエンジンに
**M2(exp233 局所線形 path-integral)を 2箇所に投入**したもの:
**① ModelB の特徴**(421 → 441列)と **② 線形層の第6アーム**。

| | 773 honest CV | public LB |
|---|---:|---:|
| exp289(4アーム) | 6.4432 | 5.814 |
| exp292(5アーム +TabM) | 6.3134 | **5.789**(team 最良) |
| exp293 M6(M2 は線形層のみ) | 6.0990 | — |
| exp293 F5(M2 は ModelB のみ) | 6.1839 | — |
| **本 NB = F6(両方)** | **{CV:.4f}** | 未提出 |

★**入れる場所で 1.7倍差**(線形だけ −0.2144 / ModelB だけ −0.1295)、
**両方入れると加算するが 70% は重複**(単純和 −0.344 vs 実測 −0.2390)。
機序 = ModelB が M2 を吸収すると ρ\\_level(M2 vs ModelB)が 0.437 → 0.543 に上がり、
線形層の M2 重みが .238 → .203 に下がる([../README.md](../README.md) §8)。

---

## ⚠ この NB の位置づけ — **public は悪化する見込み。private 狙いの枠**

M2 の gap(LB − CV)は **+1.107**(exp233 実測 LB 10.442 / CV 9.3354)で、
我々のブレンドの実測 gap **−0.524**(exp292)と **1.63 離れている**。
M2 の実効露出 ≈ 0.233(線形 .203 + ModelB 経由)で一次近似すると:

```
gap_new = (1 − 0.233)·(−0.524) + 0.233·(+1.107) = −0.144
LB ≈ 6.0744 − 0.144 = 5.93     ← exp292 の 5.789 より +0.14 悪い
```

[exp283](../../exp283/README.md) は M2 を ModelB 特徴で入れて **ΔCV −0.204 → ΔLB +0.204(転移率 −100%)** を実測済み。
→ **public 最良は exp292 のまま。本 NB は 773CV 基準の private 枠**([[exp175]])。

---

## 🗂️ アタッチが必要なデータセット

| # | 名前 | Kaggle 上の絶対パス | 状態 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | 必須 |
| 2 | `rogii-exp276-geo-assets` | `/kaggle/input/rogii-exp276-geo-assets` | **既存** |
| 3 | `rogii-cnn-sdf-v31` | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | **既存** |
| 4 | `rogii-cnn-sdf-v351` | `/kaggle/input/rogii-cnn-sdf-v351/kaggle_infer_v3.51` | **既存** |
| 5 | `rogii-upf-code-geo5` | `/kaggle/input/rogii-upf-code-geo5` | **既存**(exp289/exp292 と同一) |
| 6 | `rogii-exp292-tabm` | `/kaggle/input/rogii-exp292-tabm` | **既存**(exp292 で作成、101MB) |
| 7 | ★**`rogii-exp283-m2lib`** | `/kaggle/input/rogii-exp283-m2lib` | ★**新規**。`EXP/exp283/deploy/` の **`m2_arm.py` と `build_cross_features.py` の2つ**を上げる(数百KB)。★後者は exp276 の CROSS\_LIB 版に `add_cross_m2` が無いため必須 |
| 8 | ★**`rogii-exp293-modelb-m2`** | `/kaggle/input/rogii-exp293-modelb-m2` | ★**新規**。`EXP/exp293/deploy/datasets/rogii-exp293-modelb-m2/` を上げる(40MB) |

★ **`rogii-exp289-modelb-upf10` は不要**(ModelB を 441列版に差し替えたため)。
新規は #7 と #8 の2つ。

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 / L4**。P100 は UPF が CPU に落ちて +20分 |
| Internet | 不要 |
| 出力 | `submission.csv` |
| exp292 からの追加コスト | M2 の場+κ フィット(train 773井)= **約40秒** |

## 実行時に見るべきログ

```
[cfg] ...                       全パスが OK
[asset] final_features=441      ★441(421 + M2 20列)
[sdf:arm_avg_argmin] ...        ★"_sg" が付かない
[upf] 9列が井ごとに定数=True
[m2] cols=... drift ...         ★M2 が計算された
[m2] cross_m2 generated 19 cols (expect 19)
[tabm] models=10 drift ...
[blend] w={{'modelb': {BLEND_W[0]:.3f}, 'warp': {BLEND_W[1]:.3f}, 'hmm': {BLEND_W[2]:.3f}, 'sdf_arm': {BLEND_W[3]:.3f}, 'tabm': {BLEND_W[4]:.3f}, 'm2': {BLEND_W[5]:.3f}}}
[sanity] rows=... wells=...
```
"""

CONFIG_TMPL = B292.CONFIG_TMPL.replace(
    "# ---- #1 コンペデータ ----",
    '''# ---- #7 ★exp293 新規: M2 推論ライブラリ(exp283 の m2_arm.py)----
M2_LIB = Path("/kaggle/input/rogii-exp283-m2lib")
_M2_LOCAL = Path("{local_m2lib}")
if not M2_LIB.exists() and _M2_LOCAL.exists():
    M2_LIB = _M2_LOCAL

# ---- #1 コンペデータ ----''').replace(
    '    "UPF_CODE": UPF_CODE, "TABM_ASSET": TABM_ASSET,\n}}',
    '    "UPF_CODE": UPF_CODE, "TABM_ASSET": TABM_ASSET, "M2_LIB": M2_LIB,\n}}').replace(
    'V5NA_ASSET = Path("/kaggle/input/rogii-exp289-modelb-upf10")',
    'V5NA_ASSET = Path("/kaggle/input/rogii-exp293-modelb-m2")   # ★exp293: 441列(421+M2 20列)').replace(
    '           ("  tabm s43 fold4", TABM_ASSET / "tabm_s43_fold4.pt")]',
    '           ("  tabm s43 fold4", TABM_ASSET / "tabm_s43_fold4.pt"),\n'
    '           ("M2_LIB", M2_LIB), ("  m2_arm.py", M2_LIB / "m2_arm.py")]').replace(
    'print("[cfg] exp292 5arm (exp289 ModelB421 + TabM)  WARP=e207  '
    'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")',
    'print("[cfg] ★exp293 F6 6arm (ModelB441+M2 / TabM / M2 arm)  WARP=e207  '
    'SDF=argmin(savgol 無し)  CV_ref={cv:.4f}")')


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
        local_upf=str(REPO / "EXP/exp289/kaggle/upload"),
        local_tabm=str(E292 / "datasets" / "rogii-exp292-tabm"),
        local_modelb=str(MODELB_DS),
        local_m2lib=str(E283),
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
    feats = json.loads((MODELB_DS / "features.json").read_text())
    e421 = json.loads((REPO / "EXP/exp289/deploy/datasets/rogii-exp289-modelb-upf10"
                       / "features.json").read_text())
    checks = [
        ("ブレンド重みの和が 1(1e-12)", abs(sum(BLEND_W) - 1.0) < 1e-12),
        ("アームが6本", "!= (6, len(test_df))" in engine and "!= (5, len(test_df))" not in engine),
        ("BLEND_ARMS に m2", '"m2")' in engine),
        ("★ModelB は 441列", "!= 441" in engine and "!= 421" not in engine),
        ("★M2 を test 上で計算する", "m2_arm" in engine and "fit_m2" in engine),
        ("★cross_m2 19列を作る", "add_cross_m2" in engine and "!= 19" in engine),
        ("★cross_m2 は exp283 版を別名ロード", "exp283_cross" in engine
         and "_bcm.add_cross_m2" in engine),
        ("★TabM は自分の 421列を使う", 'cols = list(meta["feats"])' in engine
         and "cols = list(final_features)" not in engine),
        ("M2 が arms に入る", "_m2d," in engine),
        ("TabM は残っている", "def compute_tabm_arm" in engine),
        ("savgol は外れたまま", "_savgol_future(_decode_to_full" not in engine),
        ("UPF10 は残っている", "build_upf_sidecar" in engine),
        ("clip_rate が 6本", "for j in range(6)]" in engine),
        ("BLEND_W が差し替わった", repr(BLEND_W) in engine),
        ("BLEND_CUBIC が差し替わった", repr(BLEND_CUBIC) in engine),
        ("★features.json が 441列", len(feats) == 441),
        ("★441 ⊃ 421(集合)", set(e421) <= set(feats)),
        ("★差分は M2 20列", len(set(feats) - set(e421)) == 20 and "m2_base_d" in set(feats) - set(e421)),
        ("末尾10列が UPF10", feats[-10:] == e421[-10:]),
        ("fold モデル5本", len(list(MODELB_DS.glob("model_fold*.txt"))) == 5),
        ("M2_LIB が CONFIG にある", "M2_LIB" in CONFIG_TMPL),
        ("V5NA_ASSET が exp293 を指す", "rogii-exp293-modelb-m2" in CONFIG_TMPL),
        ("build_config が _CFG を返すスタブ", "return _CFG" in engine),
        ("__main__ トレーラを除去", 'if __name__ == "__main__":' not in engine),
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
    print(f"[blend] arms={_F['weights']}\n        w={BLEND_W}\n        cubic={BLEND_CUBIC}  CV={CV:.4f}")


if __name__ == "__main__":
    main()
