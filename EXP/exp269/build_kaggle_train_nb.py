#!/usr/bin/env python3
"""exp269 / STEP A — CNN-SDF を exp262 ModelB の fold で再学習する Kaggle 学習NB を生成する。

ローカル(M5 MPS)は実測 1.34 s/step = 8.6分/epoch → 60ep で 8.6h/fold = **5fold で 43h**。
CLAUDE.md の方針どおり学習は Kaggle GPU で回す。生成物:

    submission_exp269_sdf_refit.ipynb   ← 提出用ではなく **学習用** NB

★パスは冒頭の config セル1つに集約(CLAUDE.md の提出NB運用ルールに準拠)。自動探索は使わない。
"""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parent
OUT = EXP / "train_exp269_sdf_refit.ipynb"
FOLDMAP = EXP / "foldmap_modelb.json"

FOLD_OF = json.loads(FOLDMAP.read_text())["fold_of"]
assert len(FOLD_OF) == 773

CELL_MD = """# exp269 STEP A — CNN-SDF を **exp262 ModelB と同じ fold 分割**で再学習する(学習用NB)

## 目的
exp264 の SDF OOF は wody_wody の **geo-kmeans 分割**で作られており、exp262 ModelB の
`GroupKFold(5, groups=well)` とは **fold の割当が別物**(一致 174/773、偶然なら155)。
粒度はどちらも実質 well 単位で同じなので、**分割を揃えて再学習し 773 CV を測り直す**。

- CV が概ね一致すれば → 「同じ手法なので LB も同程度」と判断してよい(2026-07-23 ユーザ方針)
- 同時に **fold モデル同一性の peer 経路**が構造的に閉じる(full249 と同じ保証が SDF にも入る)
- `fold_k_last.pth` と `fold_k_log.csv` も保存されるので **best-epoch 選択バイアス**も後から外せる

## 🗂️ アタッチが必要な外部データセット

| # | データセット | Kaggle 上の絶対パス | 必須 | 中身 |
|---|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | ✅必須 | `train/` 773井 |
| 2 | rogii-cnn-sdf-v31 | `/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1` | ✅必須 | `code/{config,src}` と `weights/`。**exp265 の提出で使ったものと同一** |

★2 は exp265 で既にアップロード済みのはず。**新規アップロードは不要**。
`weights/` は学習には使わないが、同じデータセットに同梱されているのでそのまま attach でよい。

## 実行設定
- **Accelerator: GPU(T4 x1 で可)** — 必須
- Internet: OFF
- 出力: `/kaggle/working/` に `fold_{k}_best.pth` / `fold_{k}_last.pth` / `fold_{k}_log.csv` /
  `fold_{k}_val_rmse.csv` / `fold_{k}_meta.json`

## ★実行手順(セッションを分けて回す)
1 セッション = 12h 上限なので、`FOLDS` を分けて **2 セッション**で回す:

| セッション | cell1 の `FOLDS` |
|---|---|
| 1本目 | `[0, 1, 2]` |
| 2本目 | `[3, 4]` |

1本目の出力(`fold_{0,1,2}_*`)をデータセット化して2本目に attach する必要は**ない**
(fold は互いに独立。最後にローカルで5本の `fold_k_val_rmse.csv` を束ねて pooled OOF を出す)。

所要の見当: wody 本人の重みのタイムスタンプから **fold0 best 22:15 → fold4 best 03:44 = 5.5h/5fold**。
T4 は本人の GPU より遅いので **2-4h/fold** を見ておく。`TIME_BUDGET_H` が上限手前で安全に打ち切る。
"""

CELL_CONFIG = '''# ── 🗂️ パス設定 & 実行パラメータ(★ここだけ直せば済む) ───────────────────────
import os, sys, json, time
from pathlib import Path

COMP_DIR  = Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction")
SDF_ASSET = Path("/kaggle/input/rogii-cnn-sdf-v31/kaggle_infer_v3.1")
SDF_CODE  = SDF_ASSET / "code"          # ★sys.path はここ(code/src ではない)
OUT_DIR   = Path("/kaggle/working")

# ── 実行パラメータ ────────────────────────────────────────────────────────
FOLDS        = [0, 1, 2]   # ★セッション1本目=[0,1,2] / 2本目=[3,4]
EPOCHS       = 60          # Config.EPOCHS と同じ。変えると wody の recipe から外れる
TIME_BUDGET_H = 10.5       # これを超えそうなら次の fold を始めない(12h 上限の手前で止める)
NUM_WORKERS  = 4           # Kaggle は 4 コア
SPLIT        = "aligned"   # "aligned"=exp262 ModelB の fold / "geo"=wody 本人の分割(再現ゲート)

# ── 存在チェック ──────────────────────────────────────────────────────────
_checks = [
    ("COMP_DIR",        COMP_DIR),
    ("  train/",        COMP_DIR / "train"),
    ("SDF_ASSET",       SDF_ASSET),
    ("  code/config",   SDF_CODE / "config" / "cnn_sdf_config.py"),
    ("  code/src",      SDF_CODE / "src" / "train.py"),
]
_bad = 0
for name, p in _checks:
    ok = Path(p).exists()
    _bad += (not ok)
    print(f"{'OK ' if ok else '⚠ MISSING'}  {name:16s} {p}")
assert _bad == 0, "上のパスを直してから再実行してください"

# ★COMP_DIR は cell3 で Config.TRAIN_DIR/TEST_DIR に**明示代入**する。
#   (アタッチされる本人の config は ROGII_COMP_DIR を見ないので env では効かない)
os.environ["ROGII_COMP_DIR"] = str(COMP_DIR)   # exp264 port 版の config を使う場合の保険
if str(SDF_CODE) not in sys.path:
    sys.path.insert(0, str(SDF_CODE))

import torch
print(f"\\ntorch={torch.__version__}  cuda={torch.cuda.is_available()}  "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")
assert torch.cuda.is_available(), "★Accelerator を GPU にしてください(CPU では終わりません)"
'''

CELL_SPLIT = '''# ── fold 分割: exp262 ModelB の GroupKFold(5, groups=well) を注入する ─────────
# 出所: GroupKFold(5).split(np.arange(n), groups=Xy.parquet["well"])(行数で均衡=155/155/154/155/154)
# ★wody のコードは一切変更しない。src.train.list_well_cv_splits を monkeypatch するだけ。
import numpy as np
from config.cnn_sdf_config import Config
import src.train as T
from src.dataset import list_well_cv_splits as _geo_splits

# ★★アタッチされる本人の cnn_sdf_config.py は ROGII_COMP_DIR を見ない
#   (その env 対応は EXP/exp264/port/ 側のローカル移植パッチにしか無い)。
#   built-in の候補リスト頼みにすると cell1 の COMP_DIR が効かないので、**明示上書きする**。
Config.TRAIN_DIR = COMP_DIR / "train"
Config.TEST_DIR  = COMP_DIR / "test"
Config.NUM_WORKERS = NUM_WORKERS
print(f"Config.TRAIN_DIR = {Config.TRAIN_DIR}  (exists={Path(Config.TRAIN_DIR).is_dir()})")
assert Path(Config.TRAIN_DIR).is_dir(), "COMP_DIR が違います(cell1 を直してください)"

FOLD_OF = json.loads(FOLD_OF_JSON)
assert len(FOLD_OF) == 773, len(FOLD_OF)

train_dir  = Path(Config.TRAIN_DIR)
well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
assert len(well_files) == 773, f"expected 773 wells, got {len(well_files)}"

wids = [f.name.split("__")[0] for f in well_files]
missing = [w for w in wids if w not in FOLD_OF]
assert not missing, f"{len(missing)} wells missing from fold map: {missing[:3]}"

folds = np.array([FOLD_OF[w] for w in wids], dtype=np.int64)
idx   = np.arange(len(well_files))
aligned = [(idx[folds != k], idx[folds == k]) for k in range(5)]
assert sorted(np.concatenate([va for _, va in aligned])) == list(idx), "val が分割になっていない"

SPLITS = aligned if SPLIT == "aligned" else _geo_splits(well_files, train_dir=train_dir)
T.list_well_cv_splits = lambda wf, **kw: SPLITS     # ★注入

print(f"split={SPLIT}")
for k, (tr, va) in enumerate(SPLITS):
    print(f"  fold {k}: train {len(tr):3d}  val {len(va):3d}")
_agree = sum(len(set(aligned[k][1]) & set(_geo_splits(well_files, train_dir=train_dir)[k][1]))
             for k in range(5))
print(f"exp264(geo) と同一 fold の井: {_agree}/773  (偶然なら ~155)")
'''

CELL_TRAIN = '''# ── 学習(fold ごとに逐次。TIME_BUDGET_H を超えそうなら次を始めない) ──────────
OUT_DIR.mkdir(parents=True, exist_ok=True)
t_start = time.time()
done, skipped = [], []

for fold in FOLDS:
    used_h = (time.time() - t_start) / 3600
    if done:
        est_h = used_h / len(done)          # 直近の実測から次の fold の所要を推定
        if used_h + est_h > TIME_BUDGET_H:
            print(f"\\n⏹ fold {fold} は時間予算超過の見込み "
                  f"(使用 {used_h:.2f}h + 推定 {est_h:.2f}h > {TIME_BUDGET_H}h) → skip")
            skipped.append(fold)
            continue
    tr, va = SPLITS[fold]
    print(f"\\n{'='*70}\\n[fold {fold}] train {len(tr)} / val {len(va)}  epochs={EPOCHS}\\n{'='*70}",
          flush=True)
    t0 = time.time()
    T.run_training(output_dir=OUT_DIR, fold=fold, epochs=EPOCHS)
    el = (time.time() - t0) / 3600
    (OUT_DIR / f"fold_{fold}_meta.json").write_text(json.dumps({
        "exp": "exp269", "step": "A", "split": SPLIT, "fold": fold,
        "n_train_wells": int(len(tr)), "n_val_wells": int(len(va)),
        "epochs": EPOCHS, "elapsed_h": round(el, 3),
        "device": torch.cuda.get_device_name(0), "seed": int(Config.SEED),
        "torch": torch.__version__,
    }, indent=1))
    done.append(fold)
    print(f"[fold {fold}] done in {el:.2f} h  (累計 {(time.time()-t_start)/3600:.2f} h)", flush=True)

print(f"\\n完了 folds={done}  skip={skipped}  総計 {(time.time()-t_start)/3600:.2f} h")
if skipped:
    print(f"★次のセッションで cell1 の FOLDS = {skipped} にして再実行してください")
'''

CELL_SUMMARY = '''# ── このセッションで回った fold の要約(pooled OOF はローカルで5本揃えてから) ──
import pandas as pd
rows = []
for k in range(5):
    p = OUT_DIR / f"fold_{k}_val_rmse.csv"
    if not p.exists():
        continue
    d = pd.read_csv(p)
    n = d["n_future_pts"].sum()
    rows.append({
        "fold": k, "n_val_wells": len(d), "n_points": int(n),
        "argmin":  float(np.sqrt(d["se_argmin"].sum()  / n)),
        "viterbi": float(np.sqrt(d["se_viterbi"].sum() / n)),
    })
if rows:
    s = pd.DataFrame(rows)
    # 参考: wody の重み(geo-kmeans 分割)で exp264 が実測した fold 別 pooled argmin
    s["wody_geo_ref"] = s["fold"].map({0: 8.53, 1: 7.51, 2: 7.20, 3: 9.06, 4: 7.97})
    print(s.to_string(index=False))
    n = s["n_points"].sum()
    print(f"\\nこのセッション分の pooled argmin = "
          f"{float(np.sqrt((s['argmin']**2 * s['n_points']).sum() / n)):.4f} ft "
          f"({s['n_val_wells'].sum()} 井)")
    print("★5 fold 揃ったら 773井 pooled を出す。参照値 = wody(geo) の 8.0830")
else:
    print("結果ファイルがありません")
print("\\n出力ファイル:")
for p in sorted(OUT_DIR.glob("fold_*")):
    print(f"  {p.name}  {p.stat().st_size/1e6:.1f} MB")
'''


def cell(src: str, kind: str = "code") -> dict:
    lines = src.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": lines}


def build() -> Path:
    foldmap_cell = "# fold マップ(exp262 ModelB の GroupKFold(5, groups=well) 割当、773井)\n" \
                   f"FOLD_OF_JSON = {json.dumps(json.dumps(FOLD_OF, separators=(',', ':')))}\n" \
                   "print('fold map entries:', len(json.loads(FOLD_OF_JSON)))\n"
    nb = {
        "cells": [
            cell(CELL_MD, "markdown"),
            cell(CELL_CONFIG),
            cell(foldmap_cell),
            cell(CELL_SPLIT),
            cell(CELL_TRAIN),
            cell(CELL_SUMMARY),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    return OUT


def self_check(path: Path) -> bool:
    nb = json.loads(path.read_text())
    ok = True

    def chk(name, cond):
        nonlocal ok
        print(f"[self-check] {'OK  ' if cond else 'FAIL'} {name}")
        ok = ok and bool(cond)

    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    chk("cells == 6", len(nb["cells"]) == 6)
    chk("accelerator GPU", nb["metadata"].get("accelerator") == "GPU")
    chk("fold map 773 entries", len(FOLD_OF) == 773)
    chk("FOLD_OF_JSON は split セルより前", src.index("FOLD_OF_JSON =") < src.index("FOLD_OF = json.loads"))
    chk("★Config.TRAIN_DIR を COMP_DIR で明示上書き", "Config.TRAIN_DIR = COMP_DIR" in src)
    chk("TRAIN_DIR の存在 assert", "COMP_DIR が違います" in src)
    chk("sys.path は SDF_CODE(code/)", "sys.path.insert(0, str(SDF_CODE))" in src)
    chk("GPU assert あり", "assert torch.cuda.is_available()" in src)
    chk("monkeypatch あり", "T.list_well_cv_splits = lambda" in src)
    chk("773井 assert あり", "len(well_files) == 773" in src)
    chk("val が分割である assert", "val が分割になっていない" in src)
    chk("時間予算ガードあり", "TIME_BUDGET_H" in src)
    chk("自動探索(glob フォールバック)を使っていない",
        "rglob" not in src and "_find_comp" not in src)
    # 文字列変数を / 演算子で使っていないか(CLAUDE.md の型ミス罠)
    chk("パスは Path 型", 'COMP_DIR  = Path(' in src and 'SDF_ASSET = Path(' in src)
    return ok


if __name__ == "__main__":
    p = build()
    print(f"wrote {p}  ({p.stat().st_size/1024:.1f} KB)")
    raise SystemExit(0 if self_check(p) else 1)
