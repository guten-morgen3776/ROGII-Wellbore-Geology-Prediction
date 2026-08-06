#!/usr/bin/env python3
"""exp289 — Kaggle で UPF の 4ファミリ path を生成する notebook を組み立てる.

方針(2026-07-31 ユーザ指示: 「kaggle 上でやる。とりあえず特徴量だけ生成して学習はローカル」):
  Kaggle GPU  … 重い PF(4ファミリ × 5 outer × 773井)だけを回し、生 path を .npy で出す
  ローカル    … その path から UPF10 列を組み立てて ModelB を学習する

Kaggle 側に持って行かないもの:
  - upf_level_vs_full249_base の base_pred(= 我々の exp270 full249_geo OOF)
  - upf_level_vs_pf_ancc の pf_ancc_d(= v5na の既存列)
  → 10列のうち 8列は path だけで作れる。残り2列は井ごとの平均を引くだけなのでローカルで足す。

生成: EXP/exp289/kaggle/build_upf_paths_kaggle.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

E = Path(__file__).resolve().parent
OUT = E / "build_upf_paths_kaggle.ipynb"


HEADER_MD = r"""# exp289 — UPF 4ファミリ path 生成(strict geo5, outer fold 除外)

yiyu `ROGII_FG2_NUPF_A2_334_REPRO_PACKAGE_20260731` の UPF を、
**outer fold を structural donor cloud から完全に除外**して 5 本作る。

出力するのは **4ファミリの生 path** だけ。UPF10 の 10列組み立てはローカルで行う
(`upf_level_vs_full249_base` と `upf_level_vs_pf_ancc` がローカル資産を要求するため)。

---

## 🗂️ アタッチが必要なデータセット

| # | データセット | Kaggle 上の絶対パス | 必須 |
|---|---|---|---|
| 1 | コンペデータ | `/kaggle/input/competitions/rogii-wellbore-geology-prediction` | **必須** |
| 2 | UPF コード + fold map<br>(`EXP/exp289/kaggle/upload/` をそのままアップロード) | `/kaggle/input/rogii-upf-code-geo5` | **必須** |

データセット2の中身(`EXP/exp289/kaggle/upload/` = yiyu パッケージの `code/upf_fg2_deploy/` 一式 + fold map):

```
cv_runner.py  pf_torch_motion_prior_exact.py  upf_online_legacy.py
err_diag.py   pf_exact_legacy.py  upf_torch_deploy.py  fg2_nupf_deploy.py
*.json        geo_kmeans_5fold.csv        ← SHA256 ac4351ce…64da
```

## ⚙️ 実行設定

| 項目 | 値 |
|---|---|
| **Accelerator** | ★**GPU T4 x2 または L4**。**P100 は不可** |
| Internet | 不要(off でよい) |
| 想定実行時間 | GPU で **約 12〜20分** / CPU に落ちると **6〜7時間** |
| 出力 | `/kaggle/working/upf_family_paths_outer{0..4}.npy` 各 60.5MB(計 303MB)+ `META.json` |

★**P100 が不可な理由**: `pf_torch_motion_prior_exact.py` の device 判定が
`torch.cuda.get_device_capability(0) >= (7, 0)` なので、P100(6.0)だと**黙って CPU に落ちる**。
セル3の `REQUIRE_CUDA` がそれを検出して止める。
"""

CONFIG_CELL = r'''# ============================================================
# 🗂️ パス設定 — ★変更が要るのはこのセルだけ
# ============================================================
import os
from pathlib import Path

COMP_DIR = "/kaggle/input/competitions/rogii-wellbore-geology-prediction"
CODE_DIR = "/kaggle/input/rogii-upf-code-geo5"          # ← アップロードしたデータセット名に合わせる
FOLD_CSV = f"{CODE_DIR}/geo_kmeans_5fold.csv"
OUT_DIR  = "/kaggle/working"

OUTERS       = [0, 1, 2, 3, 4]   # 分割実行したいときはここを [0,1] などにする
REQUIRE_CUDA = True              # ★False にすると CPU でも走る(6〜7時間コース)
CHUNK        = 128               # pf_by_scale_for_wells の chunk(GPU なら大きい方が有利)

EXPECTED_FOLD_SHA = "ac4351cedb0f0a70edabf95308aafc73770c1190ca4d3e68c618f6b4600d64da"

for name, p in [("COMP_DIR", COMP_DIR), ("CODE_DIR", CODE_DIR), ("FOLD_CSV", FOLD_CSV)]:
    print(f"{'OK ' if os.path.exists(p) else '⚠ MISSING':<10} {name:9s} {p}")
for sub in ["train", "test"]:
    p = os.path.join(COMP_DIR, sub)
    print(f"{'OK ' if os.path.isdir(p) else '⚠ MISSING':<10} {'COMP/'+sub:9s} {p}")
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
'''

IMPORT_CELL = r'''# ============================================================
# import + デバイス確認
# ============================================================
import hashlib, json, sys, time
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

# cv_runner._find_root は train/ と test/ を持つディレクトリを探す
os.environ["ROGII_ROOT"] = COMP_DIR
os.environ["DATA_DIR"] = COMP_DIR
sys.path.insert(0, CODE_DIR)

import cv_runner
import pf_torch_motion_prior_exact as motion
from cv_runner import WellStore
from upf_online_legacy import _cluster_modes   # noqa: F401  (ローカル組み立てと定義を揃える用)

cv_runner.DATA_ROOT = Path(COMP_DIR)

print("torch", torch.__version__, "| cuda avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
print("★ motion.DEV =", motion.DEV, "| SUBW =", motion.SUBW, "| KQ =", motion.KQ)

if REQUIRE_CUDA and motion.DEV != "cuda":
    raise RuntimeError(
        f"motion.DEV={motion.DEV} — GPU が使われていない。\n"
        "Accelerator を T4 x2 / L4 に変更するか(P100 は capability 6.0 なので不可)、\n"
        "CPU で 6〜7時間かけてよいなら設定セルの REQUIRE_CUDA を False にすること。"
    )

sha = hashlib.sha256(Path(FOLD_CSV).read_bytes()).hexdigest()
assert sha == EXPECTED_FOLD_SHA, f"fold map SHA 不一致: {sha}"
print("fold map SHA OK:", sha[:16], "…")
'''

CORE_CELL = r'''# ============================================================
# 中核 — strict cloud(outer fold 除外)と 4ファミリ実行
#   出典: yiyu build_upf10_strict_geo5_20260729.py の build_strict_cloud / family_sources
#   ★1行も意味を変えていない。パスと chunk だけ設定セル参照にした。
# ============================================================
FAMILIES = (
    ("struct_hybrid_revert",                                16, 120, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs055_revert",                     32, 300, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs060_rate075_revert",             16, 120, "pf_scale_8", 1.0 / 3.0),
    ("struct_hybrid_softobs060_rate075_starttight_revert",  16, 120, "pf_scale_8", 1.0 / 3.0),
)
PRIORS = np.asarray([f[4] for f in FAMILIES], dtype=np.float64)
PRIORS = PRIORS / PRIORS.sum()


def build_strict_cloud(allowed_wells):
    """allowed_wells だけを donor にした structural cloud を作る."""
    rows = {name: [] for name in motion.FORMATION_COLS}
    well_rows = {name: [] for name in motion.FORMATION_COLS}
    for wid in sorted(allowed_wells):
        frame = pd.read_csv(Path(COMP_DIR) / "train" / f"{wid}__horizontal_well.csv",
                            usecols=["X", "Y", *motion.FORMATION_COLS])
        take = np.linspace(0, len(frame) - 1, min(motion.SUBW, len(frame))).astype(int)
        xy = frame[["X", "Y"]].to_numpy(np.float64)[take]
        for formation in motion.FORMATION_COLS:
            surface = frame[formation].interpolate(limit_direction="both").to_numpy(np.float64)
            block = np.column_stack([xy, surface[take]])
            valid = np.isfinite(block).all(axis=1)
            if valid.any():
                rows[formation].append(block[valid])
                well_rows[formation].append(np.full(int(valid.sum()), wid, dtype="U16"))
    cloud = {}
    for formation in motion.FORMATION_COLS:
        values = np.vstack(rows[formation]).astype(np.float64)
        cloud[formation] = {
            "xy": values[:, :2],
            "s": values[:, 2],
            "well": np.concatenate(well_rows[formation]).astype(str),
            "tree": cKDTree(values[:, :2]),
        }
    return cloud


def family_sources(store, wells):
    """4ファミリを回して (4, N_rows) の生 path を返す。行順 = 井ID昇順 × PS以降."""
    all_rows = []
    for variant, seeds, particles, column, _prior in FAMILIES:
        t0 = time.time()
        packs = [motion.pack_well(w, store, variant) for w in wells]
        bad = [w.well_id for w, p in zip(wells, packs) if p is None]
        if bad:
            raise RuntimeError(f"{variant}: pack 失敗 {bad[:5]}")
        outputs = motion.pf_by_scale_for_wells(packs, seeds, particles, chunk=CHUNK)
        rows = [(o[column][w.ps_idx:].astype(np.float64) - float(w.last_known)).astype(np.float32)
                for w, o in zip(wells, outputs)]
        all_rows.append(np.concatenate(rows).astype(np.float32))
        print(f"  [{variant:52s}] seeds={seeds:2d} particles={particles:3d} "
              f"rows={sum(map(len, rows))} {time.time()-t0:6.1f}s", flush=True)
    return np.vstack(all_rows).astype(np.float32)


fold_map = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
FOLD_OF = dict(zip(fold_map.well_id.astype(str), fold_map.fold.astype(int)))
store = WellStore(Path(COMP_DIR))
WELLS = [store.wells[w] for w in store.ids()]
N_ROWS = sum(len(w.md) - w.ps_idx for w in WELLS)
print(f"wells={len(WELLS)}  eval_rows={N_ROWS}   (期待 773 / 3,783,989)")
assert len(WELLS) == 773 and N_ROWS == 3783989, "行数か井数が canonical と違う"
'''

RUN_CELL = r'''# ============================================================
# 5 outer 実行 — outer ごとに即保存(途中で落ちても失ったぶんだけで済む)
# ============================================================
meta = {"protocol": "strict: complete outer geo5 fold excluded from structural donor cloud",
        "fold_sha256": EXPECTED_FOLD_SHA, "rows": int(N_ROWS), "wells": len(WELLS),
        "families": [f[0] for f in FAMILIES], "priors": PRIORS.tolist(),
        "row_order": "well_id 昇順 × 各井 ps_idx..end(= 我々の canonical 行順)",
        "device": motion.DEV, "chunk": CHUNK, "outers": []}

for outer in OUTERS:
    t0 = time.time()
    allowed = {w for w, f in FOLD_OF.items() if f != outer}
    held = {w for w, f in FOLD_OF.items() if f == outer}
    assert len(allowed) + len(held) == 773 and not (allowed & held)

    motion._STRUCT_CLOUD = build_strict_cloud(allowed)
    donors = set()
    for formation in motion.FORMATION_COLS:
        donors.update(np.asarray(motion._STRUCT_CLOUD[formation]["well"]).astype(str))
    assert donors == allowed and not (donors & held), "held fold が donor cloud に混入している"
    print(f"[outer {outer}] cloud donors={len(donors)} held={len(held)} "
          f"held_donor_overlap=0  ({time.time()-t0:.1f}s)", flush=True)

    src = family_sources(store, WELLS)
    assert src.shape == (4, N_ROWS), src.shape
    assert np.isfinite(src).all(), "非有限値が出た"

    path = f"{OUT_DIR}/upf_family_paths_outer{outer}.npy"
    np.save(path, src)
    rec = {"outer": outer, "path": path, "shape": list(src.shape),
           "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
           "allowed_donor_wells": len(allowed), "held_wells": len(held),
           "held_donor_overlap": 0, "elapsed_s": time.time() - t0}
    meta["outers"].append(rec)
    print(f"[outer {outer}] saved {path}  {time.time()-t0:.1f}s\n", flush=True)

Path(f"{OUT_DIR}/META.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps({k: v for k, v in meta.items() if k != "outers"}, indent=2))
'''

VERIFY_CELL = r'''# ============================================================
# 検証 — outer 間で本当に値が変わっているか / 想定レンジか
# ============================================================
import itertools
arrs = {o: np.load(f"{OUT_DIR}/upf_family_paths_outer{o}.npy", mmap_mode="r") for o in OUTERS}
for o, a in arrs.items():
    x = np.asarray(a[:, ::997], dtype=np.float64)   # 間引いて統計
    print(f"outer{o}: mean={x.mean():+8.3f} std={x.std():7.3f} "
          f"p1={np.percentile(x,1):+8.2f} p99={np.percentile(x,99):+8.2f}")
for a_, b_ in itertools.combinations(OUTERS, 2):
    d = np.asarray(arrs[a_][:, ::997], np.float64) - np.asarray(arrs[b_][:, ::997], np.float64)
    print(f"outer{a_} vs outer{b_}: RMS diff = {np.sqrt((d**2).mean()):.4f}  "
          f"max|Δ| = {np.abs(d).max():.3f}")
print("\n★ outer 間で差が出ていれば fold 除外が効いている(全部 0 なら cloud 除外が無効)")
print("★ ダウンロードするもの: upf_family_paths_outer{0..4}.npy と META.json")
'''


def nb() -> dict:
    def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}
    def code(src): return {"cell_type": "code", "execution_count": None, "metadata": {},
                           "outputs": [], "source": src.rstrip("\n").splitlines(True)}
    return {
        "cells": [md(HEADER_MD), code(CONFIG_CELL), code(IMPORT_CELL),
                  code(CORE_CELL), code(RUN_CELL), code(VERIFY_CELL)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(nb(), ensure_ascii=False, indent=1) + "\n")
    print(f"[write] {OUT}")
