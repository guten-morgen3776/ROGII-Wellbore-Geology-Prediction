#!/usr/bin/env python3
"""exp269 / STEP A — CNN-SDF(GeoSteerNet v3.1) を **exp262 ModelB と同じ fold 分割**で再学習する。

目的(ユーザ指示 2026-07-23):
  現状 exp264 の SDF OOF は wody_wody の geo-kmeans 分割で作られており、exp262 ModelB の
  `GroupKFold(5, groups=well)` とは **fold の割当が別物**(一致 174/773、偶然なら155)。
  粒度はどちらも実質 well 単位で同じなので、**分割を揃えて再学習し 773 CV を測り直す**。
  CV が概ね一致すれば「同じ手法なので LB も同程度」と判断してよい、という方針。

これで閉じるもの:
  ★ fold map 不一致による「fold モデル同一性」peer 経路。揃えると ModelB fold k の val 井は
    fold k の SDF モデルで採点され、その SDF モデルは ModelB の学習井を1本も採点していない
    = full249 が持つのと同じ構造的保証が SDF にも入る。

★本スクリプトは wody_wody のコードを**一切変更しない**。`list_well_cv_splits` を
  driver 側で monkeypatch するだけ(port/src の sha256 一致を維持)。

------------------------------------------------------------------------------
使い方
------------------------------------------------------------------------------
  # 配線スモーク(40井・2epoch。スコアは無意味)
  python3 train_sdf_foldaligned.py --fold 0 --smoke

  # 本走(1 fold ずつ。Kaggle は 1 セッションで 2-3 fold が現実的)
  python3 train_sdf_foldaligned.py --fold 0
  ...
  python3 train_sdf_foldaligned.py --fold 4

  # ★再現ゲート: wody 本人の geo-kmeans 分割で fold0 を回し、彼の実測 8.53 と突き合わせる
  python3 train_sdf_foldaligned.py --fold 0 --split geo

  # 5 fold 揃ったら OOF を集計
  python3 train_sdf_foldaligned.py --collect

------------------------------------------------------------------------------
出力(--out-dir、既定 artifacts/sdf_refit_<split>/)
------------------------------------------------------------------------------
  fold_{k}_best.pth      … val argmin RMSE 最良 epoch(= wody と同じ選択規則)
  fold_{k}_last.pth      … 最終 epoch  ← ★best-epoch 選択バイアス無しの版
  fold_{k}_log.csv       … epoch ごとの val loss / argmin / viterbi ← 終盤20ep平均が取れる
  fold_{k}_val_rmse.csv  … 井別 se_argmin / se_viterbi / n_future_pts
  cv_scores.csv          … --collect が書く pooled OOF

★fold_{k}_last.pth と fold_{k}_log.csv は既存コードが元から保存する。追加コストゼロで
  [[best-over-epochs-is-selection-bias-on-noisy-curves]] の留保も同時に潰せる。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parents[1]
os.environ.setdefault("ROGII_COMP_DIR", str(REPO / "input"))
# wody のコードは exp264/port/ の複製をそのまま使う(パッチ2箇所のみの版)
sys.path.insert(0, str(REPO / "EXP" / "exp264" / "port"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FOLDMAP = EXP_DIR / "foldmap_modelb.json"
N_FOLDS = 5
N_WELLS = 773

# exp264 が wody の重みで実測した fold 別 pooled RMSE(argmin)。--split geo の再現ゲート用。
WODY_FOLD_RMSE_ARGMIN = {0: 8.53, 1: 7.51, 2: 7.20, 3: 9.06, 4: 7.97}
WODY_OOF_ARGMIN = 8.0830


# ---------------------------------------------------------------- fold 分割


def load_modelb_fold_map() -> dict[str, int]:
    """exp262 ModelB の GroupKFold(5, groups=well) 割当。

    出所: `GroupKFold(5).split(np.arange(n), groups=Xy.parquet['well'])`。
    行数で均衡させるため井数は 155/155/154/155/154 になる(決定論的)。
    """
    d = json.loads(FOLDMAP.read_text())["fold_of"]
    assert len(d) == N_WELLS, f"fold map has {len(d)} wells, expected {N_WELLS}"
    cnt = np.bincount(list(d.values()), minlength=N_FOLDS)
    assert cnt.sum() == N_WELLS and (cnt > 0).all(), f"bad fold sizes {cnt}"
    return d


def aligned_splits(well_files: list[Path]) -> list[tuple[np.ndarray, np.ndarray]]:
    """well_files(= sorted(glob) 順)のインデックス空間に fold マップを載せ替える。"""
    fold_of = load_modelb_fold_map()
    wids = [f.name.split("__")[0] for f in well_files]
    missing = [w for w in wids if w not in fold_of]
    assert not missing, f"{len(missing)} wells missing from fold map, e.g. {missing[:3]}"
    folds = np.array([fold_of[w] for w in wids], dtype=np.int64)
    idx = np.arange(len(well_files))
    splits = [(idx[folds != k], idx[folds == k]) for k in range(N_FOLDS)]
    for k, (tr, va) in enumerate(splits):
        assert len(tr) + len(va) == len(well_files)
        assert not (set(tr) & set(va)), f"fold {k}: train/val overlap"
    assert sorted(np.concatenate([va for _, va in splits])) == list(idx), \
        "val sets do not partition the wells"
    return splits


def geo_splits(well_files: list[Path], train_dir: Path):
    """wody 本人の geo-kmeans 分割(再現ゲート用)。"""
    from src.dataset import list_well_cv_splits as _orig
    return _orig(well_files, train_dir=train_dir)


# ---------------------------------------------------------------- 学習


def run_fold(fold: int, split: str, out_dir: Path, epochs: int, wells: int | None) -> None:
    import torch
    from config.cnn_sdf_config import Config
    import src.train as T

    train_dir = Path(Config.TRAIN_DIR)
    well_files = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
    assert well_files, f"no wells under {train_dir}"

    if wells:  # スモーク: 先頭 N 井だけ。fold マップの部分集合を使う
        well_files = well_files[:wells]
        print(f"[smoke] wells={len(well_files)}  ★スコアは無意味(配線確認のみ)", flush=True)

    if split == "aligned":
        splits = aligned_splits(well_files) if not wells else _subset_splits(well_files)
    elif split == "geo":
        splits = geo_splits(well_files, train_dir)
    else:
        raise ValueError(split)

    # ★monkeypatch: src.train は import 時に list_well_cv_splits を自分の名前空間へ束縛する
    T.list_well_cv_splits = lambda wf, **kw: splits

    tr, va = splits[fold]
    print(f"[split={split}] fold {fold}: train {len(tr)} / val {len(va)} wells", flush=True)
    print(f"[cfg] device={Config.DEVICE} seed={Config.SEED} epochs={epochs} "
          f"batch={Config.BATCH_SIZE} aug={Config.GR_NOISE_AUG}(x{1+Config.GR_NOISE_N_SYNTH}) "
          f"patience={Config.EARLY_STOP_PATIENCE}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    T.run_training(output_dir=out_dir, fold=fold, epochs=epochs)
    el = time.time() - t0
    print(f"\n[done] fold {fold} in {el/3600:.2f} h", flush=True)

    (out_dir / f"fold_{fold}_meta.json").write_text(json.dumps({
        "exp": "exp269", "step": "A", "split": split, "fold": fold,
        "n_train_wells": int(len(tr)), "n_val_wells": int(len(va)),
        "epochs": epochs, "smoke_wells": wells, "elapsed_h": round(el / 3600, 3),
        "device": str(Config.DEVICE), "seed": int(Config.SEED),
        "torch": __import__("torch").__version__,
    }, indent=1))


def _subset_splits(well_files):
    """スモーク用: 先頭 N 井を 5 分割(fold マップは使わない)。"""
    idx = np.arange(len(well_files))
    return [(idx[idx % N_FOLDS != k], idx[idx % N_FOLDS == k]) for k in range(N_FOLDS)]


# ---------------------------------------------------------------- 集計


def collect(out_dir: Path, split: str) -> None:
    """5 fold 分の井別 RMSE を束ねて pooled OOF を出し、wody の値と突き合わせる。"""
    parts = []
    for k in range(N_FOLDS):
        p = out_dir / f"fold_{k}_val_rmse.csv"
        if not p.exists():
            print(f"⚠ missing {p.name} — fold {k} は未完走", flush=True)
            continue
        d = pd.read_csv(p)
        d["fold"] = k
        parts.append(d)
    if not parts:
        raise SystemExit("no fold results found")
    cv = pd.concat(parts, ignore_index=True)

    def pooled(se_col: str) -> float:
        return float(np.sqrt(cv[se_col].sum() / cv["n_future_pts"].sum()))

    rows = []
    print(f"\n{'='*64}\nsplit={split}  wells={len(cv)}  points={int(cv['n_future_pts'].sum()):,}")
    print(f"{'fold':>5} {'n_val':>6} {'argmin':>9} {'viterbi':>9}   {'wody(argmin)':>13}")
    for k in range(N_FOLDS):
        s = cv[cv["fold"] == k]
        if not len(s):
            continue
        a = float(np.sqrt(s["se_argmin"].sum() / s["n_future_pts"].sum()))
        v = float(np.sqrt(s["se_viterbi"].sum() / s["n_future_pts"].sum()))
        ref = WODY_FOLD_RMSE_ARGMIN[k] if split == "geo" else None
        print(f"{k:>5} {len(s):>6} {a:>9.4f} {v:>9.4f}   "
              f"{('%.2f' % ref) if ref else '—':>13}")
        rows.append({"fold": k, "n_val": len(s), "argmin": a, "viterbi": v, "wody_ref": ref})

    oof_a, oof_v = pooled("se_argmin"), pooled("se_viterbi")
    print(f"\n★ pooled OOF  argmin = {oof_a:.4f} ft   viterbi = {oof_v:.4f} ft")
    print(f"  wody(geo-kmeans, best ckpt) argmin = {WODY_OOF_ARGMIN:.4f} ft "
          f"→ Δ = {oof_a - WODY_OOF_ARGMIN:+.4f}")
    print("  ★判定: |Δ| が小さければ『同じ手法なので LB も同程度』と読んでよい(ユーザ方針)")

    cv.to_csv(out_dir / "cv_per_well_rmse.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "per_fold.csv", index=False)
    (out_dir / "cv_scores.json").write_text(json.dumps({
        "split": split, "n_wells": int(len(cv)), "n_points": int(cv["n_future_pts"].sum()),
        "oof_argmin": oof_a, "oof_viterbi": oof_v,
        "wody_oof_argmin": WODY_OOF_ARGMIN, "delta_vs_wody": oof_a - WODY_OOF_ARGMIN,
    }, indent=1))
    print(f"\n  → {out_dir/'cv_scores.json'}")
    if len(cv) != N_WELLS and not (out_dir / "SMOKE").exists():
        print(f"⚠ 井数が {len(cv)} で 773 でない。fold が揃っていない可能性", flush=True)


# ---------------------------------------------------------------- CLI


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="exp269 STEP A: CNN-SDF を ModelB fold で再学習")
    p.add_argument("--fold", type=int, default=None, help="学習する fold (0-4)")
    p.add_argument("--split", choices=["aligned", "geo"], default="aligned",
                   help="aligned=exp262 ModelB の GroupKFold / geo=wody 本人の分割(再現ゲート)")
    p.add_argument("--epochs", type=int, default=None, help="既定 Config.EPOCHS(60)")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--smoke", action="store_true", help="40井 × 2epoch の配線確認")
    p.add_argument("--wells", type=int, default=None)
    p.add_argument("--collect", action="store_true", help="5 fold を集計して pooled OOF を出す")
    p.add_argument("--check-map", action="store_true", help="fold マップの健全性だけ確認して終了")
    a = p.parse_args(argv)

    from config.cnn_sdf_config import Config
    out_dir = a.out_dir or (EXP_DIR / "artifacts" / f"sdf_refit_{a.split}")

    if a.check_map:
        train_dir = Path(Config.TRAIN_DIR)
        wf = sorted(train_dir.glob(f"*{Config.HORIZONTAL_SUFFIX}"))
        sp = aligned_splits(wf)
        print(f"wells={len(wf)}")
        for k, (tr, va) in enumerate(sp):
            print(f"  fold {k}: train {len(tr)}  val {len(va)}")
        g = geo_splits(wf, train_dir)
        agree = sum(len(set(sp[k][1]) & set(g[k][1])) for k in range(N_FOLDS))
        print(f"exp264(geo) と同一 fold の井: {agree}/{len(wf)}  (偶然なら ~{len(wf)//5})")
        return 0

    if a.collect:
        collect(out_dir, a.split)
        return 0

    if a.fold is None:
        p.error("--fold か --collect か --check-map が必要")

    epochs = a.epochs if a.epochs is not None else (2 if a.smoke else Config.EPOCHS)
    wells = a.wells if a.wells is not None else (40 if a.smoke else None)
    if a.smoke:
        out_dir = out_dir.with_name(out_dir.name + "_smoke")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "SMOKE").write_text("scores are meaningless\n")
    run_fold(a.fold, a.split, out_dir, epochs, wells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
