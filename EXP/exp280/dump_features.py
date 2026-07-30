#!/usr/bin/env python3
"""exp280 STEP1 — geo_v5na と**同一の411特徴**を組み立てて memmap にダンプする。

exp276/train_modelb.py の build_matrix() をそのまま再利用するので、AutoGluon に渡す特徴は
geo_v5na(773 honest OOF 6.7735)と **bit 単位で同じもの**になる。以後 AutoGluon 側は
このダンプを読むだけ(毎 fold で再組立しない = メモリ/時間の節約)。

出力(EXP/exp280/artifacts/):
  X.f32.memmap   (nrow x 411, float32, C order)
  meta.json      {feats: [...], nrow, ncol}
  y.npy          target(drift, float32)
  well.npy       行ごとの well_id(str)
  fold.npy       行ごとの geo fold(0..4, int8)  ← EXP/exp276/foldmap_geo.json 由来

使い方:
  EXP/exp280/.venv/bin/python EXP/exp280/dump_features.py
※ build_matrix は exp276 の資産(anchors/sidecars)を読むので exp276 の STEP1 完了が前提。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP276 = REPO / "EXP" / "exp276"
OUT = HERE / "artifacts"

# geo_v5na と同一の列セットを作る引数(exp276 STEP2c と同じ)
ARGV = ["--features", "v5na", "--expect-cols", "411",
        "--foldmap-geo", str(EXP276 / "foldmap_geo.json")]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(EXP276))
    import train_modelb as tm  # noqa: E402

    a = tm.parse_args(ARGV)
    print(f"[cfg] features={a.features} expect_cols={a.expect_cols}", flush=True)

    work, feats, meta = tm.build_matrix(a)
    n, k = len(work), len(feats)
    print(f"[matrix] rows={n:,} feats={k}", flush=True)
    assert k == 411, f"411列のはずが {k}(geo_v5na と不一致)"

    y = work["target"].to_numpy(np.float32)
    well = work["well"].astype(str).to_numpy()

    # geo fold(exp276 と同一の分割)を行ごとに付ける
    fold_of = json.loads((EXP276 / "foldmap_geo.json").read_text())["fold_of"]
    missing = sorted({w for w in well if w not in fold_of})
    assert not missing, f"geo fold が引けない well: {missing[:5]}"
    fold = np.fromiter((fold_of[w] for w in well), dtype=np.int8, count=n)

    # ★集計ハーネスの検算: persistence(drift=0)の pooled RMSE == 15.9099
    per = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    print(f"[gate] persistence pooled RMSE = {per:.4f} (期待 15.9099)", flush=True)
    assert abs(per - 15.9099) < 1e-3, f"集計が壊れている: persistence={per}"

    sizes = {int(f): int((fold == f).sum()) for f in range(5)}
    print(f"[gate] 行別 fold 分布 = {sizes}  wells={len(set(well))}", flush=True)
    assert len(set(well)) == 773 and sum(sizes.values()) == n

    # memmap へ行チャンクで転送(列ごとに書くと飛び飛びで遅い)
    mm = np.memmap(OUT / "X.f32.memmap", dtype=np.float32, mode="w+", shape=(n, k), order="C")
    cols = [work[c].to_numpy(np.float32, copy=False) for c in feats]
    nbad = 0
    CH = 262_144
    for s in range(0, n, CH):
        e = min(s + CH, n)
        blk = np.empty((e - s, k), np.float32)
        for j, cv in enumerate(cols):
            blk[:, j] = cv[s:e]
        m = ~np.isfinite(blk)
        if m.any():
            nbad += int(m.sum())
            blk[m] = np.nan
        mm[s:e] = blk
        del blk, m
    del cols
    mm.flush()
    print(f"[dump] X.f32.memmap ({n * k * 4 / 1e9:.2f} GB) non-finite->NaN={nbad}", flush=True)

    np.save(OUT / "y.npy", y)
    np.save(OUT / "well.npy", well)
    np.save(OUT / "fold.npy", fold)
    json.dump({"feats": feats, "nrow": int(n), "ncol": int(k),
               "persistence": per, "fold_sizes": sizes},
              open(OUT / "meta.json", "w"), indent=1)
    print(f"saved -> {OUT}/ (X.f32.memmap, y.npy, well.npy, fold.npy, meta.json)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
