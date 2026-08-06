#!/usr/bin/env python3
"""exp292 STEP0' — **421列(geo_v5na 411 + UPF10)** を memmap にダンプする.

ユーザ指示(2026-08-02):
  「exp289 で exp287 を上回る精度が出ているので、特徴量は 411列でなく **UPF を加えた 421列**に。
    これは sweep しなくてよい」

[exp280/dump_features.py](../exp280/dump_features.py) と同じ手順だが、
[exp289/train_upf.py](../exp289/train_upf.py) と**同型の wrap** で UPF10 の 10列を足す:
  exp276/train_modelb.py::build_matrix を 1バイトも変えずに import し、
  exp289/upf_columns.py::add_columns(variant="upf10") で列を追加する。

出力(EXP/exp292/artifacts/):
  X421.f32.memmap  (nrow x 421, float32, C order)
  meta421.json     {feats, nrow, ncol, persistence, fold_sizes}
  y421.npy / well421.npy / fold421.npy
★exp280/artifacts/ は 411列のまま触らない(主力パイプラインが well/y/fold を読むため)。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp292/dump_features421.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E276 = REPO / "EXP" / "exp276"
E289 = REPO / "EXP" / "exp289"
OUT = HERE / "artifacts"

PATHS_DIR = E289 / "results-18"          # upf_family_paths_outer{0..4}.npy の実在場所
VARIANT = "upf10"
EXPECT = 421

ARGV = ["--features", "v5na", "--expect-cols", "411",
        "--foldmap-geo", str(E276 / "foldmap_geo.json")]


def load_tm():
    spec = importlib.util.spec_from_file_location("exp276_train_modelb", E276 / "train_modelb.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp276_train_modelb"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(E289))
    import upf_columns as UC  # noqa: E402

    for k in range(5):
        p = PATHS_DIR / f"upf_family_paths_outer{k}.npy"
        assert p.exists(), f"UPF path が無い: {p}"
    print(f"[cfg] variant={VARIANT} expect={EXPECT} paths_dir={PATHS_DIR}", flush=True)

    tm = load_tm()
    a = tm.parse_args(ARGV)
    work, feats, meta = tm.build_matrix(a)
    assert len(feats) == 411, f"土台が 411列でない: {len(feats)}"
    print(f"[matrix] base rows={len(work):,} feats={len(feats)}", flush=True)

    new, gates = UC.add_columns(work, VARIANT, PATHS_DIR)
    feats = list(dict.fromkeys(list(feats) + new))
    n, k = len(work), len(feats)
    print(f"[upf] +{len(new)}列 -> {k}列  gates={ {kk: vv for kk, vv in gates.items()} }", flush=True)
    assert k == EXPECT, f"{EXPECT}列のはずが {k}"

    y = work["target"].to_numpy(np.float32)
    well = np.asarray(work["well"].astype(str).to_numpy(), dtype="<U8")

    fold_of = json.loads((E276 / "foldmap_geo.json").read_text())["fold_of"]
    missing = sorted({w for w in well.tolist() if w not in fold_of})
    assert not missing, f"geo fold が引けない well: {missing[:5]}"
    fold = np.fromiter((fold_of[w] for w in well.tolist()), dtype=np.int8, count=n)

    # ★G1: 集計ハーネスの検算
    per = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    print(f"[gate] persistence pooled RMSE = {per:.4f} (期待 15.9099)", flush=True)
    assert abs(per - 15.9099) < 1e-3, f"集計が壊れている: persistence={per}"

    sizes = {int(f): int((fold == f).sum()) for f in range(5)}
    print(f"[gate] fold 分布 = {sizes}  wells={len(set(well.tolist()))}", flush=True)
    assert len(set(well.tolist())) == 773 and sum(sizes.values()) == n

    # ★G0': 411列の土台が exp280 のダンプと一致するか(順序込み)
    m411 = json.loads((REPO / "EXP/exp280/artifacts/meta.json").read_text())
    same = feats[:411] == m411["feats"]
    print(f"[gate] 先頭411列が exp280 と順序込みで一致: {same}", flush=True)
    assert same, "411列の土台がずれている"

    mm = np.memmap(OUT / "X421.f32.memmap", dtype=np.float32, mode="w+", shape=(n, k), order="C")
    cols = [work[c].to_numpy(np.float32, copy=False) for c in feats]
    nbad, CH = 0, 262_144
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
    print(f"[dump] X421.f32.memmap ({n*k*4/1e9:.2f} GB) non-finite->NaN={nbad}", flush=True)

    np.save(OUT / "y421.npy", y)
    np.save(OUT / "well421.npy", well)
    np.save(OUT / "fold421.npy", fold)
    json.dump({"feats": feats, "nrow": int(n), "ncol": int(k), "persistence": per,
               "fold_sizes": sizes, "variant": VARIANT, "added": new, "n_nonfinite": nbad},
              open(OUT / "meta421.json", "w"), indent=1)
    print(f"saved -> {OUT}/ (X421.f32.memmap, y421/well421/fold421.npy, meta421.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
