#!/usr/bin/env python3
"""exp292 deploy — prep_*.npz の quantiles を **float64 で入れ直す**.

★背景(2026-08-02 に実測で発覚):
  `QuantileTransformer.quantiles_` を float32 で保存すると、
  絶対値の大きい列(|x| ~ 1e5 など)で有効桁が足りず、
  自前の transform 再現が sklearn 本体と **最大 5e-3 ずれる**。
  float64 で保存すれば **4e-10** まで一致する(検証済)。

QT の fit は (訓練行, random_state) が同じなら決定論的なので、
**モデルを再学習せずに QT だけ再 fit して上書きできる**。

使い方:
  EXP/exp008/.venv/bin/python EXP/exp292/deploy/fix_prep_precision.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import QuantileTransformer

HERE = Path(__file__).resolve().parent
E292 = HERE.parent
OUT = HERE / "datasets" / "rogii-exp292-tabm"
sys.path.insert(0, str(E292))
from common292 import load_data421  # noqa: E402

STRIDE = 3


def main() -> int:
    X, y, well, fold, feats = load_data421()
    n = len(y)
    files = sorted(OUT.glob("prep_s*_fold*.npz"))
    if not files:
        raise SystemExit(f"prep ファイルが無い: {OUT}")
    print(f"[cfg] {len(files)} 件の prep を float64 で入れ直す", flush=True)

    n_fixed = 0
    for f in files:
        seed = int(f.stem.split("_")[1][1:])
        k = int(f.stem.split("fold")[1])
        old = np.load(f)
        if old["quantiles"].dtype == np.float64:
            print(f"  {f.name}: 既に float64 — skip", flush=True)
            continue
        t0 = time.time()
        trm = fold != k
        sub = np.zeros(n, bool)
        sub[::STRIDE] = True
        trs = np.flatnonzero(trm & sub)
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                 subsample=200_000, random_state=seed)
        qt.fit(np.asarray(X[trs], np.float64))

        # ★再 fit が元と同じ QT であることの検算(float32 精度の範囲で一致するはず)
        d = float(np.max(np.abs(qt.quantiles_.astype(np.float32) - old["quantiles"])))
        rel = d / max(float(np.max(np.abs(old["quantiles"]))), 1e-12)
        status = "OK" if rel < 1e-6 else "★不一致"
        np.savez_compressed(f, quantiles=qt.quantiles_.astype(np.float64),
                            references=qt.references_.astype(np.float64),
                            mu=old["mu"], sd=old["sd"])
        n_fixed += 1
        print(f"  {f.name}: 再 fit と元 float32 の max|Δ|={d:.3e}(相対 {rel:.1e}) {status} "
              f"{time.time()-t0:.0f}s", flush=True)
        if rel >= 1e-6:
            raise SystemExit(f"再 fit が元と一致しない: {f}")

    print(f"\n[ok] {n_fixed} 件を float64 に更新")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
