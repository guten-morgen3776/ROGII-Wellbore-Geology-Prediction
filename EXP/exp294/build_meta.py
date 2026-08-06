#!/usr/bin/env python3
"""exp294 STEP1 — メタ特徴 64列を作る(README §4).

群:
  A  (5)  アーム予測そのもの
  Ap (29) ペア差10 + |差|10 + std/range/mean/median 4 + 中央値からの偏差5
  B  (16) 文脈(X421 から抜粋)
  C  (8)  確信度(X421 から抜粋)
  D  (6)  井単位集約(真値非依存)

★設計書 §4 からの唯一の変更点(実装時に気づいた honest 性の穴):
  `Ap` の「偏差」を **base ブレンド予測からの偏差 → アーム中央値からの偏差** に変えた。
  base ブレンドの重み・3次係数は **held fold の真値で fit されている**(fold j の予測は folds≠j で fit
  = fold k の真値を含む)ため、それを *スタッカの学習特徴* に使うと held fold の真値が
  8パラメタ分だけ学習側に漏れる。アーム中央値は真値に一切触れない。

出力: artifacts/M64.f32.memmap / artifacts/meta64.json
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
from common294 import ARM_NAMES, ART, B_COLS, C_COLS, CHUNK, load_arms, load_x421  # noqa: E402

PAIRS = list(combinations(range(5), 2))


def col_names():
    A = [f"arm_{k}" for k in ARM_NAMES]
    Ap = ([f"d_{ARM_NAMES[i]}_{ARM_NAMES[j]}" for i, j in PAIRS]
          + [f"ad_{ARM_NAMES[i]}_{ARM_NAMES[j]}" for i, j in PAIRS]
          + ["arm_std", "arm_range", "arm_mean", "arm_median"]
          + [f"dev_{k}" for k in ARM_NAMES])
    D = ["w_spread_mean", "w_spread_std", "w_absdiff_mean", "w_range_mean", "w_n_eval", "w_md_span"]
    return {"A": A, "Ap": Ap, "B": list(B_COLS), "C": list(C_COLS), "D": D}


def main() -> int:
    arms, t, fold, wells, code = load_arms()
    n = len(t)
    nw = int(code.max()) + 1
    X, feats = load_x421()
    fidx = {c: feats.index(c) for c in B_COLS + C_COLS}
    groups = col_names()
    cols = sum(groups.values(), [])
    k = len(cols)
    print(f"[meta] n={n:,} cols={k} (" + " / ".join(f"{g}={len(v)}" for g, v in groups.items()) + ")",
          flush=True)

    A = np.vstack([arms[a] for a in ARM_NAMES])                      # (5, n)

    # ---- D: 井単位集約(先に全行の row 統計が要る。チャンクで貯める)
    cnt = np.bincount(code, minlength=nw).astype(np.float64)
    std_row = A.std(axis=0)
    rng_row = A.max(axis=0) - A.min(axis=0)
    ad_row = np.mean([np.abs(A[i] - A[j]) for i, j in PAIRS], axis=0)
    w_spread_mean = np.bincount(code, weights=std_row, minlength=nw) / cnt
    w_spread_std = np.sqrt(np.maximum(
        np.bincount(code, weights=std_row ** 2, minlength=nw) / cnt - w_spread_mean ** 2, 0.0))
    w_absdiff_mean = np.bincount(code, weights=ad_row, minlength=nw) / cnt
    w_range_mean = np.bincount(code, weights=rng_row, minlength=nw) / cnt
    md = np.asarray(X[:, fidx["md_since"]], np.float64)
    w_md_max = np.full(nw, -np.inf)
    w_md_min = np.full(nw, np.inf)
    np.maximum.at(w_md_max, code, md)
    np.minimum.at(w_md_min, code, md)
    Dw = np.column_stack([w_spread_mean, w_spread_std, w_absdiff_mean, w_range_mean,
                          cnt, w_md_max - w_md_min])
    del md

    M = np.memmap(ART / "M64.f32.memmap", dtype=np.float32, mode="w+", shape=(n, k))
    bc = [fidx[c] for c in B_COLS + C_COLS]
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        a = A[:, s:e]
        med = np.median(a, axis=0)
        blk = [a.T,
               np.column_stack([a[i] - a[j] for i, j in PAIRS]),
               np.column_stack([np.abs(a[i] - a[j]) for i, j in PAIRS]),
               np.column_stack([a.std(axis=0), a.max(axis=0) - a.min(axis=0),
                                a.mean(axis=0), med]),
               (a - med[None, :]).T,
               np.asarray(X[s:e, bc], np.float32),
               Dw[code[s:e]]]
        M[s:e] = np.hstack([np.asarray(b, np.float32) for b in blk])
        if (s // CHUNK) % 4 == 0:
            print(f"    {e:,}/{n:,}", flush=True)
    M.flush()

    bad = []
    for j in range(k):
        v = np.asarray(M[:, j])
        if not np.isfinite(v).all():
            bad.append(cols[j])
    meta = {"nrow": n, "ncol": k, "cols": cols, "groups": groups,
            "nonfinite_cols": bad}
    (ART / "meta64.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"[meta] 非有限を含む列: {bad if bad else 'なし'}", flush=True)
    print(f"[ok] {ART/'M64.f32.memmap'} ({n*k*4/2**30:.2f} GiB) / {ART/'meta64.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
