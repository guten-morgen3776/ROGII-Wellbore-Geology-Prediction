"""exp285 / STEP 0a — exp284 の 15セル全部を canonical 行順・drift 空間に載せ、
そこから「木が自力で作れない量」= 不一致(不確実性)列を作る。

exp284/artifacts/oof_preds.npz は井ごと・評価ゾーンの生予測(絶対TVT)。
canonical 行順(3,783,989行 = exp276 が使う行順)の drift 空間へ変換して 1 本の npz にする。

★ここで作る不一致列は**予測値の再実行を必要としない**(oof_preds.npz から純 numpy で作れる)。
   マップ由来の confidence は別スクリプト build_sdf_map_features.py(要 3分の再推論)。

出力:
  artifacts/exp284_cells_canonical.npz … 15セル(drift) + _true_abs
  artifacts/exp284_disagree.parquet    … 不一致/不確実性 列(canonical 行順)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
ART = EXP / "artifacts"
E284 = REPO / "EXP" / "exp284" / "artifacts"
sys.path.insert(0, str(REPO / "EXP" / "exp242"))

from correlate import load_arms  # noqa: E402

VERS = ["v31", "v351", "avg"]
DECS = ["argmin", "argmin_sg", "vit_e264", "vit_best", "fused"]
CELLS = [f"{v}_{d}" for v in VERS for d in DECS]

# ★不一致列。すべて「複数セルにまたがる算術」= 単一列からは木が作れない量。
DISAGREE_COLS = [
    "sdf_ver_gap",        # v3.1 と v3.51 の符号つき差 (argmin)
    "sdf_abs_ver_gap",    # |同上| = 版間不確実性 ★2版でしか作れない
    "sdf_dec_gap",        # argmin と vit_best の符号つき差(avg 版)
    "sdf_abs_dec_gap",    # |同上| = 復号不確実性
    "sdf_sg_gap",         # argmin と argmin_sg の差(avg 版) = 平滑化で動いた量
    "sdf_cell_std",       # 15セル全体の std
    "sdf_cell_range",     # 15セル全体の range
    "sdf_ver_std",        # v31_argmin / v351_argmin の std(=|gap|/2 だが木には別物)
    "sdf_e264_gap",       # exp264(v3.1 argmin) と exp284(avg argmin_sg) の差 ★差替で何が動いたか
    "sdf_abs_e264_gap",
]


def main() -> int:
    well, target, _ = load_arms()
    N = len(target)
    print(f"canonical N={N:,} wells={len(np.unique(well))}")

    uniq, first, counts = np.unique(well, return_index=True, return_counts=True)
    order = np.argsort(first)
    wells, ns = uniq[order], counts[order]

    z = np.load(E284 / "oof_preds.npz")
    acc: dict[str, list[np.ndarray]] = {c: [] for c in CELLS}
    true: list[np.ndarray] = []
    for wid, n in zip(wells, ns):
        df = pd.read_csv(REPO / "input" / "train" / f"{wid}__horizontal_well.csv",
                         usecols=["TVT", "TVT_input"])
        m = df["TVT_input"].isna().values
        assert int(m.sum()) == n, f"{wid}: n_eval {m.sum()} != canonical {n}"
        true.append(df["TVT"].values[m].astype(np.float64))
        for c in CELLS:
            p = z[f"{wid}__{c}"].astype(np.float64)
            assert len(p) == n, f"{wid}/{c}: len {len(p)} != {n}"
            acc[c].append(p)

    tr = np.concatenate(true)
    # drift 変換: (pred - true) + target ≡ pred - last_tvt  [exp242/correlate.py と同じ流儀]
    cells = {c: (np.concatenate(v) - tr) + target for c, v in acc.items()}

    # ゲート: exp284 で作った 5セルと bit 一致するか(独立経路の突合)
    ref = np.load(E284 / "arm284_canonical.npz")
    for k, c in [("e284_avg_argmin_sg", "avg_argmin_sg"), ("e284_avg_fused", "avg_fused"),
                 ("e284_avg_argmin", "avg_argmin"), ("e284_v351_argmin", "v351_argmin"),
                 ("e284_avg_vit_best", "avg_vit_best")]:
        d = float(np.abs(ref[k].astype(np.float64) - cells[c]).max())
        assert d < 1e-3, f"{c}: exp284 canonical と不一致 max|Δ|={d}"
        print(f"  [gate] {c:16s} vs exp284 {k:20s} max|Δ|={d:.2e}")
    d_true = float(np.abs(ref["_true_abs"].astype(np.float64) - tr).max())
    print(f"  [gate] _true_abs max|Δ|={d_true:.2e} (float32 丸め)")
    assert d_true < 1e-2

    np.savez_compressed(ART / "exp284_cells_canonical.npz", _true_abs=tr,
                        **{f"e284_{c}": cells[c].astype(np.float32) for c in CELLS})

    # ── 不一致列 ─────────────────────────────────────────────────────────────
    e264 = np.load(REPO / "EXP" / "exp264" / "arm264_canonical.npz")["exp264_argmin"].astype(np.float64)
    stack = np.vstack([cells[c] for c in CELLS])
    ver_gap = cells["v31_argmin"] - cells["v351_argmin"]
    dec_gap = cells["avg_argmin"] - cells["avg_vit_best"]
    e264_gap = e264 - cells["avg_argmin_sg"]
    out = pd.DataFrame({
        "sdf_ver_gap": ver_gap,
        "sdf_abs_ver_gap": np.abs(ver_gap),
        "sdf_dec_gap": dec_gap,
        "sdf_abs_dec_gap": np.abs(dec_gap),
        "sdf_sg_gap": cells["avg_argmin"] - cells["avg_argmin_sg"],
        "sdf_cell_std": stack.std(axis=0),
        "sdf_cell_range": stack.max(axis=0) - stack.min(axis=0),
        "sdf_ver_std": np.vstack([cells["v31_argmin"], cells["v351_argmin"]]).std(axis=0),
        "sdf_e264_gap": e264_gap,
        "sdf_abs_e264_gap": np.abs(e264_gap),
    }).astype(np.float32)
    assert list(out.columns) == DISAGREE_COLS
    out.to_parquet(ART / "exp284_disagree.parquet", index=False)

    # standalone 検算(exp284 README の値と一致するか)
    print("\n=== standalone pooled RMSE (drift, canonical) ===")
    for c in CELLS:
        print(f"  {c:16s} {float(np.sqrt(np.mean((cells[c]-target)**2))):7.4f}")
    print("\n=== 不一致列の統計 ===")
    print(out.describe().T[["mean", "std", "min", "max"]].to_string())

    (ART / "exp284_block_meta.json").write_text(json.dumps({
        "n_rows": int(N), "cells": CELLS, "disagree_cols": DISAGREE_COLS,
        "standalone": {c: float(np.sqrt(np.mean((cells[c] - target) ** 2))) for c in CELLS},
    }, indent=2))
    print(f"\nwrote {ART/'exp284_cells_canonical.npz'} / {ART/'exp284_disagree.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
