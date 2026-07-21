#!/usr/bin/env python3
"""probe の参照ベースライン: 「train fold の pooled mean を予測する」だけのモデルの OOF RMSE.

shuffled target で GBDT が出した僅かな gain が、この自明な定数予測で説明できるかを見る。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe_shuffle import make_shuffle  # noqa: E402

XY = HERE.parent / "exp242" / "artifacts" / "full" / "Xy.parquet"
OUT = HERE / "artifacts" / "leak_audit"
NW = 250

tbl = ds.dataset(str(XY), format="parquet").to_table(columns=["well", "target"])
wells = tbl.column("well").to_numpy(zero_copy_only=False).astype(str)
y = tbl.column("target").to_numpy(zero_copy_only=False).astype(np.float32)
_, fi = np.unique(wells, return_index=True)
keep = set(wells[np.sort(fi)][:NW])
m = np.isin(wells, list(keep))
hi = int(np.max(np.nonzero(m)[0])) + 1
wells, y = wells[:hi], y[:hi]
print(f"rows={len(y)} wells={len(np.unique(wells))}")


def const_oof(yv):
    oof = np.empty(len(yv), np.float64)
    for tr, va in GroupKFold(5).split(np.arange(len(yv)), yv, wells):
        oof[va] = yv[tr].mean()
    return float(np.sqrt(np.mean((yv - oof) ** 2)))


res = {"n_rows": int(len(y)), "n_wells": int(len(np.unique(wells)))}
for mode in ("control", "shuffle_full", "shuffle_level"):
    yv = y.astype(np.float64) if mode == "control" else \
        make_shuffle(wells, y, mode, 20260721)[0].astype(np.float64)
    res[mode] = {
        "rms_target": float(np.sqrt(np.mean(yv ** 2))),          # persistence (predict 0)
        "const_mean_oof_rmse": const_oof(yv),                     # predict train-fold mean
    }
    print(mode, res[mode])

(OUT / "probe_baselines.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
