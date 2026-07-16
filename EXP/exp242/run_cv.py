#!/usr/bin/env python3
"""exp242: full249 の OOF を「同一 GroupKFold 分割 + 出荷 5 モデル」で再現。

repro.py と同じ `GroupKFold(n_splits=5).split(x, y, groups=well)` を使う。
GroupKFold は group 配列順で決定的なので、well を sorted-glob 順(= build 順)で
渡せば yiyu の分割と一致する。fold k の val 井を models/fold{k}.txt で予測 →
honest OOF。pooled RMSE が 7.877、per-fold が summary.csv と一致すれば
「移植 + 分割 + 特徴」の全整合が取れたことになる(検算)。

出力: artifacts/full/oof_full249.npz  {well,id,target,oof,last_tvt?}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "EXP" / "exp242" / "artifacts" / "full"
MODELS = REPO / "yiyu_" / "full249" / "models"
REF_SUMMARY = REPO / "yiyu_" / "full249" / "summary.csv"
N_SPLITS = 5


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def level_swing(well, pred, y):
    w = pd.DataFrame({"well": well, "pred": pred, "target": y})
    m = w.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    level = rmse(m["pred"].to_numpy(), m["target"].to_numpy())
    swing = rmse(
        (w["pred"].to_numpy() - m["pred"].to_numpy()),
        (w["target"].to_numpy() - m["target"].to_numpy()),
    )
    return level, swing


def main():
    t0 = time.time()
    df = pd.read_parquet(ART / "Xy.parquet")
    feats = json.load(open(ART / "features.json"))
    print(f"loaded Xy={df.shape} feats={len(feats)} wells={df['well'].nunique()}", flush=True)

    y = df["target"].to_numpy(np.float32)
    well = df["well"].astype(str).to_numpy()
    groups = well
    x = df[feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)

    oof = np.full(len(df), np.nan, np.float32)
    rows = []
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (tr, va) in enumerate(gkf.split(x, y, groups), 1):
        booster = lgb.Booster(model_file=str(MODELS / f"fold{fold}.txt"))
        xv = x.iloc[va][booster.feature_name()].to_numpy(np.float32)  # 列順を booster に合わせる
        pred = booster.predict(xv).astype(np.float32)
        oof[va] = pred
        lv, sw = level_swing(well[va], pred, y[va])
        r = rmse(y[va], pred)
        rows.append({"fold": fold, "n_val": int(len(va)), "rmse": r, "level": lv, "swing": sw})
        print(f"fold {fold}: rmse={r:.6f} level={lv:.6f} swing={sw:.6f} n_val={len(va)}", flush=True)

    assert np.isfinite(oof).all(), "OOF has NaN"
    r = rmse(y, oof)
    lv, sw = level_swing(well, oof, y)
    rows.append({"fold": 0, "n_val": int(len(df)), "rmse": r, "level": lv, "swing": sw})
    print(f"\nOOF pooled: rmse={r:.6f} level={lv:.6f} swing={sw:.6f}", flush=True)

    # 検算: yiyu の summary.csv と比較
    ref = pd.read_csv(REF_SUMMARY)
    ref_oof = ref[ref["fold"] == 0].iloc[0]
    print(f"REF summary.csv OOF: rmse={ref_oof['rmse']:.6f} level={ref_oof['level_resid']:.6f} "
          f"swing={ref_oof['swing_resid']:.6f}", flush=True)
    print(f"Δrmse={r - float(ref_oof['rmse']):+.6f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(ART / "cv_summary.csv", index=False)
    np.savez_compressed(
        ART / "oof_full249.npz",
        well=well, id=df["id"].astype(str).to_numpy(), target=y, oof=oof,
    )
    print(f"\nsaved oof_full249.npz + cv_summary.csv  ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
