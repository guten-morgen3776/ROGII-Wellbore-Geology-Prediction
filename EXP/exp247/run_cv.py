#!/usr/bin/env python3
"""exp247: yiyu の full249 + UPF-level (259特徴) をローカルで再現し CV を出す。

full249_upflevel = full249 の 249特徴 + 10個の UPF-level サイドカー特徴。
exp242 で bit-faithful 移植済みの base249 行列(EXP/exp242/artifacts/full/Xy.parquet)に、
共有された UPF サイドカーキャッシュ(yiyu_/full249_upflevel/cache/*.parquet)を **位置合わせ(axis=1)
で連結**し、出荷済み 5fold LGB(models/fold{1..5}.txt, 259特徴)で同一 GroupKFold(5) OOF を再現する。

学習スクリプト train_full249_upf_level5fold_save.py は sidecar を `pd.concat(axis=1, reset_index)` で
**行順そのまま**連結している。base249(=exp242 Xy)と sidecar は共に yiyu の full_train19_cache と
同一 build 順(sorted glob)なので、位置連結が正しい。検算は 2 系統:
  (1) 再現 OOF が summary_5fold.csv の pooled RMSE 7.574492 と一致
  (2) 再現 OOF が 共有 oof.npy(3,783,989 行)と行単位で一致

出力: artifacts/oof_full249_upflevel.npz + cv_summary.csv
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
BASE_XY = REPO / "EXP" / "exp242" / "artifacts" / "full" / "Xy.parquet"
UPF = REPO / "yiyu_" / "full249_upflevel"
SIDECAR = UPF / "cache" / "upf_level_cached_gap6_features.parquet"
MODELS = UPF / "models"
UPF_FEATS_JSON = UPF / "upf_features.json"
BASE_FEATS_JSON = UPF / "base_feature_columns.json"
REF_SUMMARY = UPF / "summary_5fold.csv"
REF_OOF = UPF / "oof.npy"
ART = REPO / "EXP" / "exp247" / "artifacts"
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
    ART.mkdir(parents=True, exist_ok=True)

    base_feats = json.load(open(BASE_FEATS_JSON))
    upf_feats = json.load(open(UPF_FEATS_JSON))
    assert len(base_feats) == 249 and len(upf_feats) == 10

    # base249 + well/id/target を exp242 Xy から読む
    df = pd.read_parquet(BASE_XY, columns=base_feats + ["target", "well", "id"])
    print(f"[load] base Xy={df.shape} elapsed={time.time()-t0:.1f}s", flush=True)

    side = pd.read_parquet(SIDECAR, columns=upf_feats)
    print(f"[load] sidecar={side.shape} elapsed={time.time()-t0:.1f}s", flush=True)
    if len(side) != len(df):
        raise RuntimeError(f"sidecar rows {len(side)} != base rows {len(df)}")

    # 位置連結(学習スクリプトと同一: reset_index + concat axis=1)
    work = pd.concat([df.reset_index(drop=True), side.reset_index(drop=True)], axis=1)
    features = base_feats + upf_feats
    x = work[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    y = work["target"].to_numpy(np.float32)
    well = work["well"].astype(str).to_numpy()
    groups = well

    oof = np.full(len(work), np.nan, np.float32)
    rows = []
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (tr, va) in enumerate(gkf.split(x, y, groups), 1):
        booster = lgb.Booster(model_file=str(MODELS / f"fold{fold}.txt"))
        xv = x.iloc[va][booster.feature_name()].to_numpy(np.float32)
        pred = booster.predict(xv).astype(np.float32)
        oof[va] = pred
        lv, sw = level_swing(well[va], pred, y[va])
        r = rmse(y[va], pred)
        rows.append({"fold": fold, "n_val": int(len(va)), "rmse": r, "level": lv, "swing": sw})
        print(f"fold {fold}: rmse={r:.6f} level={lv:.6f} swing={sw:.6f} n_val={len(va)}", flush=True)

    assert np.isfinite(oof).all(), "OOF has NaN"
    r = rmse(y, oof)
    lv, sw = level_swing(well, oof, y)
    rows.append({"fold": 0, "n_val": int(len(work)), "rmse": r, "level": lv, "swing": sw})
    print(f"\nOOF pooled: rmse={r:.6f} level={lv:.6f} swing={sw:.6f}", flush=True)

    # 検算(1): summary_5fold.csv
    ref = pd.read_csv(REF_SUMMARY)
    ref_oof = ref[ref["fold"] == 0].iloc[0]
    print(f"\nREF summary OOF: rmse={ref_oof['rmse']:.6f} level={ref_oof['level_resid']:.6f} "
          f"swing={ref_oof['swing_resid']:.6f}", flush=True)
    print(f"Δrmse(vs summary)={r - float(ref_oof['rmse']):+.6f}", flush=True)

    # 検算(2): 共有 oof.npy と行単位一致
    ref_oof_arr = np.load(REF_OOF)
    if len(ref_oof_arr) == len(oof):
        diff = np.abs(oof - ref_oof_arr)
        print(f"[oof.npy check] max|Δ|={diff.max():.6g} mean|Δ|={diff.mean():.6g} "
              f"rmse(vs ref oof)={rmse(oof, ref_oof_arr):.6g}", flush=True)
    else:
        print(f"[oof.npy check] length mismatch {len(ref_oof_arr)} vs {len(oof)}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(ART / "cv_summary.csv", index=False)
    np.savez_compressed(
        ART / "oof_full249_upflevel.npz",
        well=well, id=work["id"].astype(str).to_numpy(), target=y, oof=oof,
    )
    print(f"\nsaved oof_full249_upflevel.npz + cv_summary.csv ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
