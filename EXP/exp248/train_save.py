#!/usr/bin/env python3
"""exp248: e221 variant(full249 249 + exp221系 14 = 263特徴)の 5fold LGB を学習して保存。

run.py は OOF しか出していない(モデル未保存)。提出 NB 用に出荷モデルを作る。
レシピは full249 出荷と同一(lr0.02/8000本/ES200/GroupKFold5/seed42+fold)= run.py の e221 と bit 同一設定。
検算: 保存モデルの OOF pooled RMSE が run.py の e221 = 7.337388 と一致すること。

出力: EXP/exp248/models/fold{1..5}.txt + feature_columns.json + manifest.json
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
LF = REPO / "EXP/exp248/artifacts/level_feats.parquet"
MODELS = REPO / "EXP/exp248/models"
N_SPLITS = 5

BASE_PARAMS = dict(
    objective="regression", metric="rmse",
    learning_rate=0.02, n_estimators=8000, num_leaves=127,
    min_child_samples=80, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0,
    max_bin=256, n_jobs=-1, verbosity=-1,
)
E221_FEATS = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "uk_d", "exp195_d",
              "winner211_d", "combined_d", "stiff_d", "f221_gate",
              "f221_level", "uk_level", "exp195_level", "anchor_level"]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    t0 = time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(XY)
    base_feats = [c for c in df.columns if c not in ("target", "well", "id")]
    y = df["target"].to_numpy(np.float32)
    well = df["well"].astype(str).to_numpy()
    lf = pd.read_parquet(LF)
    work = pd.concat([df[base_feats].reset_index(drop=True), lf.reset_index(drop=True)], axis=1)
    work = work.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    feats = base_feats + E221_FEATS
    x = work[feats]
    print(f"[load] feats={len(feats)} rows={len(x):,} ({time.time()-t0:.0f}s)", flush=True)

    oof = np.full(len(y), np.nan, np.float32)
    rows = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(x, y, well), 1):
        m = lgb.LGBMRegressor(random_state=42 + fold, **BASE_PARAMS)
        m.fit(x.iloc[tr], y[tr], eval_set=[(x.iloc[va], y[va])], eval_metric="rmse",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va] = m.predict(x.iloc[va], num_iteration=m.best_iteration_).astype(np.float32)
        p = MODELS / f"fold{fold}.txt"
        m.booster_.save_model(str(p), num_iteration=m.best_iteration_)
        rows.append({"fold": fold, "best_iteration": int(m.best_iteration_ or 0),
                     "rmse": rmse(y[va], oof[va])})
        print(f"  fold{fold} iters={rows[-1]['best_iteration']} rmse={rows[-1]['rmse']:.6f} -> {p.name}", flush=True)

    r = rmse(y, oof)
    print(f"\nOOF pooled rmse={r:.6f}  (run.py e221 = 7.337388 参照, Δ={r-7.337388:+.6f})", flush=True)
    (MODELS / "feature_columns.json").write_text(json.dumps(feats, indent=2) + "\n")
    (MODELS / "manifest.json").write_text(json.dumps({
        "recipe": "full249_249 + exp221_level14 (e221) lgb5fold",
        "n_features": len(feats), "base_features": len(base_feats),
        "e221_features": E221_FEATS, "cv_rmse": r,
        "lgb_params": {k: v for k, v in BASE_PARAMS.items()},
        "folds": rows, "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2) + "\n")
    np.savez_compressed(MODELS / "oof_e221_saved.npz", well=well,
                        id=df["id"].astype(str).to_numpy(), target=y, oof=oof)
    print(f"[saved] {MODELS} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
