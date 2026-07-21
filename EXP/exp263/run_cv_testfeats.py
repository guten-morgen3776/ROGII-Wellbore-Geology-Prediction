#!/usr/bin/env python3
"""exp263: WARP-lite honest 773 CV with TEST-AVAILABLE features only.

The Kaggle test horizontal_well.csv provides only MD,X,Y,Z,GR,TVT_input
(no ANCC..BUDA formation surfaces; typewell has only TVT,GR). So the 12
formation-distance features (u_minus_* / *_slope) are UNAVAILABLE at serve time.
To keep CV<->LB apples-to-apples we drop them from BOTH train and predict, and
re-measure the 773 CV. This is the model the submission notebook will use.
"""
import os
import sys
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import warp_lite_core as wl
from run_cv import build_one, TRAIN

FORMATION = ["ancc", "astnu", "astnl", "egfdu", "egfdl", "buda"]
DROP = sum(([f"u_minus_{f}", f"{f}_slope"] for f in FORMATION), [])  # 12 cols


def main():
    t0 = time.time()
    files = sorted(glob.glob(str(TRAIN / "*__horizontal_well.csv")))
    parts = Parallel(n_jobs=8, verbose=0)(delayed(build_one)(f) for f in files)
    frames = [p for p in parts if isinstance(p, pd.DataFrame)]
    frame = pd.concat(frames, ignore_index=True)
    frame.index = np.arange(len(frame))

    cols_all = wl.feature_columns(frame)
    cols = [c for c in cols_all if c not in DROP]
    print(f"rows {len(frame)}  features {len(cols)} (dropped {len(cols_all)-len(cols)} formation) "
          f"build {time.time()-t0:.0f}s", flush=True)

    groups = frame["well"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    oof = np.full(len(frame), np.nan)
    fold_id = np.full(len(frame), -1, dtype=int)
    last_model = None
    for fold, (tr, va) in enumerate(gkf.split(frame.index.to_numpy(), groups=groups)):
        tr_mask = np.zeros(len(frame), bool); tr_mask[tr] = True
        va_mask = np.zeros(len(frame), bool); va_mask[va] = True
        pred, model = wl.fit_predict(frame, tr_mask, va_mask, cols, seed=132 + fold)
        oof[va] = pred
        fold_id[va] = fold
        last_model = model
        print(f"fold {fold}: valid_wells {frame.loc[va_mask,'well'].nunique()}  "
              f"{time.time()-t0:.0f}s", flush=True)
    assert np.isfinite(oof).all()

    base = frame["base"].to_numpy(float)
    truth = frame["tvt_true"].to_numpy(float)
    base_rmse = wl.rmse(truth, base)
    print(f"\nBASE persistence pooled = {base_rmse:.4f}", flush=True)

    grid = {}
    corr_cache = {}
    for smooth in (15,):
        for cap in (4.0, 8.0, 12.0):
            corr = wl.bounded_correction(frame, oof, smoothing_window=smooth, cap=cap)
            corr_cache[cap] = corr
            for w in (0.25, 0.5, 0.75, 1.0):
                grid[f"cap{cap:g}_w{w:g}"] = float(wl.rmse(truth, base + w * corr))
    deploy = grid["cap12_w0.25"]
    best_key = min(grid, key=grid.get)
    print(f"DEPLOY cap12/w0.25 = {deploy:.4f} (gain {base_rmse-deploy:+.4f})")
    print(f"BEST {best_key} = {grid[best_key]:.4f} (gain {base_rmse-grid[best_key]:+.4f})")
    print("\nfull grid (sg15):")
    for k, v in sorted(grid.items(), key=lambda x: x[1]):
        print(f"  {k:12s} {v:8.4f}")

    # feature importance from last fold model
    booster = last_model.booster_
    imp = pd.DataFrame({
        "feature": cols,
        "gain": booster.feature_importance(importance_type="gain"),
        "split": booster.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    print("\ntop-15 gain:")
    for _, r in imp.head(15).iterrows():
        print(f"  {r['feature']:26s} gain {r['gain']:12.1f}  split {int(r['split'])}")

    res = dict(
        base_persistence=float(base_rmse),
        deploy_cap12_w025=float(deploy),
        best_key=best_key, best_rmse=float(grid[best_key]),
        grid=grid, feature_cols=cols, n_features=len(cols),
        vs_50feat_best=10.1091, vs_50feat_deploy=14.3343,
        runtime_s=time.time() - t0,
    )
    (HERE / "res_773cv_testfeats.json").write_text(json.dumps(res, indent=2))
    imp.to_csv(HERE / "feat_importance_testfeats.csv", index=False)
    np.save(HERE / "oof_rate_testfeats.npy", oof)
    print(f"\nsaved res_773cv_testfeats.json  DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
