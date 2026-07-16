#!/usr/bin/env python3
"""exp244: full249 LGBM の特徴量削減 sweep(honest 773 CV)。

問い: 以前の HGB 実験([[exp072-feature-pruning-improves-rmse]])で「重要度で特徴を
絞ると精度が上がる」ことが分かっている。full249 LGBM でも importance 上位 K 特徴
だけで再学習すると OOF(773 CV)が改善するか?

方法:
- 入力 = exp242 の Xy.parquet(773井, 249特徴 + target/well/id)。
- ランキング = exp242 の feature_importance.csv の gain_mean(fold平均正規化)降順。
- 各 K で「出荷と同一の学習レシピ」で 5fold GroupKFold(well) 再学習 → OOF pooled RMSE。
  レシピ = manifest.json の lightgbm_params、seed=42+fold、early_stopping=200、eval=fold val。
  → K=249 が出荷 CV 7.877 を(スレッド非決定性の範囲で)再現すれば harness 整合。
- 判断軸: pooled RMSE(全体)/ level_resid / swing_resid。
- 各 K の OOF を npz 保存(最良 K は下流 correlate.py で既存アームとの誤差相関に使う)。

使い方:
  VENV=EXP/exp008/.venv/bin/python
  $VENV EXP/exp244/run_prune.py --ks 249 200 160 130 100 80 60 45 30 20 --out sweep
  $VENV EXP/exp244/run_prune.py --ks 50 --out smoke   # 時間計測用
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
XY = REPO / "EXP" / "exp242" / "artifacts" / "full" / "Xy.parquet"
IMP = REPO / "EXP" / "exp242" / "artifacts" / "full" / "feature_importance.csv"
OUTDIR = REPO / "EXP" / "exp244" / "artifacts"
N_SPLITS = 5

# manifest.json の lightgbm_params(出荷と同一)
BASE_PARAMS = dict(
    objective="regression", metric="rmse",
    learning_rate=0.02, n_estimators=8000, num_leaves=127,
    min_child_samples=80, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0,
    max_bin=256, n_jobs=-1, verbosity=-1,
)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def level_swing(well, pred, y):
    w = pd.DataFrame({"well": well, "pred": pred, "target": y})
    m = w.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    level = rmse(m["pred"].to_numpy(), m["target"].to_numpy())
    swing = rmse((w["pred"].to_numpy() - m["pred"].to_numpy()),
                 (w["target"].to_numpy() - m["target"].to_numpy()))
    return level, swing


def train_oof(x, y, groups, feats, seed0, early):
    """指定 feats で 5fold GroupKFold 再学習 → OOF。"""
    oof = np.full(len(y), np.nan, np.float32)
    best_iters = []
    xf = x[feats]
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(xf, y, groups), 1):
        model = lgb.LGBMRegressor(random_state=seed0 + fold, **BASE_PARAMS)
        model.fit(
            xf.iloc[tr], y[tr],
            eval_set=[(xf.iloc[va], y[va])], eval_metric="rmse",
            callbacks=[lgb.early_stopping(early, verbose=False)],
        )
        oof[va] = model.predict(xf.iloc[va], num_iteration=model.best_iteration_).astype(np.float32)
        best_iters.append(int(model.best_iteration_ or 0))
    return oof, best_iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[249, 200, 160, 130, 100, 80, 60, 45, 30, 20])
    ap.add_argument("--out", default="sweep")
    ap.add_argument("--seed0", type=int, default=42)
    ap.add_argument("--early", type=int, default=200)
    args = ap.parse_args()

    outdir = OUTDIR / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = pd.read_parquet(XY)
    y = df["target"].to_numpy(np.float32)
    well = df["well"].astype(str).to_numpy()
    x = df.drop(columns=[c for c in ("target", "well", "id") if c in df.columns])
    x = x.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    imp = pd.read_csv(IMP).sort_values("gain_mean", ascending=False)
    ranked = imp["feature"].tolist()
    assert set(ranked) == set(x.columns), "importance と Xy の特徴集合が不一致"
    print(f"loaded Xy={df.shape} feats={len(ranked)} wells={len(np.unique(well))} "
          f"({time.time()-t0:.0f}s)", flush=True)

    rows = []
    oofs = {}
    for K in sorted(set(args.ks), reverse=True):
        feats = ranked[:K]
        tk = time.time()
        oof, bi = train_oof(x, y, well, feats, args.seed0, args.early)
        assert np.isfinite(oof).all(), f"K={K} OOF has NaN"
        r = rmse(y, oof)
        lv, sw = level_swing(well, oof, y)
        rows.append({"K": K, "rmse": r, "level": lv, "swing": sw,
                     "best_iters": bi, "sec": round(time.time() - tk, 1)})
        oofs[f"oof_K{K}"] = oof
        print(f"[K={K:3d}] rmse={r:.6f} level={lv:.4f} swing={sw:.4f} "
              f"iters={bi} ({time.time()-tk:.0f}s, total {time.time()-t0:.0f}s)", flush=True)
        # 逐次保存(途中で落ちても残す)
        pd.DataFrame(rows).to_csv(outdir / "prune_sweep.csv", index=False)
        np.savez_compressed(outdir / "oof_prune.npz",
                            well=well, id=df["id"].astype(str).to_numpy(),
                            target=y, **oofs)

    summ = pd.DataFrame(rows).sort_values("K", ascending=False)
    print("\n=== prune sweep (773 honest CV) ===", flush=True)
    print(summ[["K", "rmse", "level", "swing", "sec"]].to_string(index=False), flush=True)
    ref = summ[summ["K"] == 249]
    if len(ref):
        r249 = float(ref.iloc[0]["rmse"])
        summ["delta_vs_249"] = summ["rmse"] - r249
        best = summ.loc[summ["rmse"].idxmin()]
        print(f"\nK=249 retrain rmse={r249:.6f} (ship 7.8770 参照)", flush=True)
        print(f"最良: K={int(best['K'])} rmse={best['rmse']:.6f} "
              f"(Δ vs K249 = {best['rmse']-r249:+.6f})", flush=True)
    summ.to_csv(outdir / "prune_sweep.csv", index=False)
    print(f"\nsaved {outdir}/prune_sweep.csv + oof_prune.npz ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
