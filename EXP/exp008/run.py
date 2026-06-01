"""
exp008 run — local full-pipeline CV(773坑井)で baseline(NB特徴のみ)↔ +cloud(点群平面) を比較。

- 特徴は **cloud 込みで一度だけ並列ビルド**しキャッシュ(features.parquet)。
  baseline は cloud_* 列を除外、cloud は全列 → 再ビルド不要でアブレーション。
- モデル = 公開NB と同じ LightGBM×3 + CatBoost×3(GPU→CPU)、坑井単位 GroupKFold(5) OOF。
- hill-climbing は簡易 greedy 実装(NB の Climber 相当)。
- 指標 = OOF pooled RMSE(ΔTVT=TVT)。honest = 自然 nbr(cloud_knn_dist)≥960 の周辺坑井でも併記。

使い方(venv 必須):
  .venv/bin/python run.py --n-jobs 10 --cache          # フル(LGB×3+CB×3, 数十分〜)
  .venv/bin/python run.py --n-jobs 10 --cache --fast    # 高速確認(LGB×1+CB×1, n_est短縮)
  .venv/bin/python run.py --limit 200 --n-jobs 10       # 動作確認(疎で数値悪化)
"""
from __future__ import annotations
import argparse, glob, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error as RMSE

import nbcore as C
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool

SEED = 42
HERE = Path(__file__).resolve().parent

# --- NB と同じパラメータ(GPU→CPU)---
LGB_BASE = dict(boosting_type="gbdt", num_leaves=255, min_child_samples=15,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=3.0, reg_alpha=0.05, objective="regression",
                verbose=-1, n_jobs=-1, device_type="cpu", max_bin=255)
LGB_VARIANTS = [dict(learning_rate=0.025, seed=42), dict(learning_rate=0.020, seed=7),
                dict(learning_rate=0.030, seed=123)]
CB_BASE = dict(depth=7, l2_leaf_reg=2.0, min_data_in_leaf=15, border_count=254,
               loss_function="RMSE", task_type="CPU", thread_count=-1,
               od_type="Iter", od_wait=300, verbose=0)
CB_VARIANTS = [dict(learning_rate=0.025, random_seed=42), dict(learning_rate=0.020, random_seed=7),
               dict(learning_rate=0.030, random_seed=123)]


def build_features(limit, n_jobs, cache):
    cache_path = HERE / "features.pkl"   # pickle: 追加依存なし(pyarrow 不要)
    if cache and cache_path.exists() and limit is None:
        print(f"[exp008] load cached {cache_path}", flush=True)
        return pd.read_pickle(cache_path)
    TRAIN = C.CFG.dataset_path / "train"
    files = sorted(glob.glob(str(TRAIN / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    wids = [os.path.basename(f).split("__")[0] for f in files]
    paths = [Path(f) for f in files]
    print(f"[exp008] building references from {len(wids)} wells ...", flush=True)
    t = time.time()
    FI = C.FormationPlaneKNN(wids, TRAIN)
    DI = C.DenseANCCImputer(wids, TRAIN)
    CP = C.FormationCloudPlane(wids, TRAIN)
    print(f"  refs in {time.time()-t:.1f}s. building features (n_jobs={n_jobs}, cloud on) ...", flush=True)
    t = time.time()
    df = C.build_dataset_parallel(paths, True, FI, DI, CP, use_cloud=True, n_jobs=n_jobs)
    print(f"  features: {len(df)} rows, {df.shape[1]} cols in {time.time()-t:.0f}s", flush=True)
    if cache and limit is None:
        df.to_pickle(cache_path)
        print(f"  cached -> {cache_path}", flush=True)
    return df


def train_oof(X, y, g, n_splits, fast):
    """LGB(×3 or ×1) + CatBoost(×3 or ×1) の OOF を返す dict。"""
    oofs = {}
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X, y, groups=g))
    lgv = LGB_VARIANTS[:1] if fast else LGB_VARIANTS
    cbv = CB_VARIANTS[:1] if fast else CB_VARIANTS
    n_est = 1500 if fast else 8000
    for i, v in enumerate(lgv):
        oof = np.zeros(len(X), np.float32)
        for tr, va in splits:
            m = lgb.LGBMRegressor(n_estimators=n_est, **{**LGB_BASE, **v})
            m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])],
                  callbacks=[lgb.early_stopping(250, verbose=False)])
            oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration_).astype(np.float32)
        oofs[f"lgb{i+1}"] = oof
        print(f"    lgb{i+1} OOF RMSE={RMSE(y, oof):.4f}", flush=True)
    for i, v in enumerate(cbv):
        oof = np.zeros(len(X), np.float32)
        for tr, va in splits:
            m = CatBoostRegressor(iterations=n_est, **{**CB_BASE, **v})
            m.fit(Pool(X.iloc[tr].values, label=y[tr]),
                  eval_set=Pool(X.iloc[va].values, label=y[va]), use_best_model=True)
            oof[va] = m.predict(X.iloc[va]).astype(np.float32)
        oofs[f"cb{i+1}"] = oof
        print(f"    cb{i+1}  OOF RMSE={RMSE(y, oof):.4f}", flush=True)
    return oofs


def hill_climb(oofs, y, n_iter=60):
    """簡易 greedy hill-climbing(非負重み、平均ベース)。NB の Climber 相当。"""
    names = list(oofs)
    P = {k: oofs[k] for k in names}
    scores = {k: RMSE(y, P[k]) for k in names}
    best = min(scores, key=scores.get)
    ens = P[best].copy(); wsum = 1.0; cur = scores[best]
    for _ in range(n_iter):
        improved = False
        for k in names:
            for w in (0.05, 0.1, 0.2, 0.3, 0.5):
                cand = (ens * wsum + P[k] * w) / (wsum + w)
                s = RMSE(y, cand)
                if s < cur - 1e-5:
                    ens, wsum, cur, improved = cand, wsum + w, s, True
        if not improved:
            break
    return ens, cur


def evaluate(name, X, y, g, nbr, thr, n_splits, fast):
    print(f"\n=== {name}  ({X.shape[1]} features) ===", flush=True)
    t = time.time()
    oofs = train_oof(X, y, g, n_splits, fast)
    ens, hc = hill_climb(oofs, y)
    p_all = RMSE(y, ens)
    m = nbr >= thr
    p_hon = RMSE(y[m], ens[m])
    print(f"  hill-climbing OOF pooled = {p_all:.4f}  | honest(nbr>={thr:.0f}, n={int(m.sum())}) = {p_hon:.4f}"
          f"  ({time.time()-t:.0f}s)", flush=True)
    return {"name": name, "pooled": p_all, "honest": p_hon,
            "singles": {k: float(RMSE(y, v)) for k, v in oofs.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)  # 10コアだが他処理の余地を残す
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--honest-nbr", type=float, default=960.0)
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--fast", action="store_true", help="LGB×1+CB×1, n_est短縮(高速確認)")
    args = ap.parse_args()

    df = build_features(args.limit, args.n_jobs, args.cache)
    y = df["target"].values.astype(np.float32)
    g = df["well"].values
    nbr = df["cloud_knn_dist"].values if "cloud_knn_dist" in df else np.full(len(df), 1e9)
    flat = float(np.sqrt(np.mean(y ** 2)))
    cloud_cols = [c for c in df.columns if c.startswith("cloud_")]
    all_feats = [c for c in df.columns if c not in {"well", "id", "target"}]
    base_feats = [c for c in all_feats if not c.startswith("cloud_")]
    print(f"\n坑井={df['well'].nunique()} rows={len(df)} flat={flat:.4f} "
          f"| n_base={len(base_feats)} n_cloud_cols={len(cloud_cols)}", flush=True)

    res = []
    res.append(evaluate("baseline (NB feats)", df[base_feats], y, g, nbr,
                        args.honest_nbr, args.n_splits, args.fast))
    res.append(evaluate("+cloud plane", df[all_feats], y, g, nbr,
                        args.honest_nbr, args.n_splits, args.fast))

    print("\n" + "=" * 60)
    b, c = res[0], res[1]
    print(f"{'':22s} {'pooled':>8} {'honest':>8}")
    print(f"{'baseline (NB feats)':22s} {b['pooled']:>8.4f} {b['honest']:>8.4f}")
    print(f"{'+cloud plane':22s} {c['pooled']:>8.4f} {c['honest']:>8.4f}")
    print(f"{'delta':22s} {c['pooled']-b['pooled']:>+8.4f} {c['honest']-b['honest']:>+8.4f}")
    pd.DataFrame(res).to_csv(HERE / "results.csv", index=False)
    print(f"[saved] {HERE/'results.csv'}")


if __name__ == "__main__":
    main()
