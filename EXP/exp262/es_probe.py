"""留保2 検証: early stopping が早すぎたのかを、単一 fold の完全な valid 曲線で判定する.

v3base fold2 は best_iter=177 で止まったが、同一 fold split で v4 は 3995、yiyu は 3925 まで
伸びている。patience=200 が雑音の一時的な悪化で誤発火した(premature stop)のか、
それとも fold2 は v3base の特徴集合では本当に 177 で頭打ちなのかを切り分ける。

やること: 指定 fold のみを、early stopping 無し(= n_estimators 固定)で回し、
全イテレーションの valid RMSE を CSV に落とす。曲線を見れば
  - 177 付近が真の大域最小 -> ES は正しかった
  - 一旦上がって後で下がる -> ES が早すぎた(patience 不足)
が確定する。副産物として「固定 n_estimators を選ぶならいくつが妥当か」も曲線から読める。
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

import train_modelb as T


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="v3base")
    p.add_argument("--fold", type=int, default=2)
    p.add_argument("--n-estimators", type=int, default=4000)
    p.add_argument("--out", type=Path,
                   default=Path(__file__).parent / "artifacts" / "diag" / "es_probe")
    args_probe = p.parse_args()

    # train_modelb の既定引数一式を借りる（sidecar パス解決や alias 解決を再利用するため）
    a = T.parse_args(["--features", args_probe.features, "--n-jobs", "6"])
    a.n_estimators = args_probe.n_estimators
    a.early_stopping = 0  # ES 無効

    out_dir = args_probe.out / f"{args_probe.features}_fold{args_probe.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    work, feats, _meta = T.build_matrix(a)
    y = work["target"].to_numpy(np.float32)
    groups = work["well"].astype(str).to_numpy()
    nrow, ncol = len(work), len(feats)
    print(f"[probe] rows={nrow:,} feats={ncol}", flush=True)

    mm_path = out_dir / "_X.f32.memmap"
    xv = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(nrow, ncol), order="C")
    cols = [work[c].to_numpy(np.float32, copy=False) for c in feats]
    CH = 262_144
    for s in range(0, nrow, CH):
        e = min(s + CH, nrow)
        block = np.empty((e - s, ncol), dtype=np.float32)
        for j, cv in enumerate(cols):
            block[:, j] = cv[s:e]
        m = ~np.isfinite(block)
        if m.any():
            block[m] = np.nan
        xv[s:e] = block
        del block, m
    del cols
    xv.flush()
    del work
    gc.collect()

    splits = list(GroupKFold(n_splits=int(a.n_splits)).split(np.arange(nrow), y, groups))
    tr, va = splits[args_probe.fold - 1]
    print(f"[probe] fold={args_probe.fold} n_train={len(tr):,} n_val={len(va):,}", flush=True)

    params = T.lgb_params(int(a.seed), a)
    params.pop("n_estimators", None)
    params.pop("random_state", None)
    params["seed"] = int(a.seed) + args_probe.fold  # 本走行と同一 seed
    params["num_threads"] = int(a.n_jobs)

    xtr = xv[tr]
    dtr = lgb.Dataset(xtr, label=y[tr], params=params, feature_name=list(feats),
                      free_raw_data=True)
    dtr.construct()
    del xtr
    gc.collect()
    xva = xv[va]
    dva = lgb.Dataset(xva, label=y[va], reference=dtr, params=params,
                      feature_name=list(feats), free_raw_data=True)
    dva.construct()
    gc.collect()

    curve: list[tuple[int, float]] = []

    def rec(env):
        for _name, _metric, val, _ in env.evaluation_result_list:
            curve.append((env.iteration + 1, float(val)))

    t0 = time.time()
    booster = lgb.train(
        params, dtr, num_boost_round=int(args_probe.n_estimators),
        valid_sets=[dva], valid_names=["val"],
        callbacks=[rec, lgb.log_evaluation(200)],
    )
    el = time.time() - t0
    print(f"[probe] trained {args_probe.n_estimators} rounds in {el:.0f}s", flush=True)

    arr = np.array(curve, dtype=np.float64)
    np.savetxt(out_dir / "val_curve.csv", arr, delimiter=",", header="iter,val_rmse",
               comments="", fmt=["%d", "%.6f"])

    best_i = int(arr[np.argmin(arr[:, 1]), 0])
    best_v = float(arr[:, 1].min())
    # patience=200 で ES を掛けたら何処で止まったかを曲線から再現する
    es_stop, es_best_i, es_best_v = None, None, None
    run_best_v, run_best_i, since = np.inf, 0, 0
    for it, v in arr:
        if v < run_best_v:
            run_best_v, run_best_i, since = v, int(it), 0
        else:
            since += 1
            if since >= 200 and es_stop is None:
                es_stop, es_best_i, es_best_v = int(it), run_best_i, float(run_best_v)
    res = {
        "features": args_probe.features, "fold": args_probe.fold,
        "n_estimators": int(args_probe.n_estimators), "elapsed_s": round(el, 1),
        "global_best_iter": best_i, "global_best_rmse": round(best_v, 6),
        "simulated_es200_stop_iter": es_stop,
        "simulated_es200_best_iter": es_best_i,
        "simulated_es200_best_rmse": None if es_best_v is None else round(es_best_v, 6),
        "premature_stop_cost": (None if es_best_v is None
                                else round(es_best_v - best_v, 6)),
        "rmse_at": {str(k): round(float(arr[arr[:, 0] == k, 1][0]), 6)
                    for k in (100, 200, 400, 800, 1200, 1600, 2000, 2500, 3000, 3500, 4000)
                    if (arr[:, 0] == k).any()},
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)

    del booster, dtr, dva, xva
    gc.collect()
    try:
        mm_path.unlink()
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
