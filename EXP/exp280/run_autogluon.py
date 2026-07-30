#!/usr/bin/env python3
"""exp280 STEP2 — geo_v5na と同一の411特徴に AutoGluon をかけ「この特徴量での天井」を測る。

★リーク回避の設計(AutoGluon 1.5.0 の実装を直接確認して確定):
  - AutoGluon 1.5.0 には **groups / GroupKFold が存在しない**(fit の全引数・コードベースを確認済)。
    → 内部検証を井単位にする唯一の手段は **tuning_data(明示的な井グループ・ホールドアウト)**。
  - presets の実装確認: best/high/good_quality は **auto_stack=True**(bagging+stacking)で、
    内部 k-fold が**行ランダム分割**になる。TVT は井内ほぼ一定なので、行ランダム分割は
    同一井の行が内部 train/val に跨り**井のレベルが漏れる**。→ **bagging/stacking は使わない**。
  - **medium_quality は auto_stack=False**(ホールドアウト方式)。ここに井グループ tuning_data を
    与えるのが唯一のリークフリー構成。num_bag_folds=0 / num_stack_levels=0 を明示。

★外側は exp276 と同一の geo_kmeans 5fold(foldmap_geo.json)。honest OOF の pooled RMSE を
  geo_v5na(LGBM, 6.7735)と**同一土俵**で比較する。

★行の間引き(--stride): 行は井内で強相関(TVT ほぼ一定)なので学習行を間引いてもほぼ情報を失わない。
  メモリ(全行 411列で 6.2GB、AutoGluon は複数モデルがコピーを作る)対策。**評価は常に全行**。
  公平性のため `--lgb-control` で **同一間引きの LightGBM 対照**も回せる(間引きの影響を切り分ける)。

使い方:
  V=EXP/exp280/.venv/bin/python
  $V EXP/exp280/run_autogluon.py --smoke                 # 1fold・短時間・強間引きで配線確認
  $V EXP/exp280/run_autogluon.py --time-limit 3600       # 本番(5fold)
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
N_FOLDS = 5
PERSISTENCE = 15.9099
REF = {"geo_v5na(LGBM 411特徴)": 6.7735, "geo線形ブレンド": 6.8073,
       "exp265 anchor単体": 6.8087, "persistence": 15.9099}
# ★geo_v5na(同じ411特徴の LGBM)の **fold 別** val RMSE。geo fold 0..4 に対応
#   (exp276 の学習ログは fold を 1..5 と表示しているので +1 ずれに注意)
REF_FOLD = {0: 7.3709, 1: 6.2222, 2: 5.6158, 3: 7.5675, 4: 6.9020}


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def load_dump():
    meta = json.loads((ART / "meta.json").read_text())
    feats = meta["feats"]
    n, k = meta["nrow"], meta["ncol"]
    X = np.memmap(ART / "X.f32.memmap", dtype=np.float32, mode="r", shape=(n, k), order="C")
    y = np.load(ART / "y.npy")
    well = np.load(ART / "well.npy", allow_pickle=True).astype(str)
    fold = np.load(ART / "fold.npy")
    assert len(y) == len(well) == len(fold) == n and len(feats) == k == 411
    per = rmse(y, np.zeros(n))
    assert abs(per - PERSISTENCE) < 1e-3, f"集計が壊れている: persistence={per}"
    print(f"[load] rows={n:,} feats={k} wells={len(set(well))} persistence={per:.4f} OK", flush=True)
    return X, y, well, fold, feats


def make_df(X, y, rows, feats) -> pd.DataFrame:
    """memmap の指定行から DataFrame を作る(float32 のまま)。"""
    df = pd.DataFrame(np.asarray(X[rows], dtype=np.float32), columns=feats)
    df["target"] = y[rows].astype(np.float32)
    return df


def inner_split_by_well(well_tr: np.ndarray, tune_frac: float, seed: int):
    """train 側を **井単位** で fit / tuning に分ける(行分割は絶対にしない)。"""
    uw = np.unique(well_tr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uw))
    n_tune = max(1, int(round(len(uw) * tune_frac)))
    tune_wells = set(uw[perm[:n_tune]])
    is_tune = np.fromiter((w in tune_wells for w in well_tr), bool, len(well_tr))
    return ~is_tune, is_tune, len(uw) - n_tune, n_tune


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=int, default=3600, help="1 fold あたりの AutoGluon 秒数")
    ap.add_argument("--stride", type=int, default=3, help="学習行の間引き(1=全行)。評価は常に全行")
    ap.add_argument("--tune-frac", type=float, default=0.2, help="train 側から井単位で取る内部検証割合")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="回す fold(既定=全部)")
    ap.add_argument("--smoke", action="store_true", help="1fold・600s・stride8 の配線確認")
    ap.add_argument("--preset", default="medium_quality",
                    help="★auto_stack=False のものだけ安全(best/high/good は内部bagging行ランダム=リーク)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--keep-models", action="store_true", help="fold ごとの predictor を残す(既定は削除)")
    a = ap.parse_args()
    if a.smoke:
        a.time_limit, a.stride, a.folds = 600, 8, [0]
        a.tag = a.tag or "smoke"
    tag = a.tag or f"ag_{a.preset}_t{a.time_limit}_s{a.stride}"
    outdir = HERE / "runs" / tag
    outdir.mkdir(parents=True, exist_ok=True)

    from autogluon.tabular import TabularPredictor

    X, y, well, fold, feats = load_dump()
    n = len(y)
    folds = a.folds if a.folds is not None else list(range(N_FOLDS))

    oof = np.full(n, np.nan, np.float32)
    rows_info, boards = [], {}
    t_all = time.time()

    for f in folds:
        t0 = time.time()
        va = np.flatnonzero(fold == f)
        tr = np.flatnonzero(fold != f)
        # ---- 内部検証は必ず井単位 ----
        fit_m, tune_m, n_fit_w, n_tune_w = inner_split_by_well(well[tr], a.tune_frac, a.seed + f)
        tr_fit_all, tr_tune_all = tr[fit_m], tr[tune_m]
        # ★学習行のみ間引き(評価は全行)
        tr_fit = tr_fit_all[:: a.stride]
        tr_tune = tr_tune_all[:: a.stride]
        # 井が train/tune に跨っていないことを assert(リーク検知)
        assert not (set(well[tr_fit]) & set(well[tr_tune])), "内部 fit/tune に同一井が跨っている"
        assert not (set(well[tr]) & set(well[va])), "外側 train/val に同一井が跨っている"

        print(f"\n{'='*70}\n[fold {f}] fit={len(tr_fit):,}行/{n_fit_w}井  "
              f"tune={len(tr_tune):,}行/{n_tune_w}井  val={len(va):,}行/{len(set(well[va]))}井  "
              f"(stride={a.stride})", flush=True)

        fit_df = make_df(X, y, tr_fit, feats)
        tune_df = make_df(X, y, tr_tune, feats)
        pdir = outdir / f"predictor_fold{f}"
        pred = TabularPredictor(label="target", problem_type="regression",
                                eval_metric="root_mean_squared_error", path=str(pdir), verbosity=2)
        pred.fit(
            train_data=fit_df, tuning_data=tune_df,
            presets=a.preset,
            time_limit=a.time_limit,
            # ★bagging/stacking を明示的に無効化(内部 k-fold は行ランダム=リークになるため)
            num_bag_folds=0, num_stack_levels=0,
            # 300万行級で非現実的/メモリ過大なモデルを除外。
            # ★キー名は ag_model_registry の ag_key(GBM/CAT/XGB/NN_TORCH/FASTAI/KNN/RF/XT)。
            #   FASTAI は本環境の fastai×torch 不整合で必ず失敗する(smoke で確認)ので最初から外す。
            #   ("NN_FASTAI" は誤り。効かずに毎 fold ~15s を無駄にする)
            excluded_model_types=["KNN", "RF", "XT", "FASTAI"],
            num_cpus=6,
        )
        del fit_df, tune_df
        gc.collect()

        lb = pred.leaderboard(silent=True)
        boards[f] = lb.to_dict("records")
        # 予測(全 val 行)
        va_df = make_df(X, y, va, feats).drop(columns=["target"])
        p = pred.predict(va_df).to_numpy(np.float32)
        del va_df
        gc.collect()
        oof[va] = p
        r = rmse(y[va], p)
        best_internal = float(lb["score_val"].max()) if "score_val" in lb else np.nan
        rows_info.append({"fold": int(f), "rmse": r, "n_val": int(len(va)),
                          "best_model": str(lb.iloc[0]["model"]),
                          "internal_val_rmse": abs(best_internal),
                          "n_models": int(len(lb)), "sec": round(time.time() - t0, 1)})
        ref = REF_FOLD.get(int(f))
        rows_info[-1]["lgbm_ref"] = ref
        rows_info[-1]["vs_lgbm"] = (r - ref) if ref else None
        print(f"[fold {f}] ★val RMSE={r:.4f}  (LGBM同fold {ref:.4f} → {r-ref:+.4f})  "
              f"best={lb.iloc[0]['model']}  内部val={abs(best_internal):.4f}  "
              f"models={len(lb)}  ({time.time()-t0:.0f}s)", flush=True)
        # ★リーク診断は「同一 fold の LGBM 参照値」と比べる。
        #   内部val と外側val の差は fold 難易度差(geo fold0 は最難)で普通に 1ft 以上開くので、
        #   単純な閾値では誤検知する(smoke で確認済)。外側val が LGBM を大きく下回ったら疑う。
        if ref and r < ref - 0.8:
            print(f"  ⚠ 外側val({r:.3f}) が同fold LGBM({ref:.3f})を 0.8ft 以上下回った"
                  f" = 分割/整列のリークを疑え", flush=True)

        del pred
        gc.collect()
        if not a.keep_models:
            shutil.rmtree(pdir, ignore_errors=True)

    done = np.flatnonzero(~np.isnan(oof))
    pooled = rmse(y[done], oof[done]) if len(done) else float("nan")
    full = len(done) == n
    print(f"\n{'='*70}\n=== exp280 AutoGluon ({tag}) ===", flush=True)
    print(pd.DataFrame(rows_info).to_string(index=False), flush=True)
    print(f"\npooled RMSE({'773 honest OOF' if full else f'{len(done):,}行のみ'}) = {pooled:.4f}", flush=True)
    if full:
        print("参考(同一 geo fold):", flush=True)
        for k2, v in REF.items():
            print(f"   {k2:24s} {v:.4f}   → AutoGluon {pooled - v:+.4f}", flush=True)

    np.savez_compressed(outdir / "oof.npz", oof=oof, y=y, well=well, fold=fold)
    json.dump({"tag": tag, "preset": a.preset, "time_limit": a.time_limit, "stride": a.stride,
               "tune_frac": a.tune_frac, "folds": folds, "pooled_rmse": pooled, "complete": bool(full),
               "per_fold": rows_info, "ref": REF, "leaderboards": boards,
               "total_sec": round(time.time() - t_all, 1)},
              open(outdir / "result.json", "w"), indent=1, default=float)
    print(f"\nsaved -> {outdir}/ (oof.npz, result.json)  total {time.time()-t_all:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
