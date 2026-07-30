#!/usr/bin/env python3
"""exp280 STEP2' — geo_v5na と同一411特徴に AutoGluon を **井グループ bagging** でかける(本命)。

★AutoGluon 1.5.0 の groups は `TabularPredictor(...)` の **コンストラクタ引数**(fit ではない)。
  指定すると cv_splitter が **LeaveOneGroupOut** になり n_splits = ユニークグループ数
  (autogluon/common/utils/cv_splitter.py `_get_splitter_cls`)。
  → **残り4つの geo fold id を inner_fold として渡す** = 内側 bagging も井単位・地理クラスタ単位になり、
     bagging + weighted ensemble を **リークなしで**使える。
  (run_autogluon.py は groups を使わない tuning_data 版 = bagging 無しの対照)

外側は exp276 と同一の geo_kmeans 5fold。honest OOF の pooled RMSE を geo_v5na(LGBM, 6.7735)と同一土俵で比較。

★この実験が返すのは「凍結した AG 設定下での honest pooled RMSE」= **天井の下界**であって天井そのものではない。

使い方:
  V=EXP/exp280/.venv/bin/python
  $V EXP/exp280/run_ag_groups.py --smoke                 # 1fold・GBMのみ・短時間で配線確認
  $V EXP/exp280/run_ag_groups.py --time-limit 3600       # 本命(5fold)
  $V EXP/exp280/run_ag_groups.py --no-groups --folds 0   # 陽性対照(groups無し=行ランダム内部分割)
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
PERSISTENCE = 15.9099
FOLD_SIZES = [733914, 739998, 774283, 780194, 755600]
# geo_v5na(同一411特徴の LGBM)の fold 別 val RMSE(geo fold 0..4)
REF_FOLD = {0: 7.3709, 1: 6.2222, 2: 5.6158, 3: 7.5675, 4: 6.9015}
REF = {"persistence": 15.9099, "geo_v4(弱anchor)": 7.4242, "exp265 anchor単体": 6.8087,
       "geo線形ブレンド": 6.8073, "geo_v5na(LGBM 411特徴)": 6.7735}

HP_SMOKE = {"GBM": [{}]}
HP_MAIN = {
    "GBM": [{},
            {"extra_trees": True, "ag_args": {"name_suffix": "XT"}},
            {"learning_rate": 0.03, "num_leaves": 128, "feature_fraction": 0.9,
             "min_data_in_leaf": 20, "ag_args": {"name_suffix": "Large"}}],
    "CAT": {"iterations": 3000},
    "XGB": {},
    "NN_TORCH": {"max_batch_size": 4096, "num_epochs": 30},
}
# 300万行級で非現実的 / 本環境で壊れる / 巨大基盤モデルを除外(ag_key は ag_model_registry 準拠)
EXCLUDE = ["KNN", "RF", "XT", "FASTAI", "GBM_PREP", "TABPFNMIX", "TABICL", "MITRA",
           "TABDPT", "REALMLP", "TABM", "FT_TRANSFORMER", "EBM", "AG_AUTOMM"]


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
    assert (n, k) == (3783989, 411), f"形状不一致 {(n, k)}"
    assert len(y) == len(well) == len(fold) == n and len(feats) == k
    assert len(set(feats)) == 411 and len(set(well)) == 773
    got = [int((fold == f).sum()) for f in range(5)]
    assert got == FOLD_SIZES, f"fold 行数不一致 {got}"
    per = rmse(y, np.zeros(n))
    assert abs(per - PERSISTENCE) < 1e-3, f"集計が壊れている persistence={per}"
    wf = pd.DataFrame({"w": well, "f": fold}).groupby("w")["f"].nunique()
    assert int(wf.max()) == 1, "井が複数 fold に跨っている"
    wid = pd.factorize(well)[0]
    assert bool(np.all(np.diff(wid) >= 0)), "well が連続ブロックでない"
    print(f"[gate] rows={n:,} feats={k} wells=773 persistence={per:.4f} fold={got} OK", flush=True)
    return X, y, well, fold, feats, wid


def stride_mask(wid: np.ndarray, k: int) -> np.ndarray:
    """行を等間隔で間引く。井ごとに位相をずらして MD カバレッジを保つ(ランダム抽出は使わない)。"""
    if k <= 1:
        return np.ones(len(wid), bool)
    _, start, cnt = np.unique(wid, return_index=True, return_counts=True)
    pos = np.arange(len(wid)) - np.repeat(start, cnt)
    phase = (wid % k).astype(np.int64)
    return ((pos + phase) % k) == 0


def make_df(X, y, rows, feats, with_label=True) -> pd.DataFrame:
    df = pd.DataFrame(np.asarray(X[rows], dtype=np.float32), columns=feats)
    assert (df.dtypes == np.float32).all(), "float64 混入(AG のメモリ見積りが効かない)"
    if with_label:
        df["target"] = y[rows].astype(np.float32)
    return df.reset_index(drop=True)


def fit_one_fold(f, X, y, well, fold, feats, wid, a, outdir):
    from autogluon.tabular import TabularPredictor
    from autogluon.features.generators import IdentityFeatureGenerator

    t0 = time.time()
    va = np.flatnonzero(fold == f)
    tr = np.flatnonzero(fold != f)
    assert not (set(well[tr]) & set(well[va])), "外側 train/val に同一井"

    keep = stride_mask(wid, a.stride)
    tr_sub = tr[keep[tr]]
    inner = fold[tr_sub].astype(np.int32)      # ★残り4つの geo fold id = 内側グループ
    assert len(np.unique(inner)) == 4, f"inner group 数が4でない: {np.unique(inner)}"
    for g in np.unique(inner):                 # groups の意味を自分で検算
        assert not (set(well[tr_sub[inner == g]]) & set(well[tr_sub[inner != g]])), \
            f"内側 fold {g} に井が跨っている"

    tr_df = make_df(X, y, tr_sub, feats)
    if not a.no_groups:
        tr_df["inner_fold"] = inner            # groups 列は train_data にのみ
    print(f"[fold {f}] train={len(tr_df):,}行/{len(set(well[tr_sub]))}井(stride={a.stride}) "
          f"val={len(va):,}行/{len(set(well[va]))}井 mem={tr_df.memory_usage().sum()/1e9:.2f}GB",
          flush=True)

    pdir = outdir / f"predictor_fold{f}"
    P = TabularPredictor(
        label="target", problem_type="regression", eval_metric="root_mean_squared_error",
        groups=None if a.no_groups else "inner_fold",   # ★LeaveOneGroupOut になる
        path=str(pdir), verbosity=2,
        learner_kwargs={"cache_data": False},           # X.pkl(数GB/fold)を書かない
    )
    P.fit(
        train_data=tr_df,
        hyperparameters=(HP_SMOKE if a.smoke else HP_MAIN),
        presets=None,                                   # プリセットは使わない(auto_stack を避ける)
        num_bag_folds=4, num_bag_sets=1,
        num_stack_levels=a.stack_levels,
        use_bag_holdout=False,                          # "auto" は >=1e6行で True → groups と衝突
        dynamic_stacking=False,                         # 既定の holdout 分割は井非対応=リーク源
        fit_weighted_ensemble=True, refit_full=False,
        feature_generator=IdentityFeatureGenerator(),   # 411列を落とさない/型変換しない
        excluded_model_types=EXCLUDE,
        # ★macOS では AutoGluon の「利用可能メモリ」検出が極端に保守的(inactive/reclaimable を
        #   除外するため実測 11GB 空きでも 2.6-3.3GB と誤認)。比率を上げないと全モデルが無言スキップ。
        ag_args_fit={"ag.max_memory_usage_ratio": a.mem_ratio},
        ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
        time_limit=a.time_limit, num_cpus=a.num_cpus, num_gpus=0,
    )
    del tr_df
    gc.collect()

    # ---- groups が本当に効いたかを AG 内部から確認 ----
    used = list(P.features())
    assert len(used) == 411, f"AG が使った列数 {len(used)} != 411"
    assert "inner_fold" not in used, "groups 列が特徴に混入している"
    kf = getattr(P._trainer, "k_fold", None)
    print(f"[fold {f}] AG内部: k_fold={kf} features={len(used)}", flush=True)
    if not a.no_groups:
        assert kf == 4, f"内側 bag fold が 4 でない(k_fold={kf})= groups が効いていない"

    lb = P.leaderboard(silent=True)
    inner_oof = float(-lb["score_val"].max())

    pred = np.empty(len(va), np.float32)
    CH = 250_000
    for s in range(0, len(va), CH):
        e = min(s + CH, len(va))
        pred[s:e] = P.predict(make_df(X, y, va[s:e], feats, with_label=False)).to_numpy(np.float32)
        gc.collect()

    r = rmse(y[va], pred)
    ref = REF_FOLD[int(f)]
    print(f"[fold {f}] ★外側RMSE={r:.4f} (LGBM同fold {ref:.4f} → {r-ref:+.4f})  "
          f"内側OOF={inner_oof:.4f}  best={lb.iloc[0]['model']}  models={len(lb)}  "
          f"({time.time()-t0:.0f}s)", flush=True)
    if r < ref - 0.8:
        print("  ⚠⚠ 同fold LGBM を 0.8ft 以上下回った = リーク監査へ", flush=True)

    info = {"fold": int(f), "rmse": r, "inner_oof_rmse": inner_oof, "lgbm_ref": ref,
            "vs_lgbm": r - ref, "best_model": str(lb.iloc[0]["model"]), "n_models": int(len(lb)),
            "k_fold": kf, "n_train": int(len(tr_sub)), "n_val": int(len(va)),
            "sec": round(time.time() - t0, 1), "leaderboard": lb.to_dict("records")}
    del P
    gc.collect()
    if not a.keep_models:
        shutil.rmtree(pdir, ignore_errors=True)
    return va, pred, info


def fit_deploy(X, y, well, fold, feats, wid, a, outdir):
    """★提出用: 全773井で学習し predictor を保存する(held-out 無し)。"""
    from autogluon.tabular import TabularPredictor
    from autogluon.features.generators import IdentityFeatureGenerator

    t0 = time.time()
    keep = stride_mask(wid, a.stride)
    rows = np.flatnonzero(keep)
    inner = fold[rows].astype(np.int32)         # 5つの geo fold = 内側グループ
    assert len(np.unique(inner)) == 5, f"inner group 数が5でない: {np.unique(inner)}"
    for g in np.unique(inner):
        assert not (set(well[rows[inner == g]]) & set(well[rows[inner != g]])), \
            f"内側 fold {g} に井が跨っている"

    df = make_df(X, y, rows, feats)
    df["inner_fold"] = inner
    print(f"[deploy] train={len(df):,}行/{len(set(well[rows]))}井(stride={a.stride}) "
          f"mem={df.memory_usage().sum()/1e9:.2f}GB", flush=True)

    pdir = outdir / "predictor_deploy"
    P = TabularPredictor(label="target", problem_type="regression",
                         eval_metric="root_mean_squared_error", groups="inner_fold",
                         path=str(pdir), verbosity=2)
    P.fit(train_data=df, hyperparameters=(HP_SMOKE if a.smoke else HP_MAIN), presets=None,
          num_bag_folds=5, num_bag_sets=1, num_stack_levels=a.stack_levels,
          use_bag_holdout=False, dynamic_stacking=False,
          fit_weighted_ensemble=True, refit_full=False,
          feature_generator=IdentityFeatureGenerator(), excluded_model_types=EXCLUDE,
          ag_args_fit={"ag.max_memory_usage_ratio": a.mem_ratio},
          ag_args_ensemble={"fold_fitting_strategy": "sequential_local"},
          time_limit=a.time_limit, num_cpus=a.num_cpus, num_gpus=0)
    del df
    gc.collect()
    used = list(P.features())
    assert len(used) == 411 and "inner_fold" not in used
    kf = getattr(P._trainer, "k_fold", None)
    assert kf == 5, f"内側 bag fold が 5 でない(k_fold={kf})"
    lb = P.leaderboard(silent=True)
    print(f"[deploy] k_fold={kf} models={len(lb)} best={lb.iloc[0]['model']} "
          f"内部OOF={-lb['score_val'].max():.4f} ({time.time()-t0:.0f}s)", flush=True)
    return {"k_fold": kf, "n_models": int(len(lb)), "best_model": str(lb.iloc[0]["model"]),
            "inner_oof_rmse": float(-lb["score_val"].max()), "n_train": int(len(rows)),
            "sec": round(time.time() - t0, 1), "leaderboard": lb.to_dict("records")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=int, default=3600)
    ap.add_argument("--stride", type=int, default=4, help="学習行の間引き(1=全行)。評価は常に全行")
    ap.add_argument("--stack-levels", type=int, default=0)
    ap.add_argument("--mem-ratio", type=float, default=3.0,
                    help="ag.max_memory_usage_ratio。macOS の available 過小評価を補正する")
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--num-cpus", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-groups", action="store_true", help="陽性対照: 内部を行ランダム分割にする")
    ap.add_argument("--keep-models", action="store_true")
    ap.add_argument("--deploy", action="store_true",
                    help="★提出用: 全773井で1本学習(groups=5 geo fold)。モデルを保存し OOF は作らない")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.smoke:
        a.time_limit, a.stride, a.folds = 900, 8, [0]
        a.tag = a.tag or "grp_smoke"
    tag = a.tag or (f"grp{'_nogrp' if a.no_groups else ''}_s{a.stride}_t{a.time_limit}")
    outdir = HERE / "runs" / tag
    outdir.mkdir(parents=True, exist_ok=True)

    X, y, well, fold, feats, wid = load_dump()
    n = len(y)
    folds = a.folds if a.folds is not None else list(range(5))
    oof = np.full(n, np.nan, np.float32)
    infos = []
    t_all = time.time()

    if a.deploy:
        # ★提出用: held-out を作らず全773井で学習。内側 bagging は 5つの geo fold(LeaveOneGroupOut)
        a.keep_models = True
        info = fit_deploy(X, y, well, fold, feats, wid, a, outdir)
        json.dump({"tag": tag, "deploy": True, "stride": a.stride,
                   "stack_levels": a.stack_levels, "info": info},
                  open(outdir / "deploy_result.json", "w"), indent=1, default=float)
        print(f"\n★deploy predictor saved -> {outdir}/predictor_deploy", flush=True)
        return 0

    for f in folds:
        va, pred, info = fit_one_fold(f, X, y, well, fold, feats, wid, a, outdir)
        oof[va] = pred
        infos.append(info)

    done = np.flatnonzero(~np.isnan(oof))
    pooled = rmse(y[done], oof[done]) if len(done) else float("nan")
    full = len(done) == n
    print(f"\n{'='*72}\n=== exp280 AutoGluon(井グループ bagging) [{tag}] ===", flush=True)
    print(pd.DataFrame([{k: v for k, v in i.items() if k != "leaderboard"} for i in infos])
          .to_string(index=False), flush=True)
    print(f"\npooled RMSE({'773 honest OOF' if full else f'{len(done):,}行のみ'}) = {pooled:.4f}",
          flush=True)
    if full:
        print("参考(全て同一 geo fold):", flush=True)
        for k2, v in REF.items():
            print(f"   {k2:24s} {v:.4f}   → AutoGluon {pooled - v:+.4f}", flush=True)

    np.savez_compressed(outdir / "oof.npz", oof=oof, y=y, well=well, fold=fold)
    json.dump({"tag": tag, "groups": not a.no_groups, "stride": a.stride,
               "time_limit": a.time_limit, "stack_levels": a.stack_levels, "folds": folds,
               "pooled_rmse": pooled, "complete": bool(full), "per_fold": infos, "ref": REF,
               "total_sec": round(time.time() - t_all, 1)},
              open(outdir / "result.json", "w"), indent=1, default=float)
    print(f"\nsaved -> {outdir}/  total {time.time()-t_all:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
