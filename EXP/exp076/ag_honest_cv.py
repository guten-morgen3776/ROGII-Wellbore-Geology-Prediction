"""
exp076 — AutoGluon(AutoML)で「多数モデル学習 → honest CV → 最適アンサンブル探索」。
この手法(combined特徴 + GBDT)の限界を AutoML で測る。

★honest CV の鉄則(CLAUDE.md): AutoGluon の内部ランダムCVに採点を任せない。
  **外側 typewell-group 5-fold**(exp071/072/075 と同一 fmap_tw = combiner 'tw' protocol)で
  held-out fold を完全に分離して OOF を作り、773井プール RMSE を算出する。
  → 単一HGB(exp075 combined_top40=10.4373 / top50=10.4059)と**同一土俵で直接比較**できる。
  各 fold 内で AutoGluon は自前の bagging+stacking+weighted-ensemble を構築(=多数モデル&最適アンサンブル探索)。
  内側 bagging が random fold でも、外側 test fold の井は学習に一切出ない → 外側 OOF は honest。

評価 = 単体 raw ΔTVT RMSE / apply_pp(α1/τ85/wpf.09)後 pooled RMSE。
出力 = OOF, per-fold leaderboard(どのモデル/アンサンブルが効いたか), results, plot。

usage:
  # 論理検証(autogluon不要, 単一HGBで harness が exp075 を再現するか)
  python3 EXP/exp076/ag_honest_cv.py --model hgb --features EXP/exp075/exp075_train_top40.parquet
  # 本番(Kaggle 等, autogluon)
  python3 EXP/exp076/ag_honest_cv.py --model autogluon --features EXP/exp076/exp076_features.parquet \
      --stride 4 --time_limit 3600 --presets best_quality
"""
import os, sys, time, json, argparse, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PP = dict(alpha=1.0, tau=85.0, w_pf=0.09)
K = 5
NON_FEAT = ("well", "typewell_group", "target", "last_known_tvt", "id", "fold")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def apply_pp(md_since, model_delta, pf_delta, alpha, tau, w_pf):
    d = model_delta * (1 - w_pf) + pf_delta * w_pf
    d = d * (1.0 - np.exp(-np.maximum(md_since, 0.0) / tau))
    return d * alpha


def make_tw_folds(df):
    """typewell-group 5-fold(combiner 'tw' = group-rank modulo)。
    df に typewell_group 列があれば使用、無ければ combiner から well→group を取得(ローカル)。"""
    if "typewell_group" in df.columns:
        g_per_well = df.groupby("well")["typewell_group"].first()
        gmap = dict(zip(g_per_well.index, g_per_well.values))
    else:
        sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))
        import combiner as C
        grp = pd.read_csv(C.GRP)[["wid", "typewell_group"]]
        gmap = {w: int(g) for w, g in zip(grp.wid, grp.typewell_group)}
        gmap = {w: gmap.get(w, -1) for w in df["well"].unique()}
    groups = sorted(set(int(gmap.get(w, -1)) for w in df["well"].unique()))
    gfold = {g: i % K for i, g in enumerate(groups)}
    fold_per_well = {w: gfold[int(gmap.get(w, -1))] for w in df["well"].unique()}
    return df["well"].map(fold_per_well).to_numpy(), len(groups)


def fit_predict_hgb(Xtr, ytr, wtr, Xte):
    """skeleton 検証用: exp071 流の warm_start well-holdout 早停止 単一HGB。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(0)
    uw = np.unique(wtr); es = set(rng.choice(uw, max(1, len(uw) // 10), replace=False))
    em = np.isin(wtr, np.array(list(es)))
    HGB = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
               l2_regularization=10.0, max_bins=255, random_state=0)
    m = HistGradientBoostingRegressor(warm_start=True, max_iter=50, early_stopping=False, **HGB)
    best, bit, bad, it = np.inf, 50, 0, 50
    while it <= 1500:
        m.max_iter = it; m.fit(Xtr[~em], ytr[~em])
        r = np.sqrt(np.mean((m.predict(Xtr[em]) - ytr[em]) ** 2))
        if r < best - 1e-4: best, bit, bad = r, it, 0
        else:
            bad += 1
            if bad >= 3: break
        it += 50
    mf = HistGradientBoostingRegressor(max_iter=bit, early_stopping=False, **HGB).fit(Xtr, ytr)
    return mf.predict(Xte), {"model": "single_HGB", "best_iter": bit}


def fit_predict_autogluon(train_df, test_X, feats, tag, time_limit, presets):
    """AutoGluon: 多数モデル+bagging+stacking+weighted-ensemble。leaderboard を返す。"""
    from autogluon.tabular import TabularPredictor
    path = os.path.join(HERE, f"ag_{tag}")
    predictor = TabularPredictor(label="target", eval_metric="root_mean_squared_error",
                                 path=path, problem_type="regression")
    predictor.fit(train_df[feats + ["target"]], presets=presets, time_limit=time_limit,
                  num_bag_folds=8, num_stack_levels=1, verbosity=2)
    pred = predictor.predict(test_X[feats]).to_numpy()
    try:
        lb = predictor.leaderboard(silent=True)          # AutoGluon <1.2
    except TypeError:
        lb = predictor.leaderboard(display=False)         # AutoGluon >=1.2
    try:
        best = str(predictor.model_best)
    except Exception:
        best = str(predictor.get_model_best())
    cols = [c for c in ("model", "score_val") if c in lb.columns]
    info = {"best_model": best, "leaderboard": lb[cols].to_dict("records")}
    return pred, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hgb", choices=["hgb", "autogluon"])
    ap.add_argument("--features", default=os.path.join(HERE, "exp076_features.parquet"))
    ap.add_argument("--stride", type=int, default=1, help="train行のper-井間引き(評価は常に全点)")
    ap.add_argument("--time_limit", type=int, default=3600, help="autogluon fold毎秒")
    ap.add_argument("--presets", default="best_quality")
    ap.add_argument("--out_tag", default=None)
    args = ap.parse_args()
    tag = args.out_tag or args.model

    log(f"loading {args.features} ...")
    df = pd.read_parquet(args.features)
    feats = [c for c in df.columns if c not in NON_FEAT]
    tgt = df["target"].to_numpy(np.float64)
    well = df["well"].to_numpy().astype(str)
    md_since = df["md_since"].to_numpy(np.float64)
    pf_delta = df["pf_ancc_delta"].to_numpy(np.float64)
    log(f"rows={len(df):,} feats={len(feats)} flat(ΔTVT rms)={np.sqrt(np.mean(tgt**2)):.4f} (exp001=15.9099)")

    folds, ngroups = make_tw_folds(df)
    log(f"typewell groups={ngroups}  fold sizes={[int((folds==f).sum()) for f in range(K)]}")

    oof = np.zeros(len(df), np.float64)
    leaderboards = {}
    for f in range(K):
        t0 = time.time()
        te = np.where(folds == f)[0]; tr = np.where(folds != f)[0]
        tr_sub = tr[::args.stride] if args.stride > 1 else tr
        log(f"fold{f}: train={len(tr_sub):,}(stride{args.stride}) test={len(te):,} ...")
        if args.model == "hgb":
            Xtr = df.iloc[tr_sub][feats].to_numpy(np.float32)
            pred, info = fit_predict_hgb(Xtr, tgt[tr_sub], well[tr_sub],
                                         df.iloc[te][feats].to_numpy(np.float32))
        else:
            pred, info = fit_predict_autogluon(df.iloc[tr_sub], df.iloc[te], feats,
                                               f"{tag}_fold{f}", args.time_limit, args.presets)
        oof[te] = pred
        leaderboards[f] = info
        raw_f = np.sqrt(np.mean((pred - tgt[te]) ** 2))
        log(f"  fold{f} done: raw RMSE(test)={raw_f:.4f} ({time.time()-t0:.0f}s) {info.get('best_model', info.get('model'))}")

    raw = float(np.sqrt(np.mean((oof - tgt) ** 2)))
    d = apply_pp(md_since, oof, pf_delta, **PP)
    pp = float(np.sqrt(np.mean((d - tgt) ** 2)))
    log(f"\n=== {args.model} honest tw-fold OOF: raw ΔTVT RMSE={raw:.4f}  | apply_pp={pp:.4f} ===")
    log(f"  比較: 単一HGB combined_top40=10.4373 / top50=10.4059 (exp075)")

    np.savez_compressed(os.path.join(HERE, f"oof_{tag}.npz"), oof=oof, d=d, raw=raw, pp=pp)
    json.dump(leaderboards, open(os.path.join(HERE, f"leaderboard_{tag}.json"), "w"), indent=1, default=str)
    res = dict(model=args.model, features=os.path.basename(args.features), n_feats=len(feats),
               stride=args.stride, presets=args.presets, raw_rmse=raw, pp_rmse=pp)
    pd.DataFrame([res]).to_csv(os.path.join(HERE, f"result_{tag}.csv"), index=False)
    log(f"saved oof_{tag}.npz / leaderboard_{tag}.json / result_{tag}.csv")


if __name__ == "__main__":
    main()
