#!/usr/bin/env python3
"""exp266 — full249 LGBM を **チーム共有 typewell fold** で再学習し 773 honest CV を測る.

背景: full249 系(exp242 / exp244 / exp249 / exp262 ModelB)は yiyu 公開NB由来の
`GroupKFold(5, groups=well)` を引きずっており、valid 井の 98.1% が同じ型井・同じ油田の
井を train 側に持つ(型井リーク)。チーム方針で group key を
`docs/typewell_cv_share/typewell_group_5fold.csv` に統一したので、その分割で測り直す。

★clean A/B のために **同一ハーネス・同一セッション**で2本走らせる:
  - arm `well` … 旧 GroupKFold(groups=well)          … 対照(exp244 K249 retrain 7.9231 の再現)
  - arm `csv`  … 共有 typewell fold                  … 本線
学習レシピは exp244 run_prune.py と完全同一(= manifest.json の出荷 lightgbm_params)。
違いは fold 割当だけ。

使い方:
  VENV=EXP/exp008/.venv/bin/python
  $VENV EXP/exp266/run_refold.py --arms well csv           # 本番(1本 ~18分)
  $VENV EXP/exp266/run_refold.py --arms csv --smoke-wells 80   # 配線確認(数分)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from foldmap import audit, fold_of, groupkfold_well_fold_of  # noqa: E402

REPO = HERE.parents[1]
XY = REPO / "EXP" / "exp242" / "artifacts" / "full" / "Xy.parquet"
FEATS_JSON = REPO / "EXP" / "exp242" / "artifacts" / "full" / "features.json"
IMP = REPO / "EXP" / "exp242" / "artifacts" / "full" / "feature_importance.csv"
OUTDIR = HERE / "artifacts"

N_FOLDS = 5

# exp244 run_prune.py の BASE_PARAMS と同一(manifest.json の出荷 lightgbm_params)
BASE_PARAMS = dict(
    objective="regression", metric="rmse",
    learning_rate=0.02, n_estimators=8000, num_leaves=127,
    min_child_samples=80, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0,
    max_bin=256, verbosity=-1,
)

# 参照値(いずれも旧 GroupKFold(groups=well) 上の値。新 fold の値と直接比較してはいけない)
REF = {
    "ship_infer_exp242": 7.8770,      # 出荷5モデルで推論しただけ
    "retrain_K249_exp244": 7.9231,    # 同一レシピでローカル再学習(= arm `well` の期待値)
}


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def level_swing(well, pred, y):
    w = pd.DataFrame({"well": well, "pred": pred, "target": y})
    m = w.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    level = rmse(m["pred"].to_numpy(), m["target"].to_numpy())
    swing = rmse((w["pred"].to_numpy() - m["pred"].to_numpy()),
                 (w["target"].to_numpy() - m["target"].to_numpy()))
    return level, swing


def train_oof(xf, y, fold_row, seed0, early, n_jobs, ckpt: Path | None = None):
    """fold_row(行ごとの fold 0..4)で 5fold 再学習 → OOF.

    seed は exp244 と揃える(fold を 1..5 と数えて seed0+fold)。
    ckpt を渡すと fold ごとに途中経過を保存し、再実行時は完了済み fold をスキップする
    (2026-07-22 に PC が落ちて 2 fold 分を失ったため追加)。
    """
    oof = np.full(len(y), np.nan, np.float32)
    rows = []
    done = set()
    if ckpt is not None and ckpt.exists():
        z = np.load(ckpt, allow_pickle=True)
        oof = z["oof"].astype(np.float32)
        rows = list(json.loads(str(z["rows"])))
        done = {int(r["fold"]) for r in rows}
        print(f"  [resume] {ckpt.name} から fold {sorted(done)} を復元", flush=True)
    for f in range(N_FOLDS):
        va = np.flatnonzero(fold_row == f)
        tr = np.flatnonzero(fold_row != f)
        if f in done:
            print(f"    fold{f}: skip (済 rmse={[r for r in rows if r['fold']==f][0]['rmse']:.6f})", flush=True)
            continue
        t0 = time.time()
        model = lgb.LGBMRegressor(random_state=seed0 + f + 1, n_jobs=n_jobs, **BASE_PARAMS)
        model.fit(
            xf.iloc[tr], y[tr],
            eval_set=[(xf.iloc[va], y[va])], eval_metric="rmse",
            callbacks=[lgb.early_stopping(early, verbose=False)],
        )
        oof[va] = model.predict(xf.iloc[va], num_iteration=model.best_iteration_).astype(np.float32)
        r = rmse(y[va], oof[va])
        rows.append({"fold": f, "n_val_rows": int(len(va)), "rmse": r,
                     "best_iter": int(model.best_iteration_ or 0), "sec": round(time.time() - t0, 1)})
        print(f"    fold{f}: rmse={r:.6f} iter={rows[-1]['best_iter']} "
              f"n_val={len(va):,} ({rows[-1]['sec']:.0f}s)", flush=True)
        if ckpt is not None:
            np.savez_compressed(ckpt, oof=oof, rows=json.dumps(rows))
    rows.sort(key=lambda r: r["fold"])
    return oof, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["well", "csv"],
                    choices=["well", "csv"], help="well=旧対照 / csv=共有typewell fold(本線)")
    ap.add_argument("--k", type=int, default=249, help="gain 上位K特徴(既定249=全部)")
    ap.add_argument("--seed0", type=int, default=42)
    ap.add_argument("--early", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=8, help="CLAUDE.md: 4-8")
    ap.add_argument("--out", default="main")
    ap.add_argument("--smoke-wells", type=int, default=0, help=">0 なら先頭N井だけで配線確認")
    args = ap.parse_args()

    outdir = OUTDIR / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    feats = json.load(open(FEATS_JSON))
    if args.k < len(feats):
        ranked = pd.read_csv(IMP).sort_values("gain_mean", ascending=False)["feature"].tolist()
        assert set(ranked) == set(feats), "importance と features.json が不一致"
        feats = ranked[:args.k]

    df = pd.read_parquet(XY)
    print(f"[load] Xy={df.shape} feats={len(feats)} ({time.time()-t0:.0f}s)", flush=True)

    if args.smoke_wells:
        keep = sorted(df["well"].astype(str).unique())[:args.smoke_wells]
        df = df[df["well"].astype(str).isin(keep)].reset_index(drop=True)
        print(f"[smoke] {args.smoke_wells} 井に間引き → {df.shape}", flush=True)

    y = df["target"].to_numpy(np.float32)
    well = df["well"].astype(str).to_numpy()
    xf = df[feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    del df

    fold_maps = {}
    if "well" in args.arms:
        fold_maps["well"] = groupkfold_well_fold_of(well)
    if "csv" in args.arms:
        fold_maps["csv"] = fold_of()

    # ★既存 results.json を引き継ぐ(別セッションで走らせた arm を消さないため)
    results = {}
    rp = outdir / "results.json"
    if rp.exists():
        results = json.load(open(rp))
        print(f"[resume] 既存 results.json から arm {list(results)} を引き継ぎ", flush=True)

    for arm in args.arms:
        fmap = fold_maps[arm]
        a = audit(fmap, f"exp266/{arm}", y=None if args.smoke_wells else y, well_row=well)
        if not a["ok"] and not args.smoke_wells:
            raise SystemExit(f"🔴 fold audit FAIL ({arm})。学習を中止する。")

        fold_row = pd.Series(well).map(fmap).to_numpy()
        assert not pd.isna(fold_row).any(), f"{arm}: fold が付かない行がある"
        fold_row = fold_row.astype(np.int8)

        print(f"\n=== [arm={arm}] full249 K={len(feats)} 5fold 学習 ===", flush=True)
        ta = time.time()
        oof, frows = train_oof(xf, y, fold_row, args.seed0, args.early, args.n_jobs,
                               ckpt=outdir / f"_ckpt_{arm}.npz")
        assert np.isfinite(oof).all(), f"{arm}: OOF に NaN"
        pooled = rmse(y, oof)
        lv, sw = level_swing(well, oof, y)
        print(f"[arm={arm}] pooled 773 CV = {pooled:.6f} | level={lv:.4f} swing={sw:.4f} "
              f"({time.time()-ta:.0f}s)", flush=True)

        np.savez_compressed(outdir / f"oof_{arm}.npz",
                            well=well, target=y, oof=oof, fold=fold_row)
        results[arm] = {"pooled_rmse": pooled, "level": lv, "swing": sw,
                        "folds": frows, "audit": a, "sec": round(time.time() - ta, 1)}
        json.dump(results, open(outdir / "results.json", "w"), indent=2, default=float)

    print("\n" + "=" * 72, flush=True)
    print("=== exp266 full249 refold — 773 honest CV ===", flush=True)
    print(f"参照(いずれも旧 groups=well 上の値): 出荷推論 {REF['ship_infer_exp242']:.4f} / "
          f"exp244 K249 再学習 {REF['retrain_K249_exp244']:.4f}", flush=True)
    tab = pd.DataFrame([{"arm": k, "fold_key": "GroupKFold(groups=well) 旧対照" if k == "well" else "共有 typewell fold ★本線",
                         "pooled_rmse": v["pooled_rmse"], "level": v["level"], "swing": v["swing"],
                         "型井リーク%": round(v["audit"]["leak_pct_mean"], 1), "sec": v["sec"]}
                        for k, v in results.items()])
    print(tab.to_string(index=False), flush=True)
    if "well" in results and "csv" in results:
        d = results["csv"]["pooled_rmse"] - results["well"]["pooled_rmse"]
        print(f"\nΔ(csv − well) = {d:+.4f} ft", flush=True)
        print("★ これは「手法の優劣」ではなく**分割を変えたことによる測定値の移動**である。"
              "型井リークが 98.1%→0% になった分、CV は本来の難易度に戻る。", flush=True)
    tab.to_csv(outdir / "summary.csv", index=False)
    print(f"\nsaved {outdir}/ (results.json, summary.csv, oof_*.npz)  total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
