#!/usr/bin/env python3
"""exp248: full249(exp242 base 249特徴)に「強い level 特徴」(exp221系+geo M2/M3)を足して再学習。

exp247 の教訓: 弱い level 特徴(UPF=生GRマッチPF)は重テール井だけ改善し良い井を悪化→LB非転移。
本実験: level 精度の高い exp221(PF亜種+exp195救済, LB8.040)/geo を足せば良い井を壊さず転移するか?

variants(全て full249 出荷レシピ = LGB lr0.02 8000本 ES200, GroupKFold5, seed42+fold):
  base : 249                         (7.877 再現 = harness 整合確認)
  geo  : 249 + geo(m2/m3 drift+level)
  e221 : 249 + exp221系(f221/anchor/sel_dc/cseg/uk/exp195/winner211/combined/stiff/gate + levels)
  all  : 249 + 上記すべて(18列)

各 variant の OOF を保存 → 別スクリプト diag.py で best-level-52 代理の転移予測 + 推定LB。

  EXP/exp008/.venv/bin/python EXP/exp248/run.py --variants base geo e221 all
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
XY = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
LF = REPO / "EXP/exp248/artifacts/level_feats.parquet"
OUT = REPO / "EXP/exp248/artifacts"
N_SPLITS = 5

BASE_PARAMS = dict(
    objective="regression", metric="rmse",
    learning_rate=0.02, n_estimators=8000, num_leaves=127,
    min_child_samples=80, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0,
    max_bin=256, n_jobs=-1, verbosity=-1,
)

GEO_FEATS = ["m2_d", "m3_d", "m2_level", "m3_level"]
E221_FEATS = ["f221_d", "f221_anchor_d", "sel_dc_d", "cseg_d", "uk_d", "exp195_d",
              "winner211_d", "combined_d", "stiff_d", "f221_gate",
              "f221_level", "uk_level", "exp195_level", "anchor_level"]
VARIANTS = {
    "base": [],
    "geo": GEO_FEATS,
    "e221": E221_FEATS,
    "all": E221_FEATS + GEO_FEATS,
}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def level_swing(well, pred, y):
    w = pd.DataFrame({"well": well, "pred": pred, "target": y})
    m = w.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    lv = rmse(m["pred"].to_numpy(), m["target"].to_numpy())
    sw = rmse((w["pred"].to_numpy() - m["pred"].to_numpy()),
              (w["target"].to_numpy() - m["target"].to_numpy()))
    return lv, sw


def train_oof(x, y, groups, seed0=42, early=200):
    oof = np.full(len(y), np.nan, np.float32)
    iters = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(x, y, groups), 1):
        m = lgb.LGBMRegressor(random_state=seed0 + fold, **BASE_PARAMS)
        m.fit(x.iloc[tr], y[tr], eval_set=[(x.iloc[va], y[va])], eval_metric="rmse",
              callbacks=[lgb.early_stopping(early, verbose=False)])
        oof[va] = m.predict(x.iloc[va], num_iteration=m.best_iteration_).astype(np.float32)
        iters.append(int(m.best_iteration_ or 0))
        print(f"    fold{fold} iters={iters[-1]}", flush=True)
    return oof, iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["base", "geo", "e221", "all"])
    args = ap.parse_args()
    t0 = time.time()

    df = pd.read_parquet(XY)
    base_feats = [c for c in df.columns if c not in ("target", "well", "id")]
    y = df["target"].to_numpy(np.float32)
    well = df["well"].astype(str).to_numpy()
    lf = pd.read_parquet(LF)
    work = pd.concat([df[base_feats].reset_index(drop=True), lf.reset_index(drop=True)], axis=1)
    work = work.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    print(f"[load] base={len(base_feats)} +level={lf.shape[1]} rows={len(work):,} ({time.time()-t0:.0f}s)", flush=True)

    rows, oofs = [], {}
    ref = None
    for v in args.variants:
        feats = base_feats + VARIANTS[v]
        tk = time.time()
        print(f"\n=== variant={v}  n_features={len(feats)} ===", flush=True)
        oof, iters = train_oof(work[feats], y, well)
        assert np.isfinite(oof).all()
        r = rmse(y, oof); lv, sw = level_swing(well, oof, y)
        if v == "base":
            ref = r
        rows.append({"variant": v, "n_features": len(feats), "rmse": r, "level": lv,
                     "swing": sw, "delta_vs_base": (r - ref) if ref is not None else np.nan,
                     "iters": iters, "sec": round(time.time() - tk, 1)})
        oofs[f"oof_{v}"] = oof
        print(f"[{v}] rmse={r:.6f} level={lv:.4f} swing={sw:.4f} Δbase={rows[-1]['delta_vs_base']:+.4f} ({time.time()-tk:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "cv_variants.csv", index=False)
        np.savez_compressed(OUT / "oof_variants.npz", well=well,
                            id=df["id"].astype(str).to_numpy(), target=y, **oofs)

    print("\n=== summary (773 honest CV) ===", flush=True)
    print(pd.DataFrame(rows)[["variant", "n_features", "rmse", "level", "swing", "delta_vs_base", "sec"]].to_string(index=False), flush=True)
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
