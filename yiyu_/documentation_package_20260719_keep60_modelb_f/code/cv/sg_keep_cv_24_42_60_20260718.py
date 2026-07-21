#!/usr/bin/env python3
"""Full-train sg_path CV for keep∈{24,42,60} vs original keep=24.

Protocol:
  - base = full249 OOF (same as online full249-anchor sg_path)
  - build live-v2 diverse pool once on all train wells
  - cluster + selector (ET+LGB if available, else ET-only)
  - decode keep K → sg_prop; report row/well/level/swing RMSE
  - also report cached production sg_prop (official keep24, full selector) as reference

Does NOT retrain ModelB / Scheme2 — sg_path stage only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
ART = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
CACHE = ART / "full_train19_cache"
OUT = ROOT / "cv/artifacts/sg_keep_cv_24_42_60_20260718"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction"
PSEUDO = ART / "sgpath_member_full249_anchor_v1/pseudo_comp_root"
FULL249 = ART / "full_lgb5fold/oof.npy"
ASSET = ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"
PROD_SG = ART / "sgpath_member_full249_anchor_v1/full249_anchor_sg_path_features.parquet"

sys.path.insert(0, str(ROOT / "cv"))
sys.path.insert(0, str(ASSET))


def metrics(wells: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    wells = np.asarray(wells).astype(str)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    row = float(np.sqrt(np.mean((p - y) ** 2)))
    # well-equal
    wr = []
    i = 0
    while i < len(wells):
        j = i + 1
        while j < len(wells) and wells[j] == wells[i]:
            j += 1
        wr.append(float(np.sqrt(np.mean((p[i:j] - y[i:j]) ** 2))))
        i = j
    work = pd.DataFrame({"well": wells, "pred": p, "target": y})
    means = work.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    level = float(np.sqrt(np.mean((means["pred"].to_numpy() - means["target"].to_numpy()) ** 2)))
    swing = float(
        np.sqrt(
            np.mean(
                (
                    (work["pred"].to_numpy() - means["pred"].to_numpy())
                    - (work["target"].to_numpy() - means["target"].to_numpy())
                )
                ** 2
            )
        )
    )
    return {
        "rmse_row": row,
        "rmse_well_mean": float(np.mean(wr)),
        "level_rmse": level,
        "swing_rmse": swing,
        "n_wells": int(len(wr)),
        "n_rows": int(len(y)),
    }


def score_clusters_safe(clusters: pd.DataFrame, asset_root: Path) -> tuple[pd.DataFrame, str]:
    from sg_path_online_lib import _ensure_asset_dir, _patch_sklearn_tree_pickle_compat

    feature_cols = json.loads((asset_root / "selector_feature_columns.json").read_text(encoding="utf-8"))
    x = clusters.reindex(columns=feature_cols, fill_value=0.0).replace([np.inf, -np.inf], np.nan)
    preds = []
    used = []
    for model_path in sorted(_ensure_asset_dir(asset_root, "sg_selector_models").glob("*.joblib")):
        try:
            model = joblib.load(model_path)
            _patch_sklearn_tree_pickle_compat(model)
            p = np.asarray(model.predict(x), dtype=np.float64)
            preds.append(p)
            used.append(model_path.name)
            print(f"[sg-selector] {model_path.name} mean={float(np.mean(p)):.6f}", flush=True)
        except Exception as exc:
            print(f"[sg-selector-skip] {model_path.name}: {exc}", flush=True)
    try:
        import lightgbm as lgb  # noqa: F401

        for model_path in sorted(_ensure_asset_dir(asset_root, "sg_selector_lgb").glob("*.txt")):
            booster = lgb.Booster(model_file=str(model_path))
            p = np.asarray(booster.predict(x.astype(np.float32)), dtype=np.float64)
            preds.append(p)
            used.append(model_path.name)
            print(f"[sg-selector] {model_path.name} mean={float(np.mean(p)):.6f}", flush=True)
    except ModuleNotFoundError:
        print("[sg-selector] lightgbm missing — ET-only", flush=True)
    if not preds:
        raise RuntimeError("no selector models")
    out = clusters.copy()
    out["tab_score"] = np.mean(np.stack(preds, axis=0), axis=0)
    return out, "+".join(used)


def decode_keep(scored, well_index, path_drift, base, test_df, data_root, keep_k: int):
    from sg_keep_topk_ablation_20260718 import decode_with_keep

    return decode_with_keep(scored, well_index, path_drift, base, test_df, data_root, keep_k=keep_k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keeps", default="24,42,60")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-wells", type=int, default=0, help="0=all wells")
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args()
    keeps = [int(x) for x in args.keeps.split(",") if x.strip()]
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    from public_train19_sgpath_cheapbase_v002 import ensure_pseudo_root
    from sg_path_online_lib import (
        PREFIX_COST_COLS,
        _mean_cost,
        build_candidate_pool,
        build_cluster_table,
    )

    ensure_pseudo_root(DATA, PSEUDO, force=False)

    needed = [
        "well",
        "id",
        "target",
        "last_tvt",
        "frac",
        "md_since",
        "ext_all",
        "ext_200",
        "ext_50",
        "pf_ancc_d",
        "beam_mean_d",
        "beam_med_d",
        "sc_ens_d",
        "cal_proj_d",
        "noc_proj_d",
    ]
    print("[load]", flush=True)
    df = pd.read_parquet(CACHE / "Xy.parquet", columns=needed)
    full249 = np.load(FULL249).astype(np.float64)
    assert len(df) == len(full249)
    if args.max_wells > 0:
        keep_wells = df["well"].astype(str).drop_duplicates().head(args.max_wells)
        mask = df["well"].astype(str).isin(set(keep_wells)).to_numpy()
        df = df.loc[mask].reset_index(drop=True)
        base = full249[mask]
    else:
        base = full249.copy()
    y = df["target"].to_numpy(np.float64)
    wells = df["well"].astype(str).to_numpy()
    print(f"[data] rows={len(df)} wells={df['well'].nunique()}", flush=True)

    cand_path = OUT / "candidates.parquet"
    wi_path = OUT / "well_index.csv"
    drift_path = OUT / "path_drift.npy"
    scored_path = OUT / "scored.parquet"
    base_path = OUT / "base.npy"
    y_path = OUT / "y.npy"
    ids_path = OUT / "ids.parquet"

    os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(args.workers)

    if scored_path.exists() and not args.force_rebuild:
        print("[reuse] scored cache", flush=True)
        scored = pd.read_parquet(scored_path)
        well_index = pd.read_csv(wi_path)
        path_drift = np.load(drift_path)
        base = np.load(base_path)
        y = np.load(y_path)
        df = pd.read_parquet(ids_path)
        # restore needed cols for decode (only well needed) — merge target from y
        wells = df["well"].astype(str).to_numpy()
        selector_tag = json.loads((OUT / "selector_tag.json").read_text())["selector"]
    else:
        print("[candidates] building…", flush=True)
        t1 = time.time()
        candidates, well_index, arrays = build_candidate_pool(df, PSEUDO, base)
        candidates.to_parquet(cand_path, index=False)
        well_index.to_csv(wi_path, index=False)
        np.save(drift_path, arrays["path_drift"])
        print(f"[candidates] n={len(candidates)} elapsed={time.time()-t1:.1f}s", flush=True)

        print("[cluster+selector]", flush=True)
        clusters, clustered = build_cluster_table(candidates)
        clusters, selector_tag = score_clusters_safe(clusters, ASSET)
        (OUT / "selector_tag.json").write_text(json.dumps({"selector": selector_tag}, indent=2))
        scored = clustered.merge(
            clusters[["well_index", "cluster_id", "tab_score"]], on=["well_index", "cluster_id"], how="left"
        )
        scored["tab_score"] = pd.to_numeric(scored["tab_score"], errors="coerce").fillna(
            float(clusters["tab_score"].median())
        )
        scored["member_score"] = -_mean_cost(scored, PREFIX_COST_COLS, fallback=0.5)
        scored["vp_score"] = scored["tab_score"].to_numpy(np.float64) + 0.05 * scored["member_score"].to_numpy(
            np.float64
        )
        scored.to_parquet(scored_path, index=False)
        path_drift = arrays["path_drift"]
        np.save(base_path, base)
        np.save(y_path, y)
        df[["well", "id"]].to_parquet(ids_path, index=False)

    rows = []
    # production reference (full selector keep24)
    if PROD_SG.exists() and args.max_wells == 0:
        prod = pd.read_parquet(PROD_SG, columns=["sg_prop_d"])
        if len(prod) == len(y):
            m = metrics(wells, y, prod["sg_prop_d"].to_numpy(np.float64))
            row = {"setting": "prod_keep24_cached", "keep": 24, "selector": "ET+LGB(prod)", **m}
            rows.append(row)
            print("[prod]", json.dumps(row), flush=True)
        else:
            print(f"[prod-skip] len mismatch prod={len(prod)} y={len(y)}", flush=True)

    base_m = metrics(wells, y, base)
    rows.append({"setting": "base_full249", "keep": 0, "selector": "n/a", **base_m})
    print("[base]", json.dumps(rows[-1]), flush=True)

    for k in keeps:
        print(f"\n=== decode keep={k} ===", flush=True)
        prop, meta = decode_keep(scored, well_index, path_drift, base, df, PSEUDO, keep_k=k)
        np.save(OUT / f"sg_prop_keep{k}.npy", prop)
        meta.to_csv(OUT / f"meta_keep{k}.csv", index=False)
        m = metrics(wells, y, prop)
        row = {
            "setting": f"keep{k}",
            "keep": int(k),
            "selector": selector_tag,
            **m,
            "applied_rate": float(meta["applied"].mean()) if len(meta) else np.nan,
            "mean_n_keep": float(meta["n_keep"].mean()) if len(meta) else np.nan,
            "mean_move_mae": float(meta["move_mae"].mean()) if len(meta) else np.nan,
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    # contrasts vs recomputed keep24
    if (summary["setting"] == "keep24").any():
        b24 = summary[summary["setting"] == "keep24"].iloc[0]
        contrasts = []
        for _, r in summary.iterrows():
            contrasts.append(
                {
                    "setting": r["setting"],
                    "keep": int(r["keep"]),
                    "d_rmse_row_vs_recomp24": float(r["rmse_row"] - b24["rmse_row"]),
                    "d_rmse_well_vs_recomp24": float(r["rmse_well_mean"] - b24["rmse_well_mean"]),
                    "d_level_vs_recomp24": float(r["level_rmse"] - b24["level_rmse"]),
                    "d_swing_vs_recomp24": float(r["swing_rmse"] - b24["swing_rmse"]),
                }
            )
        pd.DataFrame(contrasts).to_csv(OUT / "contrasts_vs_recomp_keep24.csv", index=False)
        print("\n=== vs recomputed keep24 ===", flush=True)
        print(pd.DataFrame(contrasts).to_string(index=False), flush=True)

    if (summary["setting"] == "prod_keep24_cached").any():
        bp = summary[summary["setting"] == "prod_keep24_cached"].iloc[0]
        contrasts_p = []
        for _, r in summary.iterrows():
            contrasts_p.append(
                {
                    "setting": r["setting"],
                    "keep": int(r["keep"]),
                    "d_rmse_row_vs_prod24": float(r["rmse_row"] - bp["rmse_row"]),
                    "d_rmse_well_vs_prod24": float(r["rmse_well_mean"] - bp["rmse_well_mean"]),
                }
            )
        pd.DataFrame(contrasts_p).to_csv(OUT / "contrasts_vs_prod_keep24.csv", index=False)
        print("\n=== vs production keep24 cache ===", flush=True)
        print(pd.DataFrame(contrasts_p).to_string(index=False), flush=True)

    meta = {
        "elapsed_s": time.time() - t0,
        "keeps": keeps,
        "selector": selector_tag,
        "n_wells": int(pd.Series(wells).nunique()),
        "n_rows": int(len(y)),
        "out": str(OUT),
        "note": "sg_path CV only (sg_prop); no ModelB/Scheme2",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[done] {OUT} elapsed={meta['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
