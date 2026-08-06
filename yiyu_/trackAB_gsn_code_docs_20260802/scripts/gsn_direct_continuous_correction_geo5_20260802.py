#!/usr/bin/env python3
"""GSN direct continuous path correction under the canonical geo5 protocol.

The GSN path is treated as an anchor.  For each well, the hidden-section
residual is projected onto three fixed functions of normalized hidden depth:

    1, q, q * (1 - q)

Fold-honest regressors predict those coefficients from observable well-level
features.  The resulting path is emitted directly; no candidate selector,
teacher prediction, or hidden-section candidate loss is used.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/root/rogii")
OOF = ROOT / "OOF"
CANON = OOF / "sg_path_strict_oof_div90_geo5_20260723/shared/canonical_fold_honest_frame.parquet"
GS_FEATURES = OOF / "sg_path_strict_oof_div90_geo5_20260723/gs/gs_anchor_sg_path_features_strict_oof.parquet"
FOLD_CSV = OOF / "geo_kmeans_5fold.csv"
BASE = OOF / "OOF_exp265/gsn_d.npy"
PSEUDO = OOF / "sg_path_strict_oof_div90_geo5_20260723/pseudo_roots"
OUT = OOF / "gsn_direct_continuous_correction_geo5_20260802"

CANON_ROW_COLS = [
    "last_tvt", "frac", "md_since", "ext_all", "ext_200", "ext_50",
    "pf_ancc_d", "beam_mean_d", "beam_med_d", "sc_ens_d", "cal_proj_d", "noc_proj_d",
]
GS_ROW_COLS = [
    "sg_base_d", "sg_prop_d", "sg_move_d", "sg_abs_move_d", "sg_move_x_frac",
    "sg_abs_move_x_frac", "sg_abs_move_x_mdsqrt", "sg_prop_minus_ext50",
    "sg_prop_minus_ext200", "sg_prop_minus_extall", "sg_prop_minus_pf_ancc",
    "sg_prop_minus_beam_mean", "sg_prop_minus_sc_ens", "sg_prop_minus_cal_proj",
    "sg_prop_minus_noc_proj", "sg_candidate_disagree_std", "sg_candidate_disagree_range",
]
WINDOWS = (32, 64, 128, 256, 512)


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(truth)
    return float(np.sqrt(np.mean((pred[m] - truth[m]) ** 2)))


def slope(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return 0.0
    xx = x[m].astype(float)
    yy = y[m].astype(float)
    xx = xx - xx.mean()
    den = float(np.dot(xx, xx))
    return float(np.dot(xx, yy - yy.mean()) / den) if den > 1e-12 else 0.0


def finite_stats(out: dict[str, float], name: str, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        out[f"{name}_mean"] = 0.0
        out[f"{name}_std"] = 0.0
        out[f"{name}_first"] = 0.0
        out[f"{name}_last"] = 0.0
        return
    out[f"{name}_mean"] = float(np.mean(values))
    out[f"{name}_std"] = float(np.std(values))
    out[f"{name}_first"] = float(values[0])
    out[f"{name}_last"] = float(values[-1])


def raw_well_features(path: Path) -> dict[str, float]:
    """Extract only features available in the pseudo test file."""
    d = pd.read_csv(path)
    md = d["MD"].to_numpy(float)
    z = d["Z"].to_numpy(float)
    tvt = d["TVT_input"].to_numpy(float)
    gr = d["GR"].to_numpy(float)
    known = np.isfinite(tvt)
    hidden = ~known
    out: dict[str, float] = {
        "raw_n_rows": float(len(d)),
        "raw_n_known": float(known.sum()),
        "raw_n_hidden": float(hidden.sum()),
        "raw_known_frac": float(known.mean()) if len(d) else 0.0,
        "raw_md_span": float(md[-1] - md[0]) if len(md) > 1 else 0.0,
        "raw_z_span": float(z[-1] - z[0]) if len(d) > 1 else 0.0,
        "raw_last_md": float(md[known][-1]) if known.any() else 0.0,
        "raw_last_z": float(z[known][-1]) if known.any() else 0.0,
        "raw_last_tvt": float(tvt[known][-1]) if known.any() else 0.0,
    }
    if known.any():
        k = np.flatnonzero(known)
        tail_x = md[known]
        tail_tvt = tvt[known]
        tail_z = z[known]
        tail_u = tail_tvt + tail_z
        for w in WINDOWS:
            n = min(w, len(tail_x))
            x = tail_x[-n:]
            out[f"known_tvt_slope_{w}"] = slope(x, tail_tvt[-n:])
            out[f"known_u_slope_{w}"] = slope(x, tail_u[-n:])
            out[f"known_z_slope_{w}"] = slope(x, tail_z[-n:])
            out[f"known_tvt_std_{w}"] = float(np.std(tail_tvt[-n:]))
            out[f"known_u_std_{w}"] = float(np.std(tail_u[-n:]))
            out[f"known_z_std_{w}"] = float(np.std(tail_z[-n:]))
        out["known_tvt_last_diff"] = float(tail_tvt[-1] - tail_tvt[-min(32, len(tail_tvt))])
        out["known_u_last_diff"] = float(tail_u[-1] - tail_u[-min(32, len(tail_u))])
        out["known_z_last_diff"] = float(tail_z[-1] - tail_z[-min(32, len(tail_z))])
        if len(k) > 1:
            out["known_gap_to_hidden_md"] = float(md[min(k[-1] + 1, len(md) - 1)] - md[k[-1]])
        else:
            out["known_gap_to_hidden_md"] = 0.0
    else:
        for w in WINDOWS:
            for n in ("tvt_slope", "u_slope", "z_slope", "tvt_std", "u_std", "z_std"):
                out[f"known_{n}_{w}"] = 0.0
        out["known_tvt_last_diff"] = 0.0
        out["known_u_last_diff"] = 0.0
        out["known_z_last_diff"] = 0.0
        out["known_gap_to_hidden_md"] = 0.0

    # GR is observable in the competition test rows, including where TVT is hidden.
    finite_stats(out, "gr_all", gr)
    finite_stats(out, "gr_known", gr[known])
    finite_stats(out, "gr_hidden", gr[hidden])
    out["gr_known_slope"] = slope(md[known], gr[known])
    out["gr_hidden_slope"] = slope(md[hidden], gr[hidden])
    out["gr_all_slope"] = slope(md, gr)
    return out


def load_frame() -> tuple[pd.DataFrame, np.ndarray, list[tuple[str, int, int]]]:
    cols = ["id", "well", "target", "fold"] + CANON_ROW_COLS
    frame = pd.read_parquet(CANON, columns=cols)
    base = np.load(BASE).astype(np.float64).reshape(-1)
    if len(frame) != len(base) or not frame["id"].is_unique:
        raise RuntimeError("canonical/base alignment failed")
    if not np.isfinite(base).all():
        raise RuntimeError("GSN base contains non-finite values")

    # The canonical frame is expected to be contiguous by well; enforce it rather
    # than silently creating a malformed hidden-depth basis.
    groups = []
    prev = None
    start = 0
    for i, w in enumerate(frame["well"].astype(str).to_numpy()):
        if prev is None:
            prev = w
        elif w != prev:
            groups.append((prev, start, i))
            start, prev = i, w
    groups.append((str(prev), start, len(frame)))
    if len(groups) != frame["well"].nunique():
        raise RuntimeError("canonical rows are not contiguous by well")
    return frame, base, groups


def make_well_table(frame: pd.DataFrame, base: np.ndarray, groups: list[tuple[str, int, int]]) -> tuple[pd.DataFrame, np.ndarray]:
    row_features = [c for c in CANON_ROW_COLS if c in frame.columns]
    if GS_FEATURES.exists():
        gs = pd.read_parquet(GS_FEATURES, columns=GS_ROW_COLS)
        if len(gs) != len(frame):
            raise RuntimeError("GS feature row count mismatch")
        frame = pd.concat([frame.reset_index(drop=True), gs.reset_index(drop=True)], axis=1)
        row_features += GS_ROW_COLS

    records = []
    coef_true = np.zeros((len(groups), 3), dtype=np.float64)
    truth = frame["target"].to_numpy(np.float64)
    folds = frame["fold"].to_numpy(np.int8)
    for wi, (well, lo, hi) in enumerate(groups):
        sl = slice(lo, hi)
        q = np.linspace(0.0, 1.0, hi - lo, dtype=np.float64)
        B = np.column_stack([np.ones_like(q), q, q * (1.0 - q)])
        coef_true[wi] = np.linalg.lstsq(B, truth[sl] - base[sl], rcond=None)[0]
        rec: dict[str, float | str | int] = {"well": well, "fold": int(folds[lo]), "n_hidden": hi - lo}
        for c in row_features:
            values = frame[c].to_numpy(np.float64)[sl]
            finite_stats(rec, c, values)
            rec[f"{c}_slope"] = slope(q, values)
        rec["base_mean"] = float(np.mean(base[sl]))
        rec["base_std"] = float(np.std(base[sl]))
        rec["base_first"] = float(base[lo])
        rec["base_last"] = float(base[hi - 1])
        rec["base_slope"] = slope(q, base[sl])
        rec["base_d1_std"] = float(np.std(np.diff(base[sl]))) if hi - lo > 1 else 0.0
        rec["base_smoothness"] = float(np.mean(np.abs(np.diff(base[sl], n=2)))) if hi - lo > 2 else 0.0
        records.append(rec)

    wells = pd.DataFrame(records)
    fold_map = pd.read_csv(FOLD_CSV, dtype={"well_id": str})
    fold_map = fold_map.rename(columns={"well_id": "well"})
    wells = wells.drop(columns=["fold"]).merge(fold_map, on="well", how="left", validate="one_to_one")
    if wells["fold"].isna().any() or not np.array_equal(wells["fold"].to_numpy(np.int8), np.array([g[0] and frame.loc[g[1], "fold"] for g in groups], dtype=np.int8)):
        raise RuntimeError("well/fold alignment failed")
    return wells, coef_true


def add_raw_features(wells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in wells[["well", "fold"]].itertuples(index=False):
        p = PSEUDO / f"fold_{int(r.fold)}" / "test" / f"{r.well}__horizontal_well.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        rows.append({"well": r.well, **raw_well_features(p)})
    raw = pd.DataFrame(rows)
    return wells.merge(raw, on="well", how="left", validate="one_to_one")


def lgb_model():
    import lightgbm as lgb
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1800,
        learning_rate=0.018,
        num_leaves=7,
        max_depth=3,
        min_child_samples=45,
        subsample=0.82,
        subsample_freq=1,
        colsample_bytree=0.78,
        reg_alpha=1.0,
        reg_lambda=10.0,
        random_state=20260802,
        n_jobs=8,
        verbosity=-1,
    )


def fit_predict(X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, model_kind: str, components: int) -> tuple[np.ndarray, list[dict]]:
    pred = np.zeros((len(X), components), dtype=np.float64)
    fold_rows = []
    for held in range(5):
        tr = folds != held
        va = folds == held
        for j in range(components):
            if model_kind == "lgb":
                model = lgb_model()
                model.fit(X.loc[tr], y[tr, j])
            elif model_kind == "ridge":
                model = make_pipeline(StandardScaler(), Ridge(alpha=30.0))
                model.fit(X.loc[tr], y[tr, j])
            else:
                raise ValueError(model_kind)
            pred[va, j] = model.predict(X.loc[va])
            if held == 0:
                OUT.joinpath("models").mkdir(parents=True, exist_ok=True)
            dump(model, OUT / "models" / f"{model_kind}_k{components}_coef{j}_fold{held}.joblib")
        fold_rows.append({"fold": held, "n_wells": int(va.sum())})
    return pred, fold_rows


def expand_predictions(pred_coef: np.ndarray, groups: list[tuple[str, int, int]], base: np.ndarray) -> np.ndarray:
    out = np.empty_like(base, dtype=np.float64)
    for wi, (_, lo, hi) in enumerate(groups):
        q = np.linspace(0.0, 1.0, hi - lo, dtype=np.float64)
        B = np.column_stack([np.ones_like(q), q, q * (1.0 - q)])
        out[lo:hi] = base[lo:hi] + B[:, : pred_coef.shape[1]] @ pred_coef[wi]
    return out


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("[load] canonical + GSN", flush=True)
    frame, base, groups = load_frame()
    truth = frame["target"].to_numpy(np.float64)
    row_folds = frame["fold"].to_numpy(np.int8)
    print(f"[load] rows={len(frame)} wells={len(groups)} base_rmse={rmse(base, truth):.6f}", flush=True)
    print("[features] building well-level basis labels", flush=True)
    wells, coef_true = make_well_table(frame, base, groups)
    print("[features] reading pseudo visible prefixes", flush=True)
    wells = add_raw_features(wells)
    meta = wells[["well", "fold", "n_hidden"]].copy()
    feature_cols = [c for c in wells.columns if c not in {"well", "fold", "n_hidden"}]
    X = wells[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float64)
    folds = wells["fold"].to_numpy(np.int8)
    if not np.array_equal(folds, np.array([row_folds[lo] for _, lo, _ in groups], dtype=np.int8)):
        raise RuntimeError("well fold differs from canonical row fold")
    X.to_parquet(OUT / "well_features.parquet", index=False)
    meta.to_csv(OUT / "well_meta.csv", index=False)
    np.save(OUT / "basis_coeff_true.npy", coef_true.astype(np.float32))
    write_json(OUT / "FEATURES.json", {"feature_count": len(feature_cols), "features": feature_cols, "basis": ["level", "slope", "curvature"]})

    results = [{"name": "gsn_base", "rmse": rmse(base, truth)}]
    predictions: dict[str, np.ndarray] = {"gsn_base": base.astype(np.float32)}
    for kind in ("lgb", "ridge"):
        for components, name in ((1, "level"), (2, "level_slope"), (3, "level_slope_curvature")):
            print(f"[fit] {kind} {name}", flush=True)
            coef_pred, fold_rows = fit_predict(X, coef_true, folds, kind, components)
            path_pred = expand_predictions(coef_pred, groups, base)
            key = f"direct_{kind}_{name}"
            r = rmse(path_pred, truth)
            results.append({"name": key, "rmse": r, "folds": fold_rows})
            predictions[key] = path_pred.astype(np.float32)
            np.save(OUT / f"{key}_oof.npy", path_pred.astype(np.float32))
            np.save(OUT / f"{key}_coef_oof.npy", coef_pred.astype(np.float32))
            print(f"  {key}: {r:.6f} delta={r - results[0]['rmse']:+.6f}", flush=True)

    # Correlation is measured on the row-wise residual, since this arm is intended
    # as a correction to the existing GSN path.
    summary_rows = []
    for row in results:
        p = predictions[row["name"]].astype(np.float64)
        row = dict(row)
        row["residual_corr_vs_gsn"] = float(np.corrcoef((p - truth), (base - truth))[0, 1]) if row["name"] != "gsn_base" else 1.0
        row["delta_mean"] = float(np.mean(p - base))
        summary_rows.append(row)
    pd.DataFrame(summary_rows).sort_values("rmse").to_csv(OUT / "metrics.csv", index=False)
    best = min(summary_rows, key=lambda x: x["rmse"])
    write_json(OUT / "SUMMARY.json", {
        "experiment": "GSN direct continuous correction",
        "protocol": "canonical geo5 + future-only hidden segment + private-safe observable features",
        "canonical": str(CANON),
        "base": str(BASE),
        "n_rows": len(frame),
        "n_wells": len(groups),
        "feature_count": len(feature_cols),
        "basis": ["1", "q", "q*(1-q)"],
        "best": best,
        "results": summary_rows,
        "elapsed_seconds": time.time() - t0,
    })
    print("=== FINAL ===", flush=True)
    print(json.dumps({"best": best, "results": sorted(summary_rows, key=lambda x: x["rmse"])}, indent=2, default=_json_default), flush=True)


if __name__ == "__main__":
    main()
