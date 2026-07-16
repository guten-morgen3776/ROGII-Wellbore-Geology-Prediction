#!/usr/bin/env python3
"""Feature-family ablations for the reproduced public train19 matrix.

This script does not rebuild train19 features.  It reads the cached
`Xy.parquet`, groups the 249 feature columns by evidence type, and trains
fold-1 LightGBM profiles to measure which orthogonal evidence families carry
the public train19 CV.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold


ROOT = Path("/root/rogii")
CV_DIR = ROOT / "cv"
if str(CV_DIR) not in sys.path:
    sys.path.insert(0, str(CV_DIR))


DEFAULT_CACHE = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache/Xy.parquet"
DEFAULT_FEATURES = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/full_train19_cache/features.json"
DEFAULT_IMPORTANCE = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709/full_lgb5fold/feature_importances.csv"
OUT_ROOT = ROOT / "cv/artifacts/public_train19_feature_ablation_20260709"
ID_COLS = {"well", "id", "target"}


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def diagnose_level_shape(well: np.ndarray, pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    work = pd.DataFrame({"well": well.astype(str), "pred": pred.astype(float), "target": y.astype(float)})
    mean = work.groupby("well", sort=False)[["pred", "target"]].transform("mean")
    pr = work["pred"].to_numpy()
    tr = work["target"].to_numpy()
    pm = mean["pred"].to_numpy()
    tm = mean["target"].to_numpy()
    level_resid = float(np.sqrt(np.mean((pm - tm) ** 2)))
    swing_resid = float(np.sqrt(np.mean(((pr - pm) - (tr - tm)) ** 2)))
    pw = work.groupby("well", sort=False)["pred"].mean().to_numpy()
    tw = work.groupby("well", sort=False)["target"].mean().to_numpy()
    level_corr = float(np.corrcoef(pw, tw)[0, 1]) if len(pw) > 2 else np.nan
    sd = pr - pm
    st = tr - tm
    shape_corr = float((sd * st).sum() / np.sqrt((sd * sd).sum() * (st * st).sum() + 1e-12))
    return {
        "level_resid": level_resid,
        "swing_resid": swing_resid,
        "level_corr": level_corr,
        "shape_corr": shape_corr,
    }


def _starts_any(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name.startswith(p) for p in prefixes)


def _is_raw_offset_grid(name: str) -> bool:
    for prefix in ("tdpf", "tdbc", "tdsc", "tda"):
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if suffix.startswith("_gr_"):
            return False
        try:
            int(suffix)
            return True
        except ValueError:
            return False
    return False


def feature_group(name: str) -> str:
    """Map a public train19 feature to an orthogonal evidence family."""
    f = str(name)
    if f.startswith("srf_"):
        return "surface_plane"
    if f.startswith("dip"):
        return "dip_field"
    if f.startswith("m_"):
        return "trajectory_meta"
    if (
        f.startswith(("tvtF_", "tvtFw_", "tvtF50_", "frm_rmse_", "form_", "spatial_", "dense_", "tvt_dense"))
        or f in {"beam_vs_spatial", "sc_vs_spatial", "spatial_vs_dense", "pf_vs_spatial", "pf_vs_dense"}
    ):
        return "formation_dense"
    if f.startswith("mk") or f.startswith("pmf_"):
        return "pmf_modeconf"
    if f in {"cal_proj_d", "noc_proj_d", "cal_raw_d", "noc_raw_d", "cn_proj", "cn_raw", "seed_std", "eff", "loglik", "rough"}:
        return "likpf_projection"
    if _is_raw_offset_grid(f) or _starts_any(f, ("tdpf_gr_", "tdbc_gr_", "tdsc_gr_")):
        return "gr_margin"
    if f.startswith("pf_"):
        return "pf_particle"
    if f.startswith("beam_"):
        return "beam_paths"
    if f.startswith("sc") or f == "hyb_d":
        return "ncc_selfcorr"
    if f in {"gr", "gr_m21", "gr_m101", "gr_m21_slope", "gr_vs_tw_last", "tw_gr_mean", "gr_na_frac"}:
        return "gr_typewell"
    return "geometry_prefix"


def _top_by_importance(features: list[str], importance: pd.DataFrame, per_group_caps: dict[str, int]) -> list[str]:
    scores = importance.groupby("feature")["importance"].sum().sort_values(ascending=False)
    out: list[str] = []
    used: set[str] = set()
    for group, cap in per_group_caps.items():
        candidates = [f for f in scores.index if f in features and feature_group(f) == group]
        for f in candidates[: int(cap)]:
            if f not in used:
                out.append(str(f))
                used.add(str(f))
    ordered = [f for f in features if f in used]
    return ordered


def _global_top_by_importance(features: list[str], importance: pd.DataFrame, top_k: int) -> list[str]:
    scores = importance.groupby("feature")["importance"].sum().sort_values(ascending=False)
    ranked = [str(f) for f in scores.index if f in features]
    chosen = set(ranked[: int(top_k)])
    return [f for f in features if f in chosen]


def select_profile(
    features: list[str],
    *,
    profile: str,
    importance: pd.DataFrame | None = None,
) -> list[str]:
    p = str(profile)
    groups = {f: feature_group(f) for f in features}

    def take(group_names: set[str]) -> list[str]:
        return [f for f in features if groups[f] in group_names]

    if p == "all":
        return list(features)
    if p == "geometry_gr":
        return take({"geometry_prefix", "gr_typewell"})
    if p == "candidate_core":
        return take({"pf_particle", "beam_paths", "ncc_selfcorr", "gr_margin", "pmf_modeconf", "likpf_projection"})
    if p == "formation_dense":
        return take({"formation_dense"})
    if p == "surface_plane":
        return take({"surface_plane"})
    if p == "dip_meta":
        return take({"dip_field", "trajectory_meta"})
    if p == "spatial_level_all":
        return take({"formation_dense", "surface_plane", "dip_field"})
    if p == "incremental_geom_gr_candidate":
        return take({"geometry_prefix", "gr_typewell", "pf_particle", "beam_paths", "ncc_selfcorr", "gr_margin", "pmf_modeconf", "likpf_projection"})
    if p == "incremental_plus_formation":
        return take({"geometry_prefix", "gr_typewell", "pf_particle", "beam_paths", "ncc_selfcorr", "gr_margin", "pmf_modeconf", "likpf_projection", "formation_dense"})
    if p == "incremental_plus_surface_dip":
        return take({"geometry_prefix", "gr_typewell", "pf_particle", "beam_paths", "ncc_selfcorr", "gr_margin", "pmf_modeconf", "likpf_projection", "surface_plane", "dip_field", "trajectory_meta"})
    if p == "no_spatial_surface":
        return take({"geometry_prefix", "gr_typewell", "pf_particle", "beam_paths", "ncc_selfcorr", "gr_margin", "pmf_modeconf", "likpf_projection", "trajectory_meta"})
    if p == "enhanced_no_raw_offsets":
        return [f for f in features if not _is_raw_offset_grid(f)]
    if p == "enhanced_balanced160":
        if importance is None:
            return list(features)
        caps = {
            "geometry_prefix": 24,
            "gr_typewell": 8,
            "pf_particle": 12,
            "beam_paths": 16,
            "ncc_selfcorr": 14,
            "gr_margin": 18,
            "formation_dense": 28,
            "surface_plane": 20,
            "dip_field": 16,
            "trajectory_meta": 12,
            "pmf_modeconf": 20,
            "likpf_projection": 12,
        }
        return _top_by_importance(features, importance, caps)
    if p.startswith("top"):
        if importance is None:
            return list(features)
        try:
            top_k = int(p.replace("top", ""))
        except ValueError as exc:
            raise ValueError(f"top profile must look like top160, got {p}") from exc
        return _global_top_by_importance(features, importance, top_k)
    if p == "orthogonal_core_no_offsets":
        core_groups = {
            "geometry_prefix",
            "gr_typewell",
            "pf_particle",
            "beam_paths",
            "formation_dense",
            "surface_plane",
            "dip_field",
            "trajectory_meta",
            "pmf_modeconf",
            "likpf_projection",
        }
        return [f for f in features if groups[f] in core_groups and not _is_raw_offset_grid(f)]
    if p == "orthogonal_core_top200":
        if importance is None:
            return list(features)
        base = set(select_profile(features, profile="orthogonal_core_no_offsets", importance=importance))
        top = set(_global_top_by_importance(features, importance, 200))
        chosen = base | top
        return [f for f in features if f in chosen]
    if p == "physical_spatial_plus_candidate":
        return take(
            {
                "geometry_prefix",
                "gr_typewell",
                "pf_particle",
                "beam_paths",
                "formation_dense",
                "surface_plane",
                "dip_field",
                "trajectory_meta",
                "likpf_projection",
            }
        )
    if p.startswith("group:"):
        return take({p.split(":", 1)[1]})
    if p.startswith("drop:"):
        dropped = p.split(":", 1)[1]
        if dropped == "spatial_struct":
            drop_groups = {"formation_dense", "surface_plane", "dip_field"}
        else:
            drop_groups = {dropped}
        return [f for f in features if groups[f] not in drop_groups]
    raise ValueError(f"unknown profile: {profile}")


def lgb_params(seed: int, args: argparse.Namespace) -> dict[str, object]:
    return {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": float(args.learning_rate),
        "n_estimators": int(args.n_estimators),
        "num_leaves": int(args.num_leaves),
        "min_child_samples": int(args.min_child_samples),
        "subsample": float(args.subsample),
        "subsample_freq": 1,
        "colsample_bytree": float(args.colsample_bytree),
        "reg_alpha": float(args.reg_alpha),
        "reg_lambda": float(args.reg_lambda),
        "max_bin": int(args.max_bin),
        "random_state": int(seed),
        "n_jobs": int(args.lgb_jobs),
        "verbosity": -1,
    }


def fold_indices(groups: np.ndarray, fold: int, n_splits: int = 5) -> tuple[np.ndarray, np.ndarray]:
    x = np.zeros((len(groups), 1), dtype=np.float32)
    y = np.zeros(len(groups), dtype=np.float32)
    splits = list(GroupKFold(n_splits=n_splits).split(x, y, groups))
    return splits[int(fold) - 1]


def train_profile(df: pd.DataFrame, features: list[str], profile: str, args: argparse.Namespace) -> tuple[dict[str, object], pd.DataFrame]:
    import lightgbm as lgb

    if not features:
        raise ValueError(f"profile {profile} selected no features")
    groups = df["well"].astype(str).to_numpy()
    y = pd.to_numeric(df["target"], errors="coerce").to_numpy(np.float32)
    tr, va = fold_indices(groups, int(args.fold), n_splits=5)
    x = df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    model = lgb.LGBMRegressor(**lgb_params(int(args.seed) + int(args.fold), args))
    model.fit(
        x.iloc[tr],
        y[tr],
        eval_set=[(x.iloc[va], y[va])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(int(args.early_stopping)), lgb.log_evaluation(int(args.log_period))],
    )
    pred = model.predict(x.iloc[va], num_iteration=model.best_iteration_).astype(np.float32)
    diag = diagnose_level_shape(groups[va], pred, y[va])
    row = {
        "profile": profile,
        "fold": int(args.fold),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_features": int(len(features)),
        "best_iteration": int(model.best_iteration_ or 0),
        "rmse": rmse(y[va], pred),
        **diag,
    }
    imp = pd.DataFrame({"profile": profile, "feature": features, "importance": model.feature_importances_})
    return row, imp


def group_report(features: list[str], importance: pd.DataFrame) -> pd.DataFrame:
    scores = importance.groupby("feature")["importance"].sum()
    rows = []
    for group in sorted({feature_group(f) for f in features}):
        fs = [f for f in features if feature_group(f) == group]
        rows.append(
            {
                "group": group,
                "n_features": len(fs),
                "importance_sum": float(scores.reindex(fs).fillna(0.0).sum()),
                "top_features": ", ".join(scores.reindex(fs).fillna(0.0).sort_values(ascending=False).head(8).index.tolist()),
            }
        )
    out = pd.DataFrame(rows).sort_values("importance_sum", ascending=False)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--importance", type=Path, default=DEFAULT_IMPORTANCE)
    ap.add_argument("--profiles", default="all,geometry_gr,candidate_core,spatial_level_all,incremental_geom_gr_candidate,incremental_plus_formation,incremental_plus_surface_dip,no_spatial_surface,enhanced_no_raw_offsets,enhanced_balanced160")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-tag", default="fold1_profiles")
    ap.add_argument("--n-estimators", type=int, default=1600)
    ap.add_argument("--learning-rate", type=float, default=0.02)
    ap.add_argument("--num-leaves", type=int, default=127)
    ap.add_argument("--min-child-samples", type=int, default=80)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample-bytree", type=float, default=0.6)
    ap.add_argument("--reg-lambda", type=float, default=10.0)
    ap.add_argument("--reg-alpha", type=float, default=1.0)
    ap.add_argument("--max-bin", type=int, default=256)
    ap.add_argument("--early-stopping", type=int, default=200)
    ap.add_argument("--log-period", type=int, default=100)
    ap.add_argument("--lgb-jobs", type=int, default=-1)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"{args.run_tag}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = json.loads(Path(args.features).read_text(encoding="utf-8"))
    importance = pd.read_csv(args.importance)
    report = group_report(features, importance)
    report.to_csv(out_dir / "feature_group_report.csv", index=False)
    print(report.to_string(index=False), flush=True)
    t0 = time.time()
    df = pd.read_parquet(args.cache, columns=["well", "id", "target"] + features)
    print(f"loaded Xy={df.shape} features={len(features)} elapsed={time.time()-t0:.1f}s", flush=True)

    rows: list[dict[str, object]] = []
    imps: list[pd.DataFrame] = []
    profile_features: dict[str, list[str]] = {}
    for profile in [p.strip() for p in str(args.profiles).split(",") if p.strip()]:
        feats = select_profile(features, profile=profile, importance=importance)
        profile_features[profile] = feats
        print(f"\n=== profile={profile} n_features={len(feats)} ===", flush=True)
        row, imp = train_profile(df, feats, profile, args)
        rows.append(row)
        imps.append(imp)
        print(pd.DataFrame([row]).to_string(index=False), flush=True)

    summary = pd.DataFrame(rows).sort_values("rmse")
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.concat(imps, ignore_index=True).to_csv(out_dir / "profile_importances.csv", index=False)
    (out_dir / "profile_features.json").write_text(json.dumps(profile_features, indent=2) + "\n", encoding="utf-8")
    (out_dir / "metadata.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print("\n=== summary sorted ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
