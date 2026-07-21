#!/usr/bin/env python3
"""Train ModelB-v3 with a fully rebuilt exp249 anchor path.

Locked route:
    full249 row features
    + exp249-anchor sg_path features
    + exp249-anchor member posterior features
    + existing WARP-anchor sg_path features
    + cross-source features recomputed against exp249
    -> final five-fold LightGBM drift model

exp249 is fixed to 0.60 full249 + 0.20 WARP + 0.20 HMM-exp224. The local
WARP vector is an ensemble replay rather than strict OOF, so the resulting CV
is quarantined even though the final LightGBM split is GroupKFold by well.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


ROOT = Path("/root/rogii")
CV_DIR = ROOT / "cv"
if str(CV_DIR) not in sys.path:
    sys.path.insert(0, str(CV_DIR))

from public_train19_lgb5fold_repro import train_lgb_5fold  # noqa: E402
from public_train19_sgpath_cheapbase_v002 import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    SG_COLS,
    ensure_pseudo_root,
)


ART = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
DEFAULT_XY = ART / "full_train19_cache/Xy.parquet"
DEFAULT_FEATURES = ART / "full_train19_cache/features.json"
DEFAULT_FULL249 = ART / "full_lgb5fold/oof.npy"
DEFAULT_WARP = ROOT / "cv/sub6_run/artifacts/warp_oof.npy"
DEFAULT_HMM = ROOT / "cv/artifacts/exp249_full249_warp_hmm_cv_20260718/hmm_exp224_oof.npy"
DEFAULT_EXP249_REFERENCE = ROOT / "cv/artifacts/exp249_full249_warp_hmm_cv_20260718/comparison_predictions.npz"
DEFAULT_FULL_LOWO = ROOT / "cv/artifacts/full249_lowo/ne150_ne150_full773_v1/oof_lowo.npy"
DEFAULT_MODELB_V2 = ART / "modelb_v2_full249_sgmember_warpsg/run_20260716_043940/modelb_v2_warpsg_rel/oof.npy"
DEFAULT_WARP_SG = ART / "warp_anchor_sgpath_union_v1/warp_anchor_sg_path_features.parquet"
DEFAULT_ASSET_ROOT = ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"
DEFAULT_PSEUDO_ROOT = ART / "sgpath_member_full249_anchor_v1/pseudo_comp_root"
DEFAULT_OUT = ART / "modelb_v3_exp249_sgmember_warpsg"
DEFAULT_PROFILE = "modelb_v3_exp249_sgmember_warpsg_rel"

REQUIRED_FOR_MEMBER_FEATURES = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xy", type=Path, default=DEFAULT_XY)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--full249-oof", type=Path, default=DEFAULT_FULL249)
    parser.add_argument("--warp-oof", type=Path, default=DEFAULT_WARP)
    parser.add_argument("--hmm-oof", type=Path, default=DEFAULT_HMM)
    parser.add_argument("--exp249-reference", type=Path, default=DEFAULT_EXP249_REFERENCE)
    parser.add_argument("--full-lowo", type=Path, default=DEFAULT_FULL_LOWO)
    parser.add_argument("--modelb-v2-oof", type=Path, default=DEFAULT_MODELB_V2)
    parser.add_argument("--warp-sg-sidecar", type=Path, default=DEFAULT_WARP_SG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--pseudo-root", type=Path, default=DEFAULT_PSEUDO_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force-sidecar", action="store_true")
    parser.add_argument("--force-pseudo", action="store_true")
    parser.add_argument("--sidecar-only", action="store_true")
    parser.add_argument("--sg-workers", type=int, default=64)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=4000)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--num-leaves", type=int, default=127)
    parser.add_argument("--min-child-samples", type=int, default=80)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.6)
    parser.add_argument("--reg-lambda", type=float, default=10.0)
    parser.add_argument("--reg-alpha", type=float, default=1.0)
    parser.add_argument("--max-bin", type=int, default=256)
    parser.add_argument("--early-stopping", type=int, default=200)
    parser.add_argument("--log-period", type=int, default=300)
    parser.add_argument("--lgb-jobs", type=int, default=96)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_runtime() -> dict[str, str]:
    try:
        import lightgbm
        import sklearn
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "ModelB-v3 requires the project LightGBM environment; run with "
            "/root/rogii/.venv_gbdt/bin/python"
        ) from exc
    return {
        "python": sys.version.split()[0],
        "lightgbm": lightgbm.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def diagnose(wells: np.ndarray, target: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    codes, _ = pd.factorize(wells.astype(str), sort=False)
    counts = np.bincount(codes).astype(np.float64)
    target_mean = np.bincount(codes, weights=target, minlength=len(counts)) / counts
    pred_mean = np.bincount(codes, weights=pred, minlength=len(counts)) / counts
    level = float(np.sqrt(np.sum(counts * (pred_mean - target_mean) ** 2) / len(target)))
    swing = float(
        np.sqrt(np.mean(((pred - pred_mean[codes]) - (target - target_mean[codes])) ** 2))
    )
    per_well = np.sqrt(
        np.bincount(codes, weights=(pred - target) ** 2, minlength=len(counts)) / counts
    )
    return {
        "rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
        "level": level,
        "swing": swing,
        "mean_per_well_rmse": float(np.mean(per_well)),
    }


def load_matrix(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], dict[str, np.ndarray], float]:
    base_features = json.loads(Path(args.features).read_text(encoding="utf-8"))
    needed = sorted(set(REQUIRED_FOR_MEMBER_FEATURES + base_features))
    frame = pd.read_parquet(args.xy, columns=needed)

    full249 = np.load(args.full249_oof).astype(np.float64)
    warp = np.load(args.warp_oof).astype(np.float64)
    hmm = np.load(args.hmm_oof).astype(np.float64)
    if not (len(frame) == len(full249) == len(warp) == len(hmm)):
        raise RuntimeError(
            f"row mismatch frame={len(frame)} full249={len(full249)} warp={len(warp)} hmm={len(hmm)}"
        )
    exp249 = (0.60 * full249 + 0.20 * warp + 0.20 * hmm).astype(np.float32)

    with np.load(args.exp249_reference, allow_pickle=False) as reference:
        saved = reference["exp249_official_60_20_20"].astype(np.float32)
    max_abs = float(np.max(np.abs(exp249 - saved)))
    if max_abs > 1e-4:
        raise RuntimeError(f"exp249 reconstruction mismatch: max_abs={max_abs}")
    if not np.isfinite(exp249).all():
        raise RuntimeError("exp249 contains non-finite values")

    frame["public_lgb_base_d"] = exp249
    frame["warp_base_d"] = warp.astype(np.float32)
    vectors = {
        "full249": full249.astype(np.float32),
        "warp": warp.astype(np.float32),
        "hmm": hmm.astype(np.float32),
        "exp249": exp249,
    }
    print(
        f"[base] rows={len(frame):,} wells={frame['well'].nunique()} features={len(base_features)} "
        f"exp249_mean={float(np.mean(exp249)):.6f} max_abs_reference={max_abs:.9g}",
        flush=True,
    )
    return frame, base_features, vectors, max_abs


def build_or_load_sidecars(
    args: argparse.Namespace,
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]], dict[str, Path]]:
    sidecar_root = Path(args.out_root) / "exp249_anchor_sidecars"
    sg_path = sidecar_root / "exp249_anchor_sg_path_features.parquet"
    member_path = sidecar_root / "exp249_anchor_member_path_features.parquet"
    groups_path = sidecar_root / "exp249_anchor_member_path_features.groups.json"
    paths = {"sg": sg_path, "member": member_path, "groups": groups_path}

    if all(path.exists() for path in paths.values()) and not args.force_sidecar:
        sg_side = pd.read_parquet(sg_path)
        member_side = pd.read_parquet(member_path)
        groups = json.loads(groups_path.read_text(encoding="utf-8"))
        print(f"[sidecar] loaded sg={sg_side.shape} member={member_side.shape}", flush=True)
    else:
        helper_dir = str(Path(args.asset_root))
        if helper_dir not in sys.path:
            sys.path.insert(0, helper_dir)
        os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(int(args.sg_workers))
        import live_v2_candidate_generator as livevp

        def _skip_unused_surface_event_costs(records, paths, hw, surface_tops, row_idx):
            return records

        livevp._add_surface_event_cost_columns = _skip_unused_surface_event_costs
        from member_path_online_lib import build_sg_and_member_path_features

        started = time.time()
        sg_side, member_side = build_sg_and_member_path_features(
            frame,
            Path(args.pseudo_root),
            Path(args.asset_root),
            base_source="public_lgb_base_d",
        )
        missing = [column for column in SG_COLS if column not in sg_side.columns]
        if missing:
            raise RuntimeError(f"sg sidecar missing columns: {missing}")
        sg_side = sg_side[SG_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        member_side = member_side.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        groups = {
            "sg_path": list(SG_COLS),
            "member_path": list(member_side.columns),
            "all": list(SG_COLS) + list(member_side.columns),
        }
        sidecar_root.mkdir(parents=True, exist_ok=True)
        sg_side.to_parquet(sg_path, index=False)
        member_side.to_parquet(member_path, index=False)
        groups_path.write_text(json.dumps(groups, indent=2, sort_keys=True) + "\n")
        print(
            f"[sidecar] saved sg={sg_side.shape} member={member_side.shape} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    if len(frame) != len(sg_side) or len(frame) != len(member_side):
        raise RuntimeError(
            f"sidecar row mismatch frame={len(frame)} sg={len(sg_side)} member={len(member_side)}"
        )
    if list(sg_side.columns) != list(SG_COLS):
        raise RuntimeError("sg sidecar schema mismatch")
    if len(member_side.columns) != 29:
        raise RuntimeError(f"expected 29 member features, got {len(member_side.columns)}")

    exp249 = frame["public_lgb_base_d"].to_numpy(np.float32)
    sg_base_diff = float(np.max(np.abs(sg_side["sg_base_d"].to_numpy(np.float32) - exp249)))
    member_base_diff = float(
        np.max(np.abs(member_side["memb_base_d"].to_numpy(np.float32) - exp249))
    )
    if sg_base_diff > 1e-4 or member_base_diff > 1e-4:
        raise RuntimeError(
            f"sidecar anchor mismatch: sg_max_abs={sg_base_diff} member_max_abs={member_base_diff}"
        )
    print(
        f"[sidecar] anchor parity sg_max_abs={sg_base_diff:.3g} member_max_abs={member_base_diff:.3g}",
        flush=True,
    )
    return sg_side, member_side, groups, paths


def read_warp_sidecar(path: Path) -> tuple[pd.DataFrame, list[str]]:
    side = pd.read_parquet(path)
    side = side.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    if list(side.columns) != list(SG_COLS):
        raise RuntimeError("WARP sg sidecar schema mismatch")
    side = side.rename(columns={column: f"warp_{column}" for column in side.columns})
    return side, list(side.columns)


def add_cross_features(work: pd.DataFrame) -> list[str]:
    columns: list[str] = []

    def add(name: str, values: np.ndarray | pd.Series) -> None:
        work[name] = np.asarray(values, dtype=np.float32)
        columns.append(name)

    sg = work["sg_prop_d"].to_numpy(np.float32)
    warp_sg = work["warp_sg_prop_d"].to_numpy(np.float32)
    member_best = work["memb_prop_best_d"].to_numpy(np.float32)
    member_mean = work["memb_prop_mean_d"].to_numpy(np.float32)
    exp249 = work["public_lgb_base_d"].to_numpy(np.float32)
    warp = work["warp_base_d"].to_numpy(np.float32)
    pf = work["pf_ancc_d"].to_numpy(np.float32)
    beam = work["beam_mean_d"].to_numpy(np.float32)
    sc = work["sc_ens_d"].to_numpy(np.float32)

    add("warp_sg_minus_sg_prop", warp_sg - sg)
    add("abs_warp_sg_minus_sg_prop", np.abs(warp_sg - sg))
    add("warp_sg_minus_memb_best", warp_sg - member_best)
    add("abs_warp_sg_minus_memb_best", np.abs(warp_sg - member_best))
    add("warp_sg_minus_memb_mean", warp_sg - member_mean)
    add("abs_warp_sg_minus_memb_mean", np.abs(warp_sg - member_mean))
    add("warp_sg_minus_exp249_base", warp_sg - exp249)
    add("abs_warp_sg_minus_exp249_base", np.abs(warp_sg - exp249))
    add("warp_sg_minus_warp_base", warp_sg - warp)
    add("sg_prop_minus_exp249_base", sg - exp249)

    blend035 = (0.65 * sg + 0.35 * warp_sg).astype(np.float32)
    add("blend035_exp249sg_warpsg_d", blend035)
    add("blend035_minus_exp249_base", blend035 - exp249)
    add("blend035_minus_memb_best", blend035 - member_best)
    add("abs_blend035_minus_sg_prop", np.abs(blend035 - sg))

    stack = np.vstack(
        [sg, warp_sg, member_best, member_mean, exp249, warp, pf, beam, sc]
    ).astype(np.float32)
    add("src_stack_warp_sg_std", np.nanstd(stack, axis=0))
    add("src_stack_warp_sg_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_warp_sg_mean", np.nanmean(stack, axis=0))
    print(f"[cross] added {len(columns)} features", flush=True)
    return columns


def validate_features(features: list[str]) -> None:
    if len(features) != len(set(features)):
        raise RuntimeError("duplicate final feature names")
    leaky = [
        feature
        for feature in features
        if any(token in feature.lower() for token in ("target", "truth", "oracle"))
    ]
    if leaky:
        raise RuntimeError(f"leaky feature names: {leaky[:20]}")


def well_slices(wells: np.ndarray):
    start = 0
    while start < len(wells):
        end = start + 1
        while end < len(wells) and wells[end] == wells[start]:
            end += 1
        yield str(wells[start]), start, end
        start = end


def write_diagnostics(
    run_dir: Path,
    frame: pd.DataFrame,
    vectors: dict[str, np.ndarray],
    v3: np.ndarray,
    args: argparse.Namespace,
) -> None:
    target = frame["target"].to_numpy(np.float64)
    wells = frame["well"].astype(str).to_numpy()
    v2 = np.load(args.modelb_v2_oof).astype(np.float32)
    full_lowo = np.load(args.full_lowo).astype(np.float32)
    warp35 = (0.65 * vectors["full249"] + 0.35 * vectors["warp"]).astype(np.float32)
    candidates = {
        "full249": vectors["full249"],
        "warp35": warp35,
        "exp249": vectors["exp249"],
        "modelb_v2": v2,
        "modelb_v3_exp249": v3,
    }
    if not all(len(value) == len(target) for value in [*candidates.values(), full_lowo]):
        raise RuntimeError("diagnostic vector row mismatch")

    metric_rows = []
    for name, pred in candidates.items():
        metric_rows.append(
            {
                "name": name,
                **diagnose(wells, target, pred.astype(np.float64)),
                "evaluation_strict_oof": bool(name == "full249"),
            }
        )
    pd.DataFrame(metric_rows).sort_values("rmse").to_csv(run_dir / "comparison_metrics.csv", index=False)

    fold_assignment = np.full(len(frame), -1, dtype=np.int8)
    fold_rows = []
    groups = frame["well"].astype(str).to_numpy()
    dummy = np.zeros(len(frame), dtype=np.float32)
    for fold, (_, validation) in enumerate(
        GroupKFold(n_splits=int(args.n_splits)).split(dummy, target, groups), 1
    ):
        fold_assignment[validation] = fold
        for name, pred in candidates.items():
            fold_rows.append(
                {
                    "fold": fold,
                    "name": name,
                    "n_rows": int(len(validation)),
                    "n_wells": int(pd.Series(wells[validation]).nunique()),
                    **diagnose(wells[validation], target[validation], pred[validation].astype(np.float64)),
                }
            )
    if not np.all(fold_assignment > 0):
        raise RuntimeError("fold assignment incomplete")
    pd.DataFrame(fold_rows).to_csv(run_dir / "fold_metrics.csv", index=False)

    per_well_rows = []
    for well, start, end in well_slices(wells):
        row: dict[str, object] = {"well": well, "n_rows": end - start, "fold": int(fold_assignment[start])}
        truth = target[start:end]
        for name, pred in candidates.items():
            row[f"rmse_{name}"] = float(np.sqrt(np.mean((pred[start:end] - truth) ** 2)))
        row["rmse_full249_lowo"] = float(np.sqrt(np.mean((full_lowo[start:end] - truth) ** 2)))
        per_well_rows.append(row)
    per_well = pd.DataFrame(per_well_rows)
    per_well["delta_v3_vs_v2"] = per_well["rmse_modelb_v3_exp249"] - per_well["rmse_modelb_v2"]
    per_well["delta_v3_vs_exp249"] = per_well["rmse_modelb_v3_exp249"] - per_well["rmse_exp249"]
    per_well.to_csv(run_dir / "per_well_metrics.csv", index=False)

    bucket_rows = []
    for bucket, mask in [
        ("good_le5", per_well["rmse_full249_lowo"] <= 5),
        ("mid_5_8", (per_well["rmse_full249_lowo"] > 5) & (per_well["rmse_full249_lowo"] <= 8)),
        ("bad_8_12", (per_well["rmse_full249_lowo"] > 8) & (per_well["rmse_full249_lowo"] <= 12)),
        ("very_bad_gt12", per_well["rmse_full249_lowo"] > 12),
        ("all", per_well["well"].notna()),
    ]:
        group = per_well.loc[mask]
        bucket_rows.append(
            {
                "bucket": bucket,
                "n_wells": int(len(group)),
                "mean_delta_v3_vs_v2": float(group["delta_v3_vs_v2"].mean()),
                "mean_delta_v3_vs_exp249": float(group["delta_v3_vs_exp249"].mean()),
                "v3_better_than_v2": int((group["delta_v3_vs_v2"] < 0).sum()),
                "v3_worse_than_v2": int((group["delta_v3_vs_v2"] > 0).sum()),
                "v3_better_than_exp249": int((group["delta_v3_vs_exp249"] < 0).sum()),
                "v3_worse_than_exp249": int((group["delta_v3_vs_exp249"] > 0).sum()),
            }
        )
    pd.DataFrame(bucket_rows).to_csv(run_dir / "bucket_diagnostics.csv", index=False)

    correlations = pd.DataFrame(
        {
            name: [float(np.corrcoef(v3.astype(np.float64), pred.astype(np.float64))[0, 1])]
            for name, pred in candidates.items()
            if name != "modelb_v3_exp249"
        }
    )
    correlations.to_csv(run_dir / "prediction_correlations.csv", index=False)


def main() -> None:
    args = parse_args()
    runtime_versions = require_runtime()
    started = time.time()
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    ensure_pseudo_root(Path(args.data_root), Path(args.pseudo_root), force=bool(args.force_pseudo))
    frame, base_features, vectors, exp249_max_abs = load_matrix(args)
    anchor_path = Path(args.out_root) / "exp249_anchor_replay.npy"
    np.save(anchor_path, vectors["exp249"])

    sg_side, member_side, groups, sidecar_paths = build_or_load_sidecars(args, frame)
    if args.sidecar_only:
        print(f"[done] sidecar-only elapsed={time.time() - started:.1f}s", flush=True)
        return

    warp_side, warp_columns = read_warp_sidecar(args.warp_sg_sidecar)
    if len(warp_side) != len(frame):
        raise RuntimeError(f"WARP sidecar row mismatch: {len(warp_side)} != {len(frame)}")
    work = pd.concat(
        [
            frame.reset_index(drop=True),
            sg_side.reset_index(drop=True),
            member_side.reset_index(drop=True),
            warp_side.reset_index(drop=True),
        ],
        axis=1,
    )
    cross_columns = add_cross_features(work)
    final_features = list(
        dict.fromkeys(
            base_features
            + groups["sg_path"]
            + groups["member_path"]
            + warp_columns
            + cross_columns
        )
    )
    validate_features(final_features)
    if len(final_features) != 329:
        raise RuntimeError(f"expected 329 final features, got {len(final_features)}")

    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_root) / f"run_{stamp}"
    profile_dir = run_dir / DEFAULT_PROFILE
    profile_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir = ART / "full_train19_cache"
    args.out_dir = profile_dir

    print(f"\n=== train {DEFAULT_PROFILE} features={len(final_features)} ===", flush=True)
    summary, importance = train_lgb_5fold(work, final_features, args)
    summary["profile"] = DEFAULT_PROFILE
    summary.to_csv(profile_dir / "summary.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    v3 = np.load(profile_dir / "oof.npy").astype(np.float32)
    write_diagnostics(run_dir, frame, vectors, v3, args)

    source_paths = [
        Path(args.xy),
        Path(args.features),
        Path(args.full249_oof),
        Path(args.warp_oof),
        Path(args.hmm_oof),
        Path(args.exp249_reference),
        Path(args.full_lowo),
        Path(args.modelb_v2_oof),
        Path(args.warp_sg_sidecar),
        Path(__file__).resolve(),
        *sidecar_paths.values(),
    ]
    metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "recipe": "modelb_v3_exp249_sgmember_warpsg_rel_v001",
        "profile": DEFAULT_PROFILE,
        "feature_counts": {
            "full249": len(base_features),
            "exp249_sg_path": len(groups["sg_path"]),
            "exp249_member_path": len(groups["member_path"]),
            "warp_sg_path": len(warp_columns),
            "cross_source": len(cross_columns),
            "total": len(final_features),
        },
        "anchor": {
            "name": "exp249_official_60_20_20",
            "weights": {"full249": 0.60, "warp": 0.20, "hmm_exp224": 0.20},
            "saved_path": str(anchor_path),
            "max_abs_vs_reference": exp249_max_abs,
            "sg_sidecar_rebuilt": True,
            "member_sidecar_rebuilt": True,
        },
        "cv_protocol": "five-fold GroupKFold by well; same folds and LightGBM params as ModelB-v2",
        "evaluation_strict_oof": False,
        "evaluation_warning": (
            "The local WARP anchor averages all five WARP models per train well; four models saw the well. "
            "ModelB-v3 OOF is therefore a quarantined ensemble-replay diagnostic."
        ),
        "inference_private_safe": True,
        "promotion_status": "quarantined",
        "parameter_search_performed": False,
        "runtime_versions": runtime_versions,
        "elapsed_seconds": time.time() - started,
        "paths": {
            "run_dir": str(run_dir),
            "profile_dir": str(profile_dir),
            "exp249_sg_sidecar": str(sidecar_paths["sg"]),
            "exp249_member_sidecar": str(sidecar_paths["member"]),
            "warp_sg_sidecar": str(args.warp_sg_sidecar),
        },
        "args": vars(args),
        "source_sha256": {str(path): sha256_file(path) for path in source_paths},
        "top_features": (
            importance.groupby("feature", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
            .head(30)
            .to_dict(orient="records")
        ),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print("\n=== ModelB-v3 exp249 summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"[done] run_dir={run_dir} elapsed={metadata['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
