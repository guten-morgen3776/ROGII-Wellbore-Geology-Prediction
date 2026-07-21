#!/usr/bin/env python3
"""Train full249-anchor sg/member ModelB-v2 with WARP sg_path sidecar.

Route:
    full249 features
    + full249-anchor sg_path sidecar
    + member_lgb posterior path sidecar
    + WARP-anchor sg_path sidecar
    + continuous cross-source comparison features
    -> final 5-fold LGB drift model

The WARP sidecar is generated from OOF WARP drift on train rows.  This keeps the
same private-safe semantics as the existing ModelB: train consumes OOF anchors,
while deploy must compute the corresponding test-time anchors online.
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

ROOT = Path("/root/rogii")
CV_DIR = ROOT / "cv"
if str(CV_DIR) not in sys.path:
    sys.path.insert(0, str(CV_DIR))

from public_train19_lgb5fold_repro import train_lgb_5fold


ART_ROOT = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
DEFAULT_XY = ART_ROOT / "full_train19_cache/Xy.parquet"
DEFAULT_FEATURES = ART_ROOT / "full_train19_cache/features.json"
DEFAULT_FULL_OOF = ART_ROOT / "full_lgb5fold/oof.npy"
DEFAULT_WARP_OOF = ROOT / "cv/sub6_run/artifacts/warp_oof.npy"
DEFAULT_SG = ART_ROOT / "sgpath_member_full249_anchor_v1/full249_anchor_sg_path_features.parquet"
DEFAULT_MEMBER = ART_ROOT / "sgpath_member_full249_anchor_v1/full249_anchor_member_path_features.parquet"
DEFAULT_WARP_SG = ART_ROOT / "warp_anchor_sgpath_union_v1/warp_anchor_sg_path_features.parquet"
DEFAULT_OUT = ART_ROOT / "modelb_v2_full249_sgmember_warpsg"

REQUIRED_BASE = ["well", "id", "target"]

SG_COLS = [
    "sg_base_d",
    "sg_prop_d",
    "sg_move_d",
    "sg_abs_move_d",
    "sg_move_x_frac",
    "sg_abs_move_x_frac",
    "sg_abs_move_x_mdsqrt",
    "sg_prop_minus_ext50",
    "sg_prop_minus_ext200",
    "sg_prop_minus_extall",
    "sg_prop_minus_pf_ancc",
    "sg_prop_minus_beam_mean",
    "sg_prop_minus_sc_ens",
    "sg_prop_minus_cal_proj",
    "sg_prop_minus_noc_proj",
    "sg_candidate_disagree_std",
    "sg_candidate_disagree_range",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xy", type=Path, default=DEFAULT_XY)
    ap.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--full-oof", type=Path, default=DEFAULT_FULL_OOF)
    ap.add_argument("--warp-oof", type=Path, default=DEFAULT_WARP_OOF)
    ap.add_argument("--sg-sidecar", type=Path, default=DEFAULT_SG)
    ap.add_argument("--member-sidecar", type=Path, default=DEFAULT_MEMBER)
    ap.add_argument("--warp-sg-sidecar", type=Path, default=DEFAULT_WARP_SG)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--profiles", default="modelb_v2_warpsg_rel")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=4000)
    ap.add_argument("--learning-rate", type=float, default=0.02)
    ap.add_argument("--num-leaves", type=int, default=127)
    ap.add_argument("--min-child-samples", type=int, default=80)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample-bytree", type=float, default=0.6)
    ap.add_argument("--reg-lambda", type=float, default=10.0)
    ap.add_argument("--reg-alpha", type=float, default=1.0)
    ap.add_argument("--max-bin", type=int, default=256)
    ap.add_argument("--early-stopping", type=int, default=200)
    ap.add_argument("--log-period", type=int, default=300)
    ap.add_argument("--lgb-jobs", type=int, default=-1)
    return ap.parse_args()


def load_base(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    base_features = json.loads(Path(args.features).read_text(encoding="utf-8"))
    needed = sorted(set(REQUIRED_BASE + base_features))
    df = pd.read_parquet(args.xy, columns=needed)
    full = np.load(args.full_oof).astype(np.float32)
    warp = np.load(args.warp_oof).astype(np.float32)
    if len(df) != len(full) or len(df) != len(warp):
        raise RuntimeError(f"row mismatch df={len(df)} full={len(full)} warp={len(warp)}")
    df["public_lgb_base_d"] = full
    df["warp_base_d"] = warp
    print(
        f"[base] rows={len(df):,} wells={df['well'].nunique()} "
        f"full249_features={len(base_features)} full_mean={float(np.mean(full)):.6f} "
        f"warp_mean={float(np.mean(warp)):.6f}",
        flush=True,
    )
    return df, base_features


def read_sidecar(path: Path, *, prefix: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    side = pd.read_parquet(path)
    side = side.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    if prefix:
        rename = {c: f"{prefix}{c}" for c in side.columns}
        side = side.rename(columns=rename)
    print(f"[sidecar] {path} shape={side.shape} prefix={prefix or ''}", flush=True)
    return side, list(side.columns)


def add_cross_features(work: pd.DataFrame) -> list[str]:
    cols: list[str] = []

    def add(name: str, values: np.ndarray | pd.Series) -> None:
        work[name] = np.asarray(values, dtype=np.float32)
        cols.append(name)

    sg = work["sg_prop_d"].to_numpy(np.float32)
    warp = work["warp_sg_prop_d"].to_numpy(np.float32)
    memb_best = work["memb_prop_best_d"].to_numpy(np.float32)
    memb_mean = work["memb_prop_mean_d"].to_numpy(np.float32)
    full_base = work["public_lgb_base_d"].to_numpy(np.float32)
    warp_base = work["warp_base_d"].to_numpy(np.float32)
    pf = work["pf_ancc_d"].to_numpy(np.float32) if "pf_ancc_d" in work.columns else full_base
    beam = work["beam_mean_d"].to_numpy(np.float32) if "beam_mean_d" in work.columns else full_base
    sc = work["sc_ens_d"].to_numpy(np.float32) if "sc_ens_d" in work.columns else full_base

    add("warp_sg_minus_sg_prop", warp - sg)
    add("abs_warp_sg_minus_sg_prop", np.abs(warp - sg))
    add("warp_sg_minus_memb_best", warp - memb_best)
    add("abs_warp_sg_minus_memb_best", np.abs(warp - memb_best))
    add("warp_sg_minus_memb_mean", warp - memb_mean)
    add("abs_warp_sg_minus_memb_mean", np.abs(warp - memb_mean))
    add("warp_sg_minus_full249_base", warp - full_base)
    add("abs_warp_sg_minus_full249_base", np.abs(warp - full_base))
    add("warp_sg_minus_warp_base", warp - warp_base)
    add("sg_prop_minus_full249_base", sg - full_base)

    blend035 = (0.65 * sg + 0.35 * warp).astype(np.float32)
    add("blend035_fullsg_warpsg_d", blend035)
    add("blend035_minus_full249_base", blend035 - full_base)
    add("blend035_minus_memb_best", blend035 - memb_best)
    add("abs_blend035_minus_sg_prop", np.abs(blend035 - sg))

    stack = np.vstack([sg, warp, memb_best, memb_mean, full_base, warp_base, pf, beam, sc]).astype(np.float32)
    add("src_stack_warp_sg_std", np.nanstd(stack, axis=0))
    add("src_stack_warp_sg_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_warp_sg_mean", np.nanmean(stack, axis=0))

    print(f"[cross] added {len(cols)} continuous cross-source features", flush=True)
    return cols


def check_features(cols: list[str]) -> None:
    bad = [c for c in cols if any(part in c.lower() for part in ("target", "truth", "oracle"))]
    if bad:
        raise RuntimeError(f"leaky feature names detected: {bad[:30]}")
    dup = pd.Series(cols).value_counts()
    dup = dup[dup > 1]
    if len(dup):
        raise RuntimeError(f"duplicate feature names: {dup.head(20).to_dict()}")


def main() -> None:
    args = parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / f"run_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir = ART_ROOT / "full_train19_cache"
    args.data_root = ROOT / "datasets/rogii-wellbore-geology-prediction"
    t0 = time.time()

    df, base_features = load_base(args)
    sg, sg_cols = read_sidecar(args.sg_sidecar)
    member, member_cols = read_sidecar(args.member_sidecar)
    warp_sg, warp_sg_cols = read_sidecar(args.warp_sg_sidecar, prefix="warp_")
    if len(df) != len(sg) or len(df) != len(member) or len(df) != len(warp_sg):
        raise RuntimeError(
            f"row mismatch df={len(df)} sg={len(sg)} member={len(member)} warp_sg={len(warp_sg)}"
        )

    work = pd.concat(
        [
            df.reset_index(drop=True),
            sg.reset_index(drop=True),
            member.reset_index(drop=True),
            warp_sg.reset_index(drop=True),
        ],
        axis=1,
    )
    cross_cols = add_cross_features(work)

    profile_map = {
        "modelb_v1": base_features + sg_cols + member_cols,
        "modelb_v2_warpsg": base_features + sg_cols + member_cols + warp_sg_cols,
        "modelb_v2_warpsg_rel": base_features + sg_cols + member_cols + warp_sg_cols + cross_cols,
    }
    selected = [p.strip() for p in str(args.profiles).split(",") if p.strip()]
    if not selected:
        raise RuntimeError("no profiles selected")

    rows = []
    for profile in selected:
        if profile not in profile_map:
            raise KeyError(f"unknown profile={profile}; choices={sorted(profile_map)}")
        feats = list(dict.fromkeys(profile_map[profile]))
        check_features(feats)
        profile_out = out_dir / profile
        profile_out.mkdir(parents=True, exist_ok=True)
        old_out = args.out_dir if hasattr(args, "out_dir") else None
        args.out_dir = profile_out
        print(f"\n=== train 5fold {profile} n_features={len(feats)} ===", flush=True)
        summary, _ = train_lgb_5fold(work, feats, args)
        summary["profile"] = profile
        summary.to_csv(profile_out / "summary.csv", index=False)
        rows.append(summary)
        if old_out is not None:
            args.out_dir = old_out

    summary_all = pd.concat(rows, ignore_index=True)
    summary_all.to_csv(out_dir / "summary.csv", index=False)
    metadata = {
        "recipe": "modelb_v2_full249_sgmember_warpsg",
        "profiles": selected,
        "feature_counts": {
            "full249": len(base_features),
            "sg_path": len(sg_cols),
            "member_path": len(member_cols),
            "warp_sg_path": len(warp_sg_cols),
            "cross_source": len(cross_cols),
            "modelb_v2_warpsg_rel": len(profile_map["modelb_v2_warpsg_rel"]),
        },
        "paths": {
            "xy": str(args.xy),
            "features": str(args.features),
            "full_oof": str(args.full_oof),
            "warp_oof": str(args.warp_oof),
            "sg_sidecar": str(args.sg_sidecar),
            "member_sidecar": str(args.member_sidecar),
            "warp_sg_sidecar": str(args.warp_sg_sidecar),
        },
        "private_safe_policy": (
            "Train uses OOF full249 and OOF WARP anchors. Deploy must compute "
            "full249 5fold mean and WARP test path before generating the same sidecars."
        ),
        "elapsed_seconds": time.time() - t0,
        "args": vars(args),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print("\n=== ModelB-v2 summary ===", flush=True)
    print(summary_all.to_string(index=False), flush=True)
    print(f"[done] out_dir={out_dir} elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
