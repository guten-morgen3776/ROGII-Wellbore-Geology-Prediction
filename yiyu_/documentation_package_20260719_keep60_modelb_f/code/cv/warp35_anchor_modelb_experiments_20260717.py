#!/usr/bin/env python3
"""Two targeted experiments (2026-07-17):

1) Loose pair-gate (the CV7.203 recipe: a1.0/cap12/m0/g0/w1), but replace full249
   anchor with warp35 = full249 + 0.35*(WARP-full249). OOF + LOWO.

2) True Scheme2 pool + ModelB-v2 with exact Scheme2 gate params, but replace
   full249 anchor value with warp35. OOF + LOWO-proxy.

Reuses well caches / traj_gr from scheme2_candidate_pool_20260716 when present.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
sys.path.insert(0, str(ROOT / "cv"))
import scheme2_candidate_pool_experiments_20260716 as S  # noqa: E402

OUT = ROOT / "cv/artifacts/warp35_anchor_modelb_20260717"
CACHE_SRC = ROOT / "cv/artifacts/scheme2_candidate_pool_20260716"

LOOSE_PAIR = S.GateParams(
    alpha=1.0,
    cap=12.0,
    margin=0.0,
    gap=0.0,
    req_wins=1,
    w_traj=0.5,
    w_gr=1.0,
    w_support=0.2,
)
SCHEME2_EXACT = S.GateParams(**S.SCHEME2_EXACT)


def score_row(name: str, protocol: str, params: S.GateParams, met: dict, diag: pd.DataFrame, buck: pd.DataFrame) -> dict:
    good = float(buck.loc[buck["bucket"] == "good_le5", "delta_mean_rmse"].iloc[0])
    vbad = float(buck.loc[buck["bucket"] == "very_bad_gt12", "delta_mean_rmse"].iloc[0])
    choice = diag["chosen"].value_counts().to_dict()
    applied = int(diag["applied"].sum())
    return {
        "experiment": name,
        "protocol": protocol,
        "params": params.name,
        **met,
        "applied_wells": applied,
        "applied_frac": applied / max(len(diag), 1),
        "good_bucket_delta": good,
        "very_bad_bucket_delta": vbad,
        "choice_counts": json.dumps(choice, sort_keys=True),
        **{f"p_{k}": v for k, v in asdict(params).items()},
    }


def run_one(
    name: str,
    protocol: str,
    wells,
    y,
    candidates: dict[str, np.ndarray],
    families: dict[str, str],
    order: tuple[str, ...],
    anchor: str,
    base_traj_gr: pd.DataFrame,
    caches,
    params: S.GateParams,
    full_ref: np.ndarray,
    full_lowo_rmse_by_well: dict,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    costs = S.add_support(base_traj_gr, candidates, families, order, caches)
    costs.to_parquet(out_dir / f"costs_{protocol}.parquet", index=False)
    pred, diag = S.conservative_candidate_gate(
        wells,
        candidates,
        costs,
        families=families,
        anchor_name=anchor,
        candidate_order=order,
        params=params,
    )
    met = S.diagnose(wells, y, pred)
    pw, buck = S.bucket_report(wells, y, full_ref, pred, full_lowo_rmse_by_well)
    row = score_row(name, protocol, params, met, diag, buck)
    np.save(out_dir / f"pred_{protocol}.npy", pred.astype(np.float32))
    diag.to_csv(out_dir / f"diag_{protocol}.csv", index=False)
    pw.to_csv(out_dir / f"per_well_{protocol}.csv", index=False)
    buck.to_csv(out_dir / f"bucket_{protocol}.csv", index=False)
    (out_dir / f"summary_{protocol}.json").write_text(json.dumps(row, indent=2, default=str) + "\n")
    print(
        f"[{name}/{protocol}] rmse={row['rmse']:.6f} level={row['level']:.4f} swing={row['swing']:.4f} "
        f"applied={row['applied_wells']} goodΔ={row['good_bucket_delta']:.4f} "
        f"choices={row['choice_counts']} elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=160)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    needed = ["well", "id", "target", "md_since", "dz", "gr", "last_tvt"]
    df = pd.read_parquet(S.CACHE / "Xy.parquet", columns=needed)
    wells = df["well"].astype(str).to_numpy()
    y = df["target"].to_numpy(np.float64)
    vecs = S.load_vectors()

    full_lowo_rmse_by_well = {}
    for wid, s, e in S.well_slices(wells):
        err = vecs["full249_lowo"][s:e] - y[s:e]
        full_lowo_rmse_by_well[wid] = float(np.sqrt(np.mean(err**2)))

    cache_path = CACHE_SRC / "well_caches.pkl"
    traj_path = CACHE_SRC / "traj_gr_all_candidates.parquet"
    if not cache_path.exists() or not traj_path.exists():
        raise FileNotFoundError(f"need caches from {CACHE_SRC}")
    caches = pickle.loads(cache_path.read_bytes())
    traj_gr = pd.read_parquet(traj_path)
    print(f"[cache] loaded {len(caches)} wells; traj_gr rows={len(traj_gr)}", flush=True)

    def subset_costs(mapping: dict[str, str]) -> pd.DataFrame:
        parts = []
        for logical, key in mapping.items():
            sub = traj_gr.loc[traj_gr["candidate"] == key, ["well", "traj_cost", "gr_cost"]].copy()
            sub["candidate"] = logical
            parts.append(sub)
        return pd.concat(parts, ignore_index=True)

    rows = []

    # Sanity: reproduce original loose pair-gate on raw full249 (expect ~7.203)
    ref_dir = OUT / "REF_loose_pair_full249_modelb"
    for protocol, mapping, cands, ref in [
        (
            "oof",
            {"full249": "full249_oof", "modelb_v2": "modelb_v2_oof"},
            {"full249": vecs["full249_oof"], "modelb_v2": vecs["modelb_v2_oof"]},
            vecs["full249_oof"],
        ),
        (
            "lowo_proxy",
            {"full249": "full249_lowo", "modelb_v2": "modelb_v2_lowo"},
            {"full249": vecs["full249_lowo"], "modelb_v2": vecs["modelb_v2_lowo"]},
            vecs["full249_lowo"],
        ),
    ]:
        order = ("full249", "modelb_v2")
        fam = {"full249": "gbdt_anchor", "modelb_v2": "gbdt_sgmember_warp"}
        rows.append(
            run_one(
                "REF_loose_pair_full249",
                protocol,
                wells,
                y,
                cands,
                fam,
                order,
                "full249",
                subset_costs(mapping),
                caches,
                LOOSE_PAIR,
                ref,
                full_lowo_rmse_by_well,
                ref_dir,
            )
        )

    # ----- Exp1: loose pair-gate, warp35 anchor -----
    e1 = OUT / "EXP1_loose_pair_warp35_modelb"
    for protocol, mapping, cands, ref in [
        (
            "oof",
            {"full249": "warp35_oof", "modelb_v2": "modelb_v2_oof"},
            {"full249": vecs["warp35_oof"], "modelb_v2": vecs["modelb_v2_oof"]},
            vecs["warp35_oof"],
        ),
        (
            "lowo_proxy",
            {"full249": "warp35_lowo", "modelb_v2": "modelb_v2_lowo"},
            {"full249": vecs["warp35_lowo"], "modelb_v2": vecs["modelb_v2_lowo"]},
            vecs["warp35_lowo"],
        ),
    ]:
        order = ("full249", "modelb_v2")
        fam = {"full249": "warp_anchor", "modelb_v2": "gbdt_sgmember_warp"}
        rows.append(
            run_one(
                "EXP1_loose_pair_warp35",
                protocol,
                wells,
                y,
                cands,
                fam,
                order,
                "full249",
                subset_costs(mapping),
                caches,
                LOOSE_PAIR,
                ref,
                full_lowo_rmse_by_well,
                e1,
            )
        )

    # ----- Exp2: true Scheme2 + ModelB, warp35 as anchor value -----
    e2 = OUT / "EXP2_scheme2_warp35_plus_modelb"
    for protocol, mapping, cands, ref in [
        (
            "oof",
            {
                "full249": "warp35_oof",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_oof",
            },
            {
                "full249": vecs["warp35_oof"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_oof"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": vecs["modelb_v2_oof"],
            },
            vecs["warp35_oof"],
        ),
        (
            "lowo_proxy",
            {
                "full249": "warp35_lowo",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_lowo",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_lowo",
            },
            {
                "full249": vecs["warp35_lowo"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_lowo"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": vecs["modelb_v2_lowo"],
            },
            vecs["warp35_lowo"],
        ),
    ]:
        order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "modelb_v2")
        fam = {
            "full249": "warp_anchor",
            "upf_level": "pf_level",
            "sg_prop": "sg_path",
            "upf_sg_modelb": "gbdt_pf_sg",
            "modelb_v2": "gbdt_sgmember_warp",
        }
        rows.append(
            run_one(
                "EXP2_scheme2_warp35_modelb",
                protocol,
                wells,
                y,
                cands,
                fam,
                order,
                "full249",
                subset_costs(mapping),
                caches,
                SCHEME2_EXACT,
                ref,
                full_lowo_rmse_by_well,
                e2,
            )
        )

    # Baselines for context
    for label, arr, protocol in [
        ("warp35_direct", vecs["warp35_oof"], "oof"),
        ("warp35_direct", vecs["warp35_lowo"], "lowo_proxy"),
        ("modelb_v2_direct", vecs["modelb_v2_oof"], "oof"),
        ("modelb_v2_direct", vecs["modelb_v2_lowo"], "lowo_proxy"),
        ("full249_direct", vecs["full249_oof"], "oof"),
        ("full249_direct", vecs["full249_lowo"], "lowo_proxy"),
    ]:
        met = S.diagnose(wells, y, arr)
        rows.append({"experiment": label, "protocol": protocol, "params": "direct", **met})

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary_all.csv", index=False)
    (OUT / "summary_all.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")

    print("\n=== SUMMARY ===", flush=True)
    show = summary[["experiment", "protocol", "params", "rmse", "level", "swing", "applied_wells", "good_bucket_delta", "choice_counts"]]
    print(show.to_string(index=False), flush=True)
    meta = {"elapsed_s": time.time() - t_all, "out": str(OUT), "n_jobs": args.n_jobs}
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[done] {OUT} elapsed={meta['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
