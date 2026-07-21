#!/usr/bin/env python3
"""ModelB-v3 x Anchor x Gate factorial ablation (2026-07-18).

Implements MODELB_V3_ANCHOR_GATE_FACTORIAL_ABLATION_PLAN_20260718.md.

Factor A: protected anchor  (WARP35 vs exp249)
Factor M: ModelB challenger (v2 vs v3)
Gate G:   strict Scheme2 (S) vs loose pair-gate (P)

Logical candidate slot names and family labels remain historical
(full249 / modelb_v2 / warp_anchor) even when arrays are replaced.
No gate thresholds, cost weights, or candidate families are tuned.

Evaluation caveat: WARP is five-model replay, not strict held-out OOF.
All cells are marked evaluation_strict_oof=false / quarantined.

LOWO policy: ModelB-v3 has no LOWO asset. Only v2 cells (S00/S10/P00/P10)
receive a supplemental LOWO-proxy protocol. v3 cells are OOF-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
sys.path.insert(0, str(ROOT / "cv"))
import scheme2_candidate_pool_experiments_20260716 as S  # noqa: E402

OUT = ROOT / "cv/artifacts/modelb_v3_gate_factorial_ablation_20260718"
SCHEME2_ART = ROOT / "cv/artifacts/scheme2_candidate_pool_20260716"
EXP249_ART = ROOT / "cv/artifacts/exp249_full249_warp_hmm_cv_20260718"
EXP249_COST = ROOT / "cv/artifacts/exp249_anchor_scheme2_pairgate_20260718/exp249_anchor_traj_gr.parquet"
HMM_PATH = EXP249_ART / "hmm_exp224_oof.npy"
EXP249_NPZ = EXP249_ART / "comparison_predictions.npz"
FOLDS_PATH = ROOT / "cv/sub6_run/artifacts/folds5.npz"
MODELB_V3_OOF = (
    ROOT
    / "cv/artifacts/public_train19_lgb5fold_20260709"
    / "modelb_v3_exp249_sgmember_warpsg/run_20260718_065838"
    / "modelb_v3_exp249_sgmember_warpsg_rel/oof.npy"
)
MODELB_V3_PKG = ROOT / "datasets_upload/rogii-modelb-v3-exp249-sgmember-warpsg-assets-v001"
HIST_S10 = ROOT / "cv/artifacts/exp249_anchor_scheme2_pairgate_20260718/E2_exp249_strict_scheme2_plus_modelb_v2/oof_replay"
HIST_P10 = ROOT / "cv/artifacts/exp249_anchor_scheme2_pairgate_20260718/E1_exp249_pairgate_modelb_v2/oof_replay"

STRICT = S.GateParams(alpha=0.70, cap=6.0, margin=0.75, gap=0.05, req_wins=1, w_traj=0.5, w_gr=1.0, w_support=0.2)
PAIR = S.GateParams(alpha=1.0, cap=12.0, margin=0.0, gap=0.0, req_wins=1, w_traj=0.5, w_gr=1.0, w_support=0.2)

SCHEME_ORDER = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "modelb_v2")
SCHEME_FAMILIES = {
    "full249": "warp_anchor",
    "upf_level": "pf_level",
    "sg_prop": "sg_path",
    "upf_sg_modelb": "gbdt_pf_sg",
    "modelb_v2": "gbdt_sgmember_warp",
}
PAIR_ORDER = ("full249", "modelb_v2")
PAIR_FAMILIES = {"full249": "warp_anchor", "modelb_v2": "gbdt_sgmember_warp"}

EXPECTED = {
    "S00": 7.10173859007076,
    "P00": 6.9571191792834135,
    "S10_hist": 7.090307757567187,
    "P10_hist": 6.8531130987184,
}

N_BOOT = 2000
RNG_SEED = 20260718


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extended_diagnose(wells: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict:
    base = S.diagnose(wells, y, pred)
    codes, _ = pd.factorize(wells.astype(str), sort=False)
    counts = np.bincount(codes).astype(np.float64)
    sse = np.bincount(codes, weights=(pred - y) ** 2, minlength=len(counts))
    pw = np.sqrt(sse / counts)
    mse = float(np.mean((pred - y) ** 2))
    return {
        **base,
        "mse": mse,
        "median_per_well_rmse": float(np.median(pw)),
        "p90_per_well_rmse": float(np.quantile(pw, 0.90)),
    }


def cost_norm_stats(costs: pd.DataFrame) -> dict:
    out = {}
    for col in [
        "traj_cost",
        "gr_cost",
        "support_cost",
        "traj_cost_z",
        "gr_cost_z",
        "support_cost_z",
    ]:
        if col not in costs.columns:
            continue
        vals = costs[col].to_numpy(np.float64)
        out[col] = {
            "median": float(np.nanmedian(vals)),
            "iqr": float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25)),
            "min": float(np.nanmin(vals)),
            "max": float(np.nanmax(vals)),
        }
    return out


def eligibility_failures(diag: pd.DataFrame, params: S.GateParams, anchor_name: str = "full249") -> pd.DataFrame:
    rows = []
    non_anchor = diag.loc[diag["top_candidate"].astype(str) != anchor_name].copy()
    if len(non_anchor) == 0:
        return pd.DataFrame(
            columns=["failure_mode", "n_wells", "n_applied_anyway"]
        )
    margin_fail = non_anchor["margin_vs_anchor"].to_numpy(np.float64) < params.margin
    gap_fail = non_anchor["top_gap"].to_numpy(np.float64) < params.gap
    wins_fail = non_anchor["wins"].to_numpy(np.int64) < params.req_wins
    applied = non_anchor["applied"].to_numpy(np.int64) == 1
    modes = {
        "margin_failure": margin_fail & ~gap_fail & ~wins_fail,
        "gap_failure": ~margin_fail & gap_fail & ~wins_fail,
        "req_wins_failure": ~margin_fail & ~gap_fail & wins_fail,
        "multiple_failures": (margin_fail.astype(int) + gap_fail.astype(int) + wins_fail.astype(int)) >= 2,
        "eligible_applied": (~margin_fail) & (~gap_fail) & (~wins_fail) & applied,
        "eligible_not_applied": (~margin_fail) & (~gap_fail) & (~wins_fail) & (~applied),
        "any_non_anchor_top": np.ones(len(non_anchor), dtype=bool),
    }
    for mode, mask in modes.items():
        sub = non_anchor.loc[mask]
        rows.append(
            {
                "failure_mode": mode,
                "n_wells": int(len(sub)),
                "n_applied_anyway": int(sub["applied"].sum()) if len(sub) else 0,
            }
        )
    return pd.DataFrame(rows)


def group_report(wells, y, anchor, pred, diag) -> pd.DataFrame:
    applied = set(diag.loc[diag["applied"] == 1, "well"].astype(str))
    rows = []
    all_wells = set(diag["well"].astype(str))
    for group, selected in [("changed", applied), ("unchanged", all_wells - applied)]:
        mask = np.isin(wells.astype(str), list(selected)) if selected else np.zeros(len(wells), dtype=bool)
        if not mask.any():
            rows.append(
                {
                    "group": group,
                    "n_wells": 0,
                    "n_rows": 0,
                    "anchor_rmse": np.nan,
                    "pred_rmse": np.nan,
                    "delta_rmse": np.nan,
                    "max_abs_move": np.nan,
                    "mean_abs_move": np.nan,
                }
            )
            continue
        move = pred[mask] - anchor[mask]
        a_rmse = float(np.sqrt(np.mean((anchor[mask] - y[mask]) ** 2)))
        p_rmse = float(np.sqrt(np.mean((pred[mask] - y[mask]) ** 2)))
        rows.append(
            {
                "group": group,
                "n_wells": int(len(selected)),
                "n_rows": int(mask.sum()),
                "anchor_rmse": a_rmse,
                "pred_rmse": p_rmse,
                "delta_rmse": p_rmse - a_rmse,
                "max_abs_move": float(np.max(np.abs(move))),
                "mean_abs_move": float(np.mean(np.abs(move))),
            }
        )
    return pd.DataFrame(rows)


def candidate_source_report(wells, y, anchor, pred, diag, per_well) -> pd.DataFrame:
    rows = []
    chosen_by_well = dict(zip(diag["well"].astype(str), diag["chosen"].astype(str)))
    row_choice = np.fromiter((chosen_by_well[str(w)] for w in wells), dtype="U32", count=len(wells))
    for candidate, well_group in per_well.groupby("chosen", sort=False):
        mask = row_choice == str(candidate)
        a_rmse = float(np.sqrt(np.mean((anchor[mask] - y[mask]) ** 2))) if mask.any() else np.nan
        p_rmse = float(np.sqrt(np.mean((pred[mask] - y[mask]) ** 2))) if mask.any() else np.nan
        sse_gain = float(np.sum((anchor[mask] - y[mask]) ** 2) - np.sum((pred[mask] - y[mask]) ** 2)) if mask.any() else 0.0
        improved = int((well_group["pred_rmse"] < well_group["full_ref_rmse"]).sum())
        worsened = int((well_group["pred_rmse"] > well_group["full_ref_rmse"]).sum())
        rows.append(
            {
                "candidate": str(candidate),
                "n_wells": int(len(well_group)),
                "n_rows": int(mask.sum()),
                "improved_wells": improved,
                "worsened_wells": worsened,
                "hit_rate": improved / max(improved + worsened, 1),
                "anchor_pooled_rmse": a_rmse,
                "pred_pooled_rmse": p_rmse,
                "delta_pooled_rmse": p_rmse - a_rmse if mask.any() else np.nan,
                "sse_gain": sse_gain,
                "mean_well_delta_rmse": float((well_group["pred_rmse"] - well_group["full_ref_rmse"]).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["candidate"]).reset_index(drop=True)


def bucket_pooled(wells, y, pred, per_well) -> pd.DataFrame:
    """Augment existing mean-per-well buckets with pooled RMSE and coverage."""
    well_to_bucket = {}
    for _, r in per_well.iterrows():
        lr = float(r["full_lowo_rmse"])
        if lr <= 5:
            b = "good_le5"
        elif lr <= 8:
            b = "mid_5_8"
        elif lr <= 12:
            b = "bad_8_12"
        else:
            b = "very_bad_gt12"
        well_to_bucket[str(r["well"])] = b
    choice = dict(zip(per_well["well"].astype(str), per_well["chosen"].astype(str)))
    applied = dict(zip(per_well["well"].astype(str), per_well["applied"].astype(int)))
    rows = []
    for name in ["good_le5", "mid_5_8", "bad_8_12", "very_bad_gt12", "all"]:
        if name == "all":
            mask = np.ones(len(wells), dtype=bool)
            wells_in = set(per_well["well"].astype(str))
        else:
            wells_in = {w for w, b in well_to_bucket.items() if b == name}
            mask = np.isin(wells.astype(str), list(wells_in))
        g = per_well.loc[per_well["well"].astype(str).isin(wells_in)]
        n_applied = int(sum(applied.get(str(w), 0) for w in wells_in))
        n_modelb = int(sum(1 for w in wells_in if choice.get(str(w)) == "modelb_v2"))
        pooled = float(np.sqrt(np.mean((pred[mask] - y[mask]) ** 2))) if mask.any() else np.nan
        rows.append(
            {
                "bucket": name,
                "n_wells": int(len(wells_in)),
                "n_rows": int(mask.sum()),
                "pooled_rmse": pooled,
                "mean_per_well_rmse": float(g["pred_rmse"].mean()) if len(g) else np.nan,
                "applied_wells": n_applied,
                "applied_frac": n_applied / max(len(wells_in), 1),
                "modelb_selected_wells": n_modelb,
                "modelb_selected_frac": n_modelb / max(len(wells_in), 1),
                "improved": int((g["pred_rmse"] < g["full_ref_rmse"]).sum()) if len(g) else 0,
                "worsened": int((g["pred_rmse"] > g["full_ref_rmse"]).sum()) if len(g) else 0,
                "sse_gain": float(g["sse_gain"].sum()) if len(g) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def risk_metrics(per_well: pd.DataFrame, control_per_well: pd.DataFrame | None) -> dict:
    pw = per_well.copy()
    if control_per_well is not None:
        ctrl = control_per_well.set_index("well")["pred_rmse"]
        pw["ctrl_rmse"] = pw["well"].map(ctrl)
        pw["delta_vs_ctrl"] = pw["pred_rmse"] - pw["ctrl_rmse"]
        pw["sse_gain_vs_ctrl"] = (pw["n"] * (pw["ctrl_rmse"] ** 2 - pw["pred_rmse"] ** 2)).astype(float)
        gains = pw["sse_gain_vs_ctrl"].to_numpy(np.float64)
    else:
        gains = pw["sse_gain"].to_numpy(np.float64)
        pw["delta_vs_ctrl"] = pw["pred_rmse"] - pw["full_ref_rmse"]
        pw["sse_gain_vs_ctrl"] = gains
    net = float(gains.sum())
    pos = gains[gains > 0]
    neg = gains[gains < 0]
    order_gain = np.argsort(-gains)
    top1 = float(gains[order_gain[0]]) if len(gains) else 0.0
    top5 = float(gains[order_gain[:5]].sum()) if len(gains) else 0.0
    top10 = float(gains[order_gain[:10]].sum()) if len(gains) else 0.0
    order_loss = np.argsort(gains)
    top1_loss = float(gains[order_loss[0]]) if len(gains) else 0.0
    top5_loss = float(gains[order_loss[:5]].sum()) if len(gains) else 0.0
    return {
        "net_sse_gain": net,
        "top1_gain_share": top1 / net if abs(net) > 1e-9 else np.nan,
        "top5_gain_share": top5 / net if abs(net) > 1e-9 else np.nan,
        "top10_gain_share": top10 / net if abs(net) > 1e-9 else np.nan,
        "top1_loss_offset": top1_loss,
        "top5_loss_offset": top5_loss,
        "worst_well_delta_rmse": float(pw["delta_vs_ctrl"].max()) if len(pw) else np.nan,
        "best_well_delta_rmse": float(pw["delta_vs_ctrl"].min()) if len(pw) else np.nan,
        "gain_p50": float(np.quantile(pos, 0.50)) if len(pos) else np.nan,
        "gain_p90": float(np.quantile(pos, 0.90)) if len(pos) else np.nan,
        "loss_p50": float(np.quantile(neg, 0.50)) if len(neg) else np.nan,
        "loss_p10": float(np.quantile(neg, 0.10)) if len(neg) else np.nan,
        "n_improved_wells": int((pw["delta_vs_ctrl"] < 0).sum()),
        "n_worsened_wells": int((pw["delta_vs_ctrl"] > 0).sum()),
        "positive_sse_total": float(pos.sum()) if len(pos) else 0.0,
        "negative_sse_total": float(neg.sum()) if len(neg) else 0.0,
    }


def choice_category(name: str) -> str:
    if name == "full249":
        return "anchor"
    if name == "modelb_v2":
        return "ModelB"
    return "side"


def switch_matrix(control_diag: pd.DataFrame, new_diag: pd.DataFrame, wells, y, ctrl_pred, new_pred) -> pd.DataFrame:
    merged = control_diag[["well", "chosen"]].merge(
        new_diag[["well", "chosen"]],
        on="well",
        suffixes=("_ctrl", "_new"),
        validate="one_to_one",
    )
    merged["cat_ctrl"] = merged["chosen_ctrl"].map(choice_category)
    merged["cat_new"] = merged["chosen_new"].map(choice_category)
    merged["transition"] = merged["cat_ctrl"] + " -> " + merged["cat_new"]
    # refine side->side same/different
    mask_ss = (merged["cat_ctrl"] == "side") & (merged["cat_new"] == "side")
    same = merged["chosen_ctrl"] == merged["chosen_new"]
    merged.loc[mask_ss & same, "transition"] = "side -> same side"
    merged.loc[mask_ss & ~same, "transition"] = "side -> different side"
    # ModelB -> ModelB stays ModelB -> ModelB (value may change)

    well_to_trans = dict(zip(merged["well"].astype(str), merged["transition"]))
    rows = []
    for trans, g in merged.groupby("transition", sort=False):
        sel = set(g["well"].astype(str))
        mask = np.isin(wells.astype(str), list(sel))
        ctrl_rmse = float(np.sqrt(np.mean((ctrl_pred[mask] - y[mask]) ** 2))) if mask.any() else np.nan
        new_rmse = float(np.sqrt(np.mean((new_pred[mask] - y[mask]) ** 2))) if mask.any() else np.nan
        sse_gain = float(np.sum((ctrl_pred[mask] - y[mask]) ** 2) - np.sum((new_pred[mask] - y[mask]) ** 2)) if mask.any() else 0.0
        # per-well improved
        pw_ctrl = {}
        pw_new = {}
        for wid, s, e in S.well_slices(wells):
            if wid not in sel:
                continue
            pw_ctrl[wid] = float(np.sqrt(np.mean((ctrl_pred[s:e] - y[s:e]) ** 2)))
            pw_new[wid] = float(np.sqrt(np.mean((new_pred[s:e] - y[s:e]) ** 2)))
        improved = sum(1 for w in sel if pw_new[w] < pw_ctrl[w])
        worsened = sum(1 for w in sel if pw_new[w] > pw_ctrl[w])
        rows.append(
            {
                "transition": trans,
                "n_wells": int(len(sel)),
                "n_rows": int(mask.sum()),
                "control_rmse": ctrl_rmse,
                "new_rmse": new_rmse,
                "sse_gain": sse_gain,
                "improved_wells": improved,
                "worsened_wells": worsened,
            }
        )
    return pd.DataFrame(rows).sort_values(["transition"]).reset_index(drop=True)


def well_sse_table(wells, y, pred) -> pd.DataFrame:
    rows = []
    for wid, s, e in S.well_slices(wells):
        err2 = (pred[s:e] - y[s:e]) ** 2
        rows.append({"well": wid, "n": e - s, "sse": float(err2.sum()), "rmse": float(np.sqrt(err2.mean()))})
    return pd.DataFrame(rows)


def bootstrap_delta(ctrl_well: pd.DataFrame, new_well: pd.DataFrame, n_boot: int = N_BOOT, seed: int = RNG_SEED) -> dict:
    m = ctrl_well.merge(new_well, on="well", suffixes=("_ctrl", "_new"), validate="one_to_one")
    n = m["n_ctrl"].to_numpy(np.float64)
    sse_c = m["sse_ctrl"].to_numpy(np.float64)
    sse_n = m["sse_new"].to_numpy(np.float64)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(m))
    d_mse = np.empty(n_boot, dtype=np.float64)
    d_rmse = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        samp = rng.choice(idx, size=len(idx), replace=True)
        rows = n[samp].sum()
        mse_c = sse_c[samp].sum() / rows
        mse_n = sse_n[samp].sum() / rows
        d_mse[i] = mse_n - mse_c
        d_rmse[i] = np.sqrt(mse_n) - np.sqrt(mse_c)
    return {
        "delta_mse": float(np.mean((sse_n.sum() / n.sum()) - (sse_c.sum() / n.sum()))),
        "delta_rmse": float(np.sqrt(sse_n.sum() / n.sum()) - np.sqrt(sse_c.sum() / n.sum())),
        "bootstrap_mse_low": float(np.quantile(d_mse, 0.025)),
        "bootstrap_mse_high": float(np.quantile(d_mse, 0.975)),
        "bootstrap_rmse_low": float(np.quantile(d_rmse, 0.025)),
        "bootstrap_rmse_high": float(np.quantile(d_rmse, 0.975)),
        "n_boot": n_boot,
    }


def fold_metrics(name, protocol, wells, y, anchor, pred, folds, control_pred=None, same_anchor_v2_pred=None):
    rows = []
    for fold in range(5):
        idx = folds[f"va_{fold}"]
        met = extended_diagnose(wells[idx], y[idx], pred[idx])
        a_met = extended_diagnose(wells[idx], y[idx], anchor[idx])
        row = {
            "id": name,
            "protocol": protocol,
            "fold": fold + 1,
            "n_rows": int(len(idx)),
            "n_wells": int(pd.Series(wells[idx]).nunique()),
            "rmse": met["rmse"],
            "mse": met["mse"],
            "level": met["level"],
            "swing": met["swing"],
            "mean_per_well_rmse": met["mean_per_well_rmse"],
            "anchor_rmse": a_met["rmse"],
            "delta_rmse_vs_anchor": met["rmse"] - a_met["rmse"],
        }
        if control_pred is not None:
            c_met = extended_diagnose(wells[idx], y[idx], control_pred[idx])
            row["control_rmse"] = c_met["rmse"]
            row["delta_rmse_vs_control"] = met["rmse"] - c_met["rmse"]
        if same_anchor_v2_pred is not None:
            v2_met = extended_diagnose(wells[idx], y[idx], same_anchor_v2_pred[idx])
            row["same_anchor_v2_rmse"] = v2_met["rmse"]
            row["delta_rmse_vs_same_anchor_v2"] = met["rmse"] - v2_met["rmse"]
        rows.append(row)
    return rows


def _traj_gr_one(args):
    wc, name, cand = args
    return {
        "well": wc["well"],
        "candidate": name,
        "traj_cost": S.trajectory_cost(cand, wc["md"], wc["dz"]),
        "gr_cost": S.datum_cost(cand, wc["gr"], wc["last_tvt"], wc["tw_tvt"], wc["tw_gr_cal"], wc["sigma"]),
    }


def compute_traj_gr_parallel(caches, candidates: dict[str, np.ndarray], n_jobs: int) -> pd.DataFrame:
    tasks = []
    for wc in caches:
        s, e = wc["s"], wc["e"]
        for name, arr in candidates.items():
            tasks.append((wc, name, np.asarray(arr[s:e], dtype=np.float64)))
    rows = []
    chunk = max(32, len(tasks) // max(n_jobs * 4, 1))
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        for row in ex.map(_traj_gr_one, tasks, chunksize=chunk):
            rows.append(row)
    return pd.DataFrame(rows)


def run_cell(
    *,
    cell_id: str,
    cell_dir_name: str,
    gate: str,
    anchor_version: str,
    model_version: str,
    protocol: str,
    wells,
    y,
    candidates,
    families,
    order,
    base_costs,
    caches,
    params,
    full_lowo_rmse_by_well,
    folds,
    control_bundle=None,
    same_anchor_v2_bundle=None,
) -> dict:
    out_dir = OUT / cell_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    costs = S.add_support(base_costs, candidates, families, order, caches)
    pred, diag = S.conservative_candidate_gate(
        wells,
        candidates,
        costs,
        families=families,
        anchor_name="full249",
        candidate_order=order,
        params=params,
    )
    anchor = candidates["full249"]
    metrics = extended_diagnose(wells, y, pred)
    per_well, buckets_legacy = S.bucket_report(wells, y, anchor, pred, full_lowo_rmse_by_well)
    per_well = per_well.merge(diag[["well", "chosen", "applied", "top_candidate"]], on="well", how="left", validate="one_to_one")
    buckets = bucket_pooled(wells, y, pred, per_well)
    # merge legacy mean deltas for compatibility
    buckets = buckets.merge(
        buckets_legacy[["bucket", "delta_mean_rmse", "sse_share"]],
        on="bucket",
        how="left",
    )
    groups = group_report(wells, y, anchor, pred, diag)
    choices = diag["chosen"].value_counts().rename_axis("candidate").reset_index(name="n_wells")
    source = candidate_source_report(wells, y, anchor, pred, diag, per_well)
    elig = eligibility_failures(diag, params)
    ctrl_pw = control_bundle["per_well"] if control_bundle else None
    risk = risk_metrics(per_well, ctrl_pw)
    fold_rows = fold_metrics(
        cell_id,
        protocol,
        wells,
        y,
        anchor,
        pred,
        folds,
        control_pred=control_bundle["pred"] if control_bundle else None,
        same_anchor_v2_pred=same_anchor_v2_bundle["pred"] if same_anchor_v2_bundle else None,
    )
    switch = None
    if control_bundle is not None:
        switch = switch_matrix(control_bundle["diag"], diag, wells, y, control_bundle["pred"], pred)

    # move invariant
    max_move = float(np.max(np.abs(pred - anchor)))
    expected_cap = params.alpha * params.cap + 1e-6
    move_ok = bool(max_move <= expected_cap + 1e-6)
    unchanged_mask = np.isin(wells.astype(str), list(set(diag.loc[diag["applied"] == 0, "well"].astype(str))))
    unchanged_equal = bool(np.allclose(pred[unchanged_mask], anchor[unchanged_mask], atol=0.0, rtol=0.0)) if unchanged_mask.any() else True

    norm_stats = cost_norm_stats(costs)
    well_sse = well_sse_table(wells, y, pred)

    summary = {
        "id": cell_id,
        "gate": gate,
        "anchor_version": anchor_version,
        "model_version": model_version,
        "protocol": protocol,
        "candidate_order": list(order),
        "candidate_families": families,
        "params": asdict(params),
        **metrics,
        "applied_wells": int(diag["applied"].sum()),
        "applied_frac": float(diag["applied"].mean()),
        "top_candidate_counts": {str(k): int(v) for k, v in diag["top_candidate"].value_counts().items()},
        "choice_counts": {str(k): int(v) for k, v in diag["chosen"].value_counts().items()},
        "stay_anchor_wells": int((diag["chosen"] == "full249").sum()),
        "max_abs_move": max_move,
        "move_invariant_ok": move_ok,
        "unchanged_rows_equal_anchor": unchanged_equal,
        "evaluation_strict_oof": False,
        "promotion_status": "quarantined",
        "cost_norm_stats": norm_stats,
        "risk": risk,
        "elapsed_s": time.time() - t0,
    }

    np.save(out_dir / "pred.npy", pred.astype(np.float32))
    costs.to_parquet(out_dir / "costs.parquet", index=False)
    diag.to_csv(out_dir / "well_diag.csv", index=False)
    per_well.to_csv(out_dir / "per_well.csv", index=False)
    buckets.to_csv(out_dir / "buckets.csv", index=False)
    groups.to_csv(out_dir / "changed_unchanged.csv", index=False)
    choices.to_csv(out_dir / "candidate_choice_counts.csv", index=False)
    source.to_csv(out_dir / "candidate_source_metrics.csv", index=False)
    elig.to_csv(out_dir / "eligibility_failures.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    well_sse.to_csv(out_dir / "well_sse.csv", index=False)
    if switch is not None:
        switch.to_csv(out_dir / "switch_vs_control.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    print(
        f"[{cell_id}/{protocol}] rmse={summary['rmse']:.6f} mse={summary['mse']:.6f} "
        f"level={summary['level']:.6f} swing={summary['swing']:.6f} "
        f"applied={summary['applied_wells']} choices={summary['choice_counts']} "
        f"elapsed={summary['elapsed_s']:.1f}s",
        flush=True,
    )
    return {
        "summary": summary,
        "fold_rows": fold_rows,
        "buckets": buckets.assign(id=cell_id, protocol=protocol),
        "source": source.assign(id=cell_id, protocol=protocol),
        "switch": switch.assign(id=cell_id, protocol=protocol) if switch is not None else None,
        "risk_row": {"id": cell_id, "protocol": protocol, "gate": gate, "anchor_version": anchor_version, "model_version": model_version, **risk},
        "pred": pred,
        "diag": diag,
        "per_well": per_well,
        "well_sse": well_sse,
        "anchor": anchor,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=132)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    df = pd.read_parquet(S.CACHE / "Xy.parquet", columns=["well", "id", "target", "md_since", "dz", "gr", "last_tvt"])
    wells = df["well"].astype(str).to_numpy()
    y = df["target"].to_numpy(np.float64)
    vecs = S.load_vectors()
    hmm = np.load(HMM_PATH).astype(np.float64)
    with np.load(EXP249_NPZ) as saved:
        exp249_ref = saved["exp249_official_60_20_20"].astype(np.float64)

    warp35_oof = 0.65 * vecs["full249_oof"] + 0.35 * vecs["warp"]
    # load_vectors already has warp35_oof via blend; assert parity
    assert float(np.max(np.abs(warp35_oof - vecs["warp35_oof"]))) < 1e-9
    exp249_oof = 0.60 * vecs["full249_oof"] + 0.20 * vecs["warp"] + 0.20 * hmm
    max_diff = float(np.max(np.abs(exp249_oof - exp249_ref)))
    if max_diff > 1e-4:
        raise RuntimeError(f"exp249 reconstruction mismatch: max_abs={max_diff}")

    modelb_v3_oof = np.load(MODELB_V3_OOF).astype(np.float64)
    if not all(
        len(v) == len(y)
        for v in [warp35_oof, exp249_oof, modelb_v3_oof, vecs["modelb_v2_oof"], vecs["modelb_v2_lowo"]]
    ):
        raise RuntimeError("candidate row count mismatch")

    folds = np.load(FOLDS_PATH, allow_pickle=False)
    validation_hits = np.zeros(len(y), dtype=np.int8)
    for fold in range(5):
        validation_hits[folds[f"va_{fold}"]] += 1
    if not np.all(validation_hits == 1):
        raise RuntimeError("fixed-fold validation indices are not a row partition")
    fold_counts = {f"va_{i}": int(len(folds[f"va_{i}"])) for i in range(5)}
    expected_fold = {0: 757738, 1: 756650, 2: 756255, 3: 757101, 4: 756245}
    for i, n in expected_fold.items():
        if fold_counts[f"va_{i}"] != n:
            raise RuntimeError(f"fold {i} row count mismatch: {fold_counts[f'va_{i}']} != {n}")

    caches = pickle.loads((SCHEME2_ART / "well_caches.pkl").read_bytes())
    cached_costs = pd.read_parquet(SCHEME2_ART / "traj_gr_all_candidates.parquet")
    exp249_costs = pd.read_parquet(EXP249_COST)
    if len(caches) != pd.Series(wells).nunique():
        raise RuntimeError("well-cache cohort mismatch")

    print(f"[cost] computing ModelB-v3 traj/GR with {args.n_jobs} workers", flush=True)
    t_cost = time.time()
    v3_costs = compute_traj_gr_parallel(caches, {"modelb_v3_oof": modelb_v3_oof}, n_jobs=args.n_jobs)
    v3_costs.to_parquet(OUT / "modelb_v3_traj_gr.parquet", index=False)
    print(f"[cost] modelb_v3 traj/gr done in {time.time()-t_cost:.1f}s rows={len(v3_costs)}", flush=True)

    def base_costs(mapping: dict[str, str]) -> pd.DataFrame:
        parts = []
        for logical, source in mapping.items():
            if source.startswith("exp249_"):
                table = exp249_costs
            elif source.startswith("modelb_v3_"):
                table = v3_costs
            else:
                table = cached_costs
            sub = table.loc[table["candidate"] == source, ["well", "traj_cost", "gr_cost"]].copy()
            if len(sub) != len(caches):
                raise RuntimeError(f"missing cost rows for {source}: {len(sub)}")
            sub["candidate"] = logical
            parts.append(sub)
        return pd.concat(parts, ignore_index=True)

    full_lowo_rmse_by_well = {}
    for wid, s, e in S.well_slices(wells):
        full_lowo_rmse_by_well[wid] = float(np.sqrt(np.mean((vecs["full249_lowo"][s:e] - y[s:e]) ** 2)))

    # Direct model metrics for reference
    direct_rows = []
    for name, arr in [
        ("full249", vecs["full249_oof"]),
        ("warp35", warp35_oof),
        ("exp249", exp249_oof),
        ("modelb_v2", vecs["modelb_v2_oof"]),
        ("modelb_v3", modelb_v3_oof),
    ]:
        m = extended_diagnose(wells, y, arr)
        direct_rows.append({"id": f"direct_{name}", "protocol": "oof_replay", **m})

    cell_specs = [
        # id, dirname, gate, anchor_ver, model_ver, params, order, families, has_lowo
        ("S00", "S00_control_scheme2_warp35_v2", "scheme2", "WARP35", "ModelB-v2", STRICT, SCHEME_ORDER, SCHEME_FAMILIES, True),
        ("S01", "S01_scheme2_warp35_v3", "scheme2", "WARP35", "ModelB-v3", STRICT, SCHEME_ORDER, SCHEME_FAMILIES, False),
        ("S10", "S10_scheme2_exp249_v2", "scheme2", "exp249", "ModelB-v2", STRICT, SCHEME_ORDER, SCHEME_FAMILIES, True),
        ("S11", "S11_scheme2_exp249_v3", "scheme2", "exp249", "ModelB-v3", STRICT, SCHEME_ORDER, SCHEME_FAMILIES, False),
        ("P00", "P00_control_pair_warp35_v2", "pair", "WARP35", "ModelB-v2", PAIR, PAIR_ORDER, PAIR_FAMILIES, True),
        ("P01", "P01_pair_warp35_v3", "pair", "WARP35", "ModelB-v3", PAIR, PAIR_ORDER, PAIR_FAMILIES, False),
        ("P10", "P10_pair_exp249_v2", "pair", "exp249", "ModelB-v2", PAIR, PAIR_ORDER, PAIR_FAMILIES, True),
        ("P11", "P11_pair_exp249_v3", "pair", "exp249", "ModelB-v3", PAIR, PAIR_ORDER, PAIR_FAMILIES, False),
    ]

    def build_cands_and_mapping(anchor_version, model_version, protocol, order):
        if protocol == "oof_replay":
            anchor = warp35_oof if anchor_version == "WARP35" else exp249_oof
            model = vecs["modelb_v2_oof"] if model_version == "ModelB-v2" else modelb_v3_oof
            sg = vecs["sg_prop_oof"]
            anchor_cost = "warp35_oof" if anchor_version == "WARP35" else "exp249_oof"
            model_cost = "modelb_v2_oof" if model_version == "ModelB-v2" else "modelb_v3_oof"
            sg_cost = "sg_prop_oof"
        else:
            # LOWO-proxy only for v2
            if model_version != "ModelB-v2":
                raise RuntimeError("LOWO not allowed for ModelB-v3")
            warp35_lowo = 0.65 * vecs["full249_lowo"] + 0.35 * vecs["warp"]
            exp249_lowo = 0.60 * vecs["full249_lowo"] + 0.20 * vecs["warp"] + 0.20 * hmm
            anchor = warp35_lowo if anchor_version == "WARP35" else exp249_lowo
            model = vecs["modelb_v2_lowo"]
            sg = vecs["sg_prop_lowo"]
            anchor_cost = "warp35_lowo" if anchor_version == "WARP35" else "exp249_lowo"
            model_cost = "modelb_v2_lowo"
            sg_cost = "sg_prop_lowo"
        cands = {"full249": anchor, "modelb_v2": model}
        mapping = {"full249": anchor_cost, "modelb_v2": model_cost}
        if "upf_level" in order:
            cands["upf_level"] = vecs["upf_level"]
            cands["sg_prop"] = sg
            cands["upf_sg_modelb"] = vecs["upf_sg_modelb"]
            mapping["upf_level"] = "upf_level"
            mapping["sg_prop"] = sg_cost
            mapping["upf_sg_modelb"] = "upf_sg_modelb"
        return cands, mapping

    bundles: dict[tuple[str, str], dict] = {}
    all_summaries = []
    all_folds = []
    all_buckets = []
    all_sources = []
    all_switches = []
    all_risks = []

    # Run OOF for all cells in order so controls exist first
    for cell_id, dirname, gate, anchor_ver, model_ver, params, order, families, has_lowo in cell_specs:
        for protocol in (["oof_replay"] + (["lowo_proxy_replay"] if has_lowo else [])):
            cands, mapping = build_cands_and_mapping(anchor_ver, model_ver, protocol, order)
            # Control is always *00 for that gate+protocol
            control_bundle = bundles.get((f"{cell_id[0]}00", protocol)) if cell_id[1:] != "00" else None
            # Same-anchor v2: S01->S00, S11->S10, P01->P00, P11->P10
            same_anchor_v2 = None
            if model_ver == "ModelB-v3":
                same_anchor_v2 = bundles.get((f"{cell_id[0]}{cell_id[1]}0", protocol))

            # LOWO control only exists for v2 cells; for consistency when protocol is lowo, control is *00 lowo
            bundle = run_cell(
                cell_id=cell_id,
                cell_dir_name=dirname if protocol == "oof_replay" else f"{dirname}/lowo_proxy",
                gate=gate,
                anchor_version=anchor_ver,
                model_version=model_ver,
                protocol=protocol,
                wells=wells,
                y=y,
                candidates=cands,
                families=families,
                order=order,
                base_costs=base_costs(mapping),
                caches=caches,
                params=params,
                full_lowo_rmse_by_well=full_lowo_rmse_by_well,
                folds=folds,
                control_bundle=control_bundle,
                same_anchor_v2_bundle=same_anchor_v2,
            )
            bundles[(cell_id, protocol)] = bundle
            all_summaries.append(bundle["summary"])
            all_folds.extend(bundle["fold_rows"])
            all_buckets.append(bundle["buckets"])
            all_sources.append(bundle["source"])
            if bundle["switch"] is not None:
                all_switches.append(bundle["switch"])
            all_risks.append(bundle["risk_row"])

    # Parity checks
    parity = {}
    for cid, expected in [("S00", EXPECTED["S00"]), ("P00", EXPECTED["P00"])]:
        got = bundles[(cid, "oof_replay")]["summary"]["rmse"]
        parity[cid] = {"expected": expected, "got": got, "abs_diff": abs(got - expected), "ok": abs(got - expected) <= 1e-5}
        if not parity[cid]["ok"]:
            print(f"[PARITY FAIL] {cid}: expected {expected:.10f} got {got:.10f} diff={parity[cid]['abs_diff']}", flush=True)
        else:
            print(f"[PARITY OK] {cid}: {got:.10f}", flush=True)
    for cid, key in [("S10", "S10_hist"), ("P10", "P10_hist")]:
        got = bundles[(cid, "oof_replay")]["summary"]["rmse"]
        expected = EXPECTED[key]
        parity[cid] = {
            "expected_hist": expected,
            "got": got,
            "abs_diff": abs(got - expected),
            "note": "historical used logical slot name exp249/family exp249_anchor; this run keeps full249/warp_anchor",
            "ok_within_1e5": abs(got - expected) <= 1e-5,
        }
        print(f"[HIST CMP] {cid}: hist={expected:.10f} got={got:.10f} diff={parity[cid]['abs_diff']:.3e}", flush=True)

    # Factorial contrasts on OOF
    contrast_defs = {
        "scheme2": [
            ("anchor_effect_at_v2", "S10", "S00"),
            ("model_effect_at_WARP35", "S01", "S00"),
            ("model_effect_at_exp249", "S11", "S10"),
            ("anchor_effect_at_v3", "S11", "S01"),
            ("joint_effect", "S11", "S00"),
            ("interaction", None, None),  # special
        ],
        "pair": [
            ("anchor_effect_at_v2", "P10", "P00"),
            ("model_effect_at_WARP35", "P01", "P00"),
            ("model_effect_at_exp249", "P11", "P10"),
            ("anchor_effect_at_v3", "P11", "P01"),
            ("joint_effect", "P11", "P00"),
            ("interaction", None, None),
        ],
    }

    contrast_rows = []
    boot_rows = []
    for gate, defs in contrast_defs.items():
        prefix = "S" if gate == "scheme2" else "P"
        c00 = bundles[(f"{prefix}00", "oof_replay")]
        c01 = bundles[(f"{prefix}01", "oof_replay")]
        c10 = bundles[(f"{prefix}10", "oof_replay")]
        c11 = bundles[(f"{prefix}11", "oof_replay")]
        cells = {"00": c00, "01": c01, "10": c10, "11": c11}

        def metrics_of(b):
            return b["summary"]

        for name, a, b in defs:
            if name == "interaction":
                # MSE interaction = mse11 - mse10 - mse01 + mse00
                m00, m01, m10, m11 = [metrics_of(cells[k]) for k in ("00", "01", "10", "11")]
                d_mse = m11["mse"] - m10["mse"] - m01["mse"] + m00["mse"]
                d_rmse = m11["rmse"] - m10["rmse"] - m01["rmse"] + m00["rmse"]  # descriptive
                d_level = m11["level"] - m10["level"] - m01["level"] + m00["level"]
                d_swing = m11["swing"] - m10["swing"] - m01["swing"] + m00["swing"]
                d_app = m11["applied_wells"] - m10["applied_wells"] - m01["applied_wells"] + m00["applied_wells"]
                # bucket deltas interaction on pooled rmse
                def buck(cell, bucket):
                    g = cell["buckets"]
                    return float(g.loc[g["bucket"] == bucket, "pooled_rmse"].iloc[0])

                d_good = buck(c11, "good_le5") - buck(c10, "good_le5") - buck(c01, "good_le5") + buck(c00, "good_le5")
                d_vbad = buck(c11, "very_bad_gt12") - buck(c10, "very_bad_gt12") - buck(c01, "very_bad_gt12") + buck(c00, "very_bad_gt12")
                # bootstrap interaction via well SSE: sse11 - sse10 - sse01 + sse00 per well, then resample
                mrg = (
                    c00["well_sse"]
                    .merge(c01["well_sse"], on="well", suffixes=("_00", "_01"))
                    .merge(c10["well_sse"].rename(columns={"n": "n_10", "sse": "sse_10", "rmse": "rmse_10"}), on="well")
                    .merge(c11["well_sse"].rename(columns={"n": "n_11", "sse": "sse_11", "rmse": "rmse_11"}), on="well")
                )
                n = mrg["n_00"].to_numpy(np.float64)
                inter_sse = mrg["sse_11"].to_numpy() - mrg["sse_10"].to_numpy() - mrg["sse_01"].to_numpy() + mrg["sse_00"].to_numpy()
                # For interaction on MSE: mean(inter_sse/n) weighted by n = sum(inter)/sum(n)
                rng = np.random.default_rng(RNG_SEED + (0 if gate == "scheme2" else 1))
                idx = np.arange(len(mrg))
                boot_mse = np.empty(args.n_boot)
                boot_rmse_desc = np.empty(args.n_boot)
                for i in range(args.n_boot):
                    samp = rng.choice(idx, size=len(idx), replace=True)
                    rows_n = n[samp].sum()
                    mse00 = mrg["sse_00"].to_numpy()[samp].sum() / rows_n
                    mse01 = mrg["sse_01"].to_numpy()[samp].sum() / rows_n
                    mse10 = mrg["sse_10"].to_numpy()[samp].sum() / rows_n
                    mse11 = mrg["sse_11"].to_numpy()[samp].sum() / rows_n
                    boot_mse[i] = mse11 - mse10 - mse01 + mse00
                    boot_rmse_desc[i] = np.sqrt(mse11) - np.sqrt(mse10) - np.sqrt(mse01) + np.sqrt(mse00)
                row = {
                    "gate": gate,
                    "contrast": name,
                    "delta_mse": d_mse,
                    "delta_rmse": d_rmse,
                    "delta_level": d_level,
                    "delta_swing": d_swing,
                    "bootstrap_mse_low": float(np.quantile(boot_mse, 0.025)),
                    "bootstrap_mse_high": float(np.quantile(boot_mse, 0.975)),
                    "bootstrap_rmse_low": float(np.quantile(boot_rmse_desc, 0.025)),
                    "bootstrap_rmse_high": float(np.quantile(boot_rmse_desc, 0.975)),
                    "delta_applied_wells": d_app,
                    "delta_good_bucket_pooled_rmse": d_good,
                    "delta_very_bad_bucket_pooled_rmse": d_vbad,
                }
                contrast_rows.append(row)
                boot_rows.append({**row, "n_boot": args.n_boot})
                continue

            ba = bundles[(a, "oof_replay")]
            bb = bundles[(b, "oof_replay")]
            ma, mb = metrics_of(ba), metrics_of(bb)
            boot = bootstrap_delta(bb["well_sse"], ba["well_sse"], n_boot=args.n_boot, seed=RNG_SEED + hash(a + b) % 10000)

            def buck_delta(cell_a, cell_b, bucket):
                ga = cell_a["buckets"]
                gb = cell_b["buckets"]
                return float(ga.loc[ga["bucket"] == bucket, "pooled_rmse"].iloc[0] - gb.loc[gb["bucket"] == bucket, "pooled_rmse"].iloc[0])

            row = {
                "gate": gate,
                "contrast": name,
                "cell_a": a,
                "cell_b": b,
                "delta_mse": ma["mse"] - mb["mse"],
                "delta_rmse": ma["rmse"] - mb["rmse"],
                "delta_level": ma["level"] - mb["level"],
                "delta_swing": ma["swing"] - mb["swing"],
                "bootstrap_mse_low": boot["bootstrap_mse_low"],
                "bootstrap_mse_high": boot["bootstrap_mse_high"],
                "bootstrap_rmse_low": boot["bootstrap_rmse_low"],
                "bootstrap_rmse_high": boot["bootstrap_rmse_high"],
                "delta_applied_wells": ma["applied_wells"] - mb["applied_wells"],
                "delta_good_bucket_pooled_rmse": buck_delta(ba, bb, "good_le5"),
                "delta_very_bad_bucket_pooled_rmse": buck_delta(ba, bb, "very_bad_gt12"),
            }
            contrast_rows.append(row)
            boot_rows.append({**row, "n_boot": args.n_boot})

    # Decision template
    decisions = []
    for cell_id in ["S01", "S10", "S11", "P01", "P10", "P11"]:
        s = bundles[(cell_id, "oof_replay")]["summary"]
        ctrl = bundles[(f"{cell_id[0]}00", "oof_replay")]["summary"]
        folds_df = pd.DataFrame(bundles[(cell_id, "oof_replay")]["fold_rows"])
        ctrl_folds = pd.DataFrame(bundles[(f"{cell_id[0]}00", "oof_replay")]["fold_rows"])
        n_better = int((folds_df["rmse"].to_numpy() < ctrl_folds["rmse"].to_numpy()).sum())
        max_worsen = float((folds_df["rmse"].to_numpy() - ctrl_folds["rmse"].to_numpy()).max())
        buck = bundles[(cell_id, "oof_replay")]["buckets"]
        ctrl_buck = bundles[(f"{cell_id[0]}00", "oof_replay")]["buckets"]
        good_delta = float(
            buck.loc[buck["bucket"] == "good_le5", "pooled_rmse"].iloc[0]
            - ctrl_buck.loc[ctrl_buck["bucket"] == "good_le5", "pooled_rmse"].iloc[0]
        )
        # very-bad gain share of net SSE vs control
        risk = bundles[(cell_id, "oof_replay")]["risk_row"]
        # compute very-bad share of positive sse gain vs control
        pw = bundles[(cell_id, "oof_replay")]["per_well"].copy()
        ctrl_pw = bundles[(f"{cell_id[0]}00", "oof_replay")]["per_well"].set_index("well")
        pw["ctrl_rmse"] = pw["well"].map(ctrl_pw["pred_rmse"])
        pw["sse_gain_vs_ctrl"] = pw["n"] * (pw["ctrl_rmse"] ** 2 - pw["pred_rmse"] ** 2)
        pw["bucket"] = pd.cut(
            pw["full_lowo_rmse"],
            bins=[-np.inf, 5, 8, 12, np.inf],
            labels=["good_le5", "mid_5_8", "bad_8_12", "very_bad_gt12"],
        )
        net = float(pw["sse_gain_vs_ctrl"].sum())
        vbad_gain = float(pw.loc[pw["bucket"] == "very_bad_gt12", "sse_gain_vs_ctrl"].sum())
        vbad_share = vbad_gain / net if abs(net) > 1e-9 else np.nan

        delta_ctrl = s["rmse"] - ctrl["rmse"]
        gate = "scheme2" if cell_id.startswith("S") else "pair"
        decision = "pending"
        if cell_id in ("S10", "P10"):
            decision = "reference_only_existing_anchor_cell"
        elif gate == "scheme2":
            ok = (
                delta_ctrl <= -0.05
                and n_better >= 4
                and max_worsen <= 0.10
                and good_delta <= 0.03
                and (s["applied_frac"] - ctrl["applied_frac"]) <= 0.02
                and s["move_invariant_ok"]
                and (risk["top5_gain_share"] is None or (isinstance(risk["top5_gain_share"], float) and (np.isnan(risk["top5_gain_share"]) or risk["top5_gain_share"] < 0.935)))
            )
            # very-bad not only source: require that non-vbad also contributes positively if net>0
            non_vbad = float(pw.loc[pw["bucket"] != "very_bad_gt12", "sse_gain_vs_ctrl"].sum())
            only_vbad = net > 0 and non_vbad <= 0
            if ok and not only_vbad:
                decision = "advance_to_kernel_prep"
            elif delta_ctrl < 0:
                decision = "local_improve_but_fail_advancement"
            else:
                decision = "no_advance"
        else:
            ok = (
                delta_ctrl <= -0.10
                and good_delta <= 0.0
                and s["applied_frac"] <= ctrl["applied_frac"] + 1e-12
                and n_better >= 4
            )
            if ok:
                decision = "exploratory_pair_candidate_not_preferred_over_strict"
            elif delta_ctrl < 0:
                decision = "local_improve_exploratory_only"
            else:
                decision = "no_advance"

        decisions.append(
            {
                "cell": cell_id,
                "replay_cv": s["rmse"],
                "delta_control": delta_ctrl,
                "folds_better": n_better,
                "max_fold_worsen": max_worsen,
                "good_bucket_delta_pooled": good_delta,
                "very_bad_gain_share_of_net": vbad_share,
                "coverage_applied_wells": s["applied_wells"],
                "coverage_frac": s["applied_frac"],
                "top5_gain_share": risk["top5_gain_share"],
                "worst_well_delta_rmse": risk["worst_well_delta_rmse"],
                "decision": decision,
            }
        )

    # Write aggregates
    summary_df = pd.DataFrame(
        [
            {
                "id": s["id"],
                "gate": s["gate"],
                "anchor_version": s["anchor_version"],
                "model_version": s["model_version"],
                "protocol": s["protocol"],
                "rmse": s["rmse"],
                "mse": s["mse"],
                "level": s["level"],
                "swing": s["swing"],
                "mean_per_well_rmse": s["mean_per_well_rmse"],
                "median_per_well_rmse": s["median_per_well_rmse"],
                "p90_per_well_rmse": s["p90_per_well_rmse"],
                "applied_wells": s["applied_wells"],
                "applied_frac": s["applied_frac"],
                "choice_counts": json.dumps(s["choice_counts"], sort_keys=True),
                "max_abs_move": s["max_abs_move"],
                "move_invariant_ok": s["move_invariant_ok"],
                "evaluation_strict_oof": s["evaluation_strict_oof"],
                "promotion_status": s["promotion_status"],
                "elapsed_s": s["elapsed_s"],
            }
            for s in all_summaries
        ]
    )
    summary_df.to_csv(OUT / "summary_all.csv", index=False)
    pd.DataFrame(direct_rows).to_csv(OUT / "direct_model_metrics.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(OUT / "factorial_contrasts.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / "bootstrap_contrasts.csv", index=False)
    pd.DataFrame(all_folds).to_csv(OUT / "fold_metrics_all.csv", index=False)
    pd.concat(all_buckets, ignore_index=True).to_csv(OUT / "bucket_metrics_all.csv", index=False)
    pd.concat(all_sources, ignore_index=True).to_csv(OUT / "candidate_source_metrics_all.csv", index=False)
    if all_switches:
        pd.concat(all_switches, ignore_index=True).to_csv(OUT / "switch_matrix_all.csv", index=False)
    pd.DataFrame(all_risks).to_csv(OUT / "risk_metrics_all.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / "decision_template.csv", index=False)

    source_paths = [
        Path(__file__).resolve(),
        FOLDS_PATH,
        HMM_PATH,
        EXP249_NPZ,
        MODELB_V3_OOF,
        SCHEME2_ART / "well_caches.pkl",
        SCHEME2_ART / "traj_gr_all_candidates.parquet",
        EXP249_COST,
        Path(S.ART / "full_lgb5fold/oof.npy"),
        Path(S.TRUE_LOWO / "warp_oof.npy"),
        Path(S.ART / "modelb_v2_full249_sgmember_warpsg/run_20260716_043940/modelb_v2_warpsg_rel/oof.npy"),
        Path(S.LOWO_FULL),
        Path(S.LOWO_MB),
    ]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "plan": str(ROOT / "MODELB_V3_ANCHOR_GATE_FACTORIAL_ABLATION_PLAN_20260718.md"),
        "n_rows": int(len(y)),
        "n_wells": int(pd.Series(wells).nunique()),
        "fold_counts": fold_counts,
        "exp249_weights": {"full249": 0.60, "warp": 0.20, "hmm_exp224": 0.20},
        "warp35_weights": {"full249": 0.65, "warp": 0.35},
        "exp249_reconstruction_max_abs_vs_saved": max_diff,
        "anchor_formulas": {
            "WARP35": "0.65*full249 + 0.35*WARP",
            "exp249": "0.60*full249 + 0.20*WARP + 0.20*HMM-exp224",
        },
        "model_versions": {
            "ModelB-v2": str(S.ART / "modelb_v2_full249_sgmember_warpsg/run_20260716_043940/modelb_v2_warpsg_rel/oof.npy"),
            "ModelB-v3": str(MODELB_V3_OOF),
            "ModelB-v3_package": str(MODELB_V3_PKG),
        },
        "logical_slot_policy": "historical names full249/modelb_v2 retained; metadata records true versions",
        "candidate_order_scheme2": list(SCHEME_ORDER),
        "candidate_families_scheme2": SCHEME_FAMILIES,
        "candidate_order_pair": list(PAIR_ORDER),
        "candidate_families_pair": PAIR_FAMILIES,
        "scheme2_params": asdict(STRICT),
        "pair_params": asdict(PAIR),
        "parameter_search_performed": False,
        "evaluation_strict_oof": False,
        "promotion_status": "quarantined",
        "lowo_policy": "ModelB-v3 cells have no LOWO; only v2 cells include lowo_proxy_replay",
        "parity": parity,
        "n_jobs": args.n_jobs,
        "n_boot": args.n_boot,
        "elapsed_s": time.time() - t_all,
        "source_files": {str(p): sha256_file(p) for p in source_paths if p.exists()},
    }
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    (OUT / "decision_template.json").write_text(json.dumps(decisions, indent=2) + "\n")

    print("\n=== FACTORIAL MAIN LEADERBOARD (OOF) ===", flush=True)
    oof = summary_df.loc[summary_df["protocol"] == "oof_replay"].copy()
    cols = ["id", "gate", "anchor_version", "model_version", "rmse", "mse", "level", "swing", "applied_wells"]
    print(oof.reindex(columns=cols).to_string(index=False), flush=True)
    print("\n=== CONTRASTS ===", flush=True)
    print(pd.DataFrame(contrast_rows).to_string(index=False), flush=True)
    print("\n=== DECISIONS ===", flush=True)
    print(pd.DataFrame(decisions).to_string(index=False), flush=True)
    print(f"\n[done] {OUT} elapsed={metadata['elapsed_s']:.1f}s", flush=True)

    if not parity["S00"]["ok"] or not parity["P00"]["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
