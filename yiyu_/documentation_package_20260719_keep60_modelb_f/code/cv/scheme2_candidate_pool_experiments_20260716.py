#!/usr/bin/env python3
"""Scheme2 multi-candidate pool experiments E1–E4.

Implements the plan in HANDOFF_20260716_SCHEME2_CANDIDATE_POOL_INTEGRATION.md:
  E1: Scheme2 pool + ModelB-v2
  E2: Scheme2 pool + WARP35
  E3: Scheme2 pool + ModelB-v2 + WARP family
  E4: replace full249 anchor with WARP35

Uses true multi-candidate support_cost (cross-family), not pair-gates.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd


ROOT = Path("/root/rogii")
ART = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction"
CACHE = ART / "full_train19_cache"
OUT_ROOT = ROOT / "cv/artifacts/scheme2_candidate_pool_20260716"
TRUE_LOWO = ROOT / "cv/artifacts/sgprop_and_f249warp_lowo/run_20260716_true_lowo"
LOWO_FULL = ROOT / "cv/artifacts/full249_lowo/ne150_ne150_full773_v1/oof_lowo.npy"
LOWO_MB = ROOT / "cv/artifacts/modelb_v2_lowo/ne150_ne150_full773_v1/oof_lowo.npy"

SCHEME2_EXACT = dict(alpha=0.70, cap=6.0, margin=0.75, gap=0.05, req_wins=1, w_traj=0.5, w_gr=1.0, w_support=0.2)


@dataclass(frozen=True)
class GateParams:
    alpha: float = 0.70
    cap: float = 6.0
    margin: float = 0.75
    gap: float = 0.05
    req_wins: int = 1
    w_traj: float = 0.5
    w_gr: float = 1.0
    w_support: float = 0.2

    @property
    def name(self) -> str:
        return (
            f"a{self.alpha:.2f}_c{self.cap:.1f}_m{self.margin:.2f}_"
            f"g{self.gap:.2f}_w{self.req_wins}"
        )


def well_slices(wells: np.ndarray):
    arr = np.asarray(wells).astype(str)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[j] == arr[i]:
            j += 1
        yield str(arr[i]), i, j
        i = j


def fill_series(x, default: float = 85.0) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=np.float64))
    if s.notna().sum() == 0:
        return np.full(len(s), default, dtype=np.float64)
    return s.interpolate(limit_direction="both").ffill().bfill().fillna(default).to_numpy(np.float64)


def prep_typewell(tw: pd.DataFrame, gr_window: int = 5):
    tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float64)
    gr = fill_series(pd.to_numeric(tw["GR"], errors="coerce"), 85.0)
    ok = np.isfinite(tvt) & np.isfinite(gr)
    tvt, gr = tvt[ok], gr[ok]
    order = np.argsort(tvt)
    tvt, gr = tvt[order], gr[order]
    if gr_window > 1 and len(gr) >= gr_window:
        gr = pd.Series(gr).rolling(gr_window, center=True, min_periods=1).mean().to_numpy(np.float64)
    return tvt, gr


def fit_affine(known_tvt, known_gr, tw_tvt, tw_gr):
    mask = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if int(mask.sum()) < 8 or len(tw_tvt) < 8:
        return 1.0, 0.0, 30.0
    x = np.interp(known_tvt[mask], tw_tvt, tw_gr)
    y = known_gr[mask]
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        b = float(np.nanmedian(y - x)) if len(x) else 0.0
        resid = y - (x + b) if len(x) else np.asarray([30.0])
        return 1.0, b, float(np.clip(np.nanstd(resid), 8.0, 55.0))
    a, b = np.polyfit(x, y, 1)
    for _ in range(2):
        resid = y - (a * x + b)
        med = float(np.nanmedian(resid))
        mad = float(np.nanmedian(np.abs(resid - med))) + 1e-6
        keep = np.abs(resid - med) < 3.5 * 1.4826 * mad
        if int(keep.sum()) < 12:
            break
        a, b = np.polyfit(x[keep], y[keep], 1)
    resid = y - (a * x + b)
    return float(a), float(b), float(np.clip(np.nanstd(resid), 8.0, 55.0))


def segment_endpoints(n: int, seg_rows: int = 128, max_segments: int = 16) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    k = min(max_segments, max(1, int(math.ceil(n / max(1, seg_rows)))))
    return np.unique(np.linspace(0, n - 1, k + 1, dtype=np.int64)[1:])


def trajectory_cost(cand, md, dz) -> float:
    ends = segment_endpoints(len(cand))
    if len(ends) == 0:
        return 0.0
    md_s = np.r_[0.0, np.asarray(md, dtype=np.float64)[ends]]
    dz_s = np.r_[0.0, np.asarray(dz, dtype=np.float64)[ends]]
    tvt_s = np.r_[0.0, np.asarray(cand, dtype=np.float64)[ends]]
    h = np.diff(md_s)
    ok = np.isfinite(h) & (h > 1e-6)
    if int(ok.sum()) == 0:
        return 999.0
    rate = np.diff(tvt_s)[ok] / h[ok]
    drilled = -np.diff(dz_s)[ok] / h[ok]
    resid = rate - drilled
    persist = float(np.mean(np.log1p((np.diff(resid) / 0.012) ** 2))) if len(resid) > 1 else 0.0
    mag = float(np.mean(np.log1p((resid / 0.035) ** 2)))
    sign_bad = float(np.mean((np.sign(rate) != 0) & (np.sign(drilled) != 0) & (np.sign(rate) != np.sign(drilled))))
    return float(persist + 0.25 * mag + 0.30 * sign_bad)


def datum_cost(cand, gr, last_tvt, tw_tvt, tw_gr_cal, sigma) -> float:
    n = len(cand)
    if n == 0:
        return 999.0
    idx = np.arange(0, n, 8, dtype=np.int64)
    if len(idx) == 0 or idx[-1] != n - 1:
        idx = np.r_[idx, n - 1]
    tvt_abs = float(last_tvt) + np.asarray(cand, dtype=np.float64)[idx]
    exp = np.interp(tvt_abs, tw_tvt, tw_gr_cal)
    resid = np.asarray(gr, dtype=np.float64)[idx] - exp
    return float(np.nanmean(np.log1p((resid / max(float(sigma), 1e-6)) ** 2)))


def support_cost(name, cand, paths, families, candidate_order) -> float:
    fam = families.get(name, "unknown")
    dists = []
    for other in candidate_order:
        if other == name or other not in paths:
            continue
        if families.get(other, "unknown") == fam:
            continue
        diff = np.asarray(cand, dtype=np.float64) - np.asarray(paths[other], dtype=np.float64)
        dists.append(float(np.nanmedian(np.abs(diff))))
    if not dists:
        return 0.0
    return float(np.log1p((min(dists) / 10.0) ** 2))


def zscore_costs(costs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = costs.copy()
    for col in cols:
        vals = out[col].to_numpy(np.float64)
        med = float(np.nanmedian(vals))
        iqr = float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25))
        scale = iqr if iqr > 1e-9 else float(np.nanstd(vals) + 1e-9)
        out[col + "_z"] = (vals - med) / scale
    return out


def diagnose(wells, y, pred) -> dict:
    codes, _ = pd.factorize(wells.astype(str), sort=False)
    counts = np.bincount(codes).astype(np.float64)
    ym = np.bincount(codes, weights=y, minlength=len(counts)) / counts
    pm = np.bincount(codes, weights=pred, minlength=len(counts)) / counts
    level = float(np.sqrt(np.sum(counts * (pm - ym) ** 2) / len(y)))
    swing = float(np.sqrt(np.mean(((pred - pm[codes]) - (y - ym[codes])) ** 2)))
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    mpw = float(np.mean(np.sqrt(np.bincount(codes, weights=(pred - y) ** 2, minlength=len(counts)) / counts)))
    return {"rmse": rmse, "level": level, "swing": swing, "mean_per_well_rmse": mpw}


# ---- multiprocessing well-cache builder ----
_G = {}


def _init_worker(work_cols: dict, well_list: list[str], slices: dict):
    _G["work"] = work_cols
    _G["slices"] = slices


def _build_one_well_cache(wid: str) -> dict:
    s, e = _G["slices"][wid]
    work = _G["work"]
    md = work["md_since"][s:e]
    dz = work["dz"][s:e]
    gr = fill_series(work["gr"][s:e], 85.0)
    last_tvt = float(work["last_tvt"][s])
    hpath = DATA / "train" / f"{wid}__horizontal_well.csv"
    twpath = DATA / "train" / f"{wid}__typewell.csv"
    hw = pd.read_csv(hpath)
    tw = pd.read_csv(twpath)
    known = hw["TVT_input"].notna().to_numpy()
    known_tvt = pd.to_numeric(hw.loc[known, "TVT_input"], errors="coerce").to_numpy(np.float64)
    known_gr = fill_series(pd.to_numeric(hw.loc[known, "GR"], errors="coerce"), 85.0)
    tw_tvt, tw_gr = prep_typewell(tw)
    a, b, sigma = fit_affine(known_tvt, known_gr, tw_tvt, tw_gr)
    return {
        "well": wid,
        "s": s,
        "e": e,
        "md": md,
        "dz": dz,
        "gr": gr,
        "last_tvt": last_tvt,
        "tw_tvt": tw_tvt,
        "tw_gr_cal": a * tw_gr + b,
        "sigma": float(sigma),
    }


def build_caches(df: pd.DataFrame, n_jobs: int) -> list[dict]:
    wells = df["well"].astype(str).to_numpy()
    slices = {wid: (s, e) for wid, s, e in well_slices(wells)}
    work_cols = {
        "md_since": df["md_since"].to_numpy(np.float64),
        "dz": df["dz"].to_numpy(np.float64),
        "gr": df["gr"].to_numpy(np.float64),
        "last_tvt": df["last_tvt"].to_numpy(np.float64),
    }
    well_list = list(slices.keys())
    print(f"[cache] building {len(well_list)} wells with {n_jobs} workers", flush=True)
    t0 = time.time()
    caches = []
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker, initargs=(work_cols, well_list, slices)) as ex:
        futs = [ex.submit(_build_one_well_cache, w) for w in well_list]
        for i, fut in enumerate(as_completed(futs), 1):
            caches.append(fut.result())
            if i % 100 == 0 or i == len(well_list):
                print(f"[cache] {i}/{len(well_list)} elapsed={time.time()-t0:.1f}s", flush=True)
    caches.sort(key=lambda c: c["s"])
    print(f"[cache] done elapsed={time.time()-t0:.1f}s", flush=True)
    return caches


def compute_traj_gr(caches: list[dict], candidates: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for wc in caches:
        s, e = wc["s"], wc["e"]
        for name, arr in candidates.items():
            cand = arr[s:e]
            rows.append(
                {
                    "well": wc["well"],
                    "candidate": name,
                    "traj_cost": trajectory_cost(cand, wc["md"], wc["dz"]),
                    "gr_cost": datum_cost(cand, wc["gr"], wc["last_tvt"], wc["tw_tvt"], wc["tw_gr_cal"], wc["sigma"]),
                }
            )
    return pd.DataFrame(rows)


def add_support(base_costs: pd.DataFrame, candidates: dict[str, np.ndarray], families: dict[str, str], order: tuple[str, ...], caches: list[dict]) -> pd.DataFrame:
    rows = []
    cost_idx = {(r.well, r.candidate): r for r in base_costs.itertuples()}
    for wc in caches:
        s, e = wc["s"], wc["e"]
        local = {n: candidates[n][s:e] for n in order}
        for name in order:
            key = (wc["well"], name)
            base = cost_idx[key]
            rows.append(
                {
                    "well": wc["well"],
                    "candidate": name,
                    "traj_cost": float(base.traj_cost),
                    "gr_cost": float(base.gr_cost),
                    "support_cost": support_cost(name, local[name], local, families, order),
                }
            )
    return zscore_costs(pd.DataFrame(rows), ["traj_cost", "gr_cost", "support_cost"])


def conservative_candidate_gate(
    wells: np.ndarray,
    candidates: dict[str, np.ndarray],
    costs: pd.DataFrame,
    *,
    families: dict[str, str],
    anchor_name: str,
    candidate_order: tuple[str, ...],
    params: GateParams,
) -> tuple[np.ndarray, pd.DataFrame]:
    anchor = np.asarray(candidates[anchor_name], dtype=np.float64)
    pred = anchor.copy()
    by_well = {str(w): g.copy() for w, g in costs.groupby("well", sort=False)}
    diag = []
    for wid, s, e in well_slices(wells):
        sc = by_well[wid].copy()
        sc["score"] = (
            params.w_traj * sc["traj_cost_z"].to_numpy(np.float64)
            + params.w_gr * sc["gr_cost_z"].to_numpy(np.float64)
            + params.w_support * sc["support_cost_z"].to_numpy(np.float64)
        )
        sc = sc.set_index("candidate").loc[list(candidate_order)].reset_index()
        ordered = sc.sort_values(["score", "candidate"], ascending=[True, True]).reset_index(drop=True)
        full_row = ordered.loc[ordered["candidate"] == anchor_name].iloc[0]
        top = ordered.iloc[0]
        second = float(ordered.iloc[1]["score"]) if len(ordered) > 1 else float(top["score"])
        chosen = anchor_name
        wins = 0
        margin = float(full_row["score"] - top["score"])
        top_gap = float(second - top["score"])
        move = np.zeros(e - s, dtype=np.float64)
        if str(top["candidate"]) != anchor_name:
            wins = int(float(top["traj_cost_z"]) < float(full_row["traj_cost_z"]))
            wins += int(float(top["gr_cost_z"]) < float(full_row["gr_cost_z"]))
            wins += int(float(top["support_cost_z"]) < float(full_row["support_cost_z"]))
            if margin >= params.margin and top_gap >= params.gap and wins >= params.req_wins:
                chosen = str(top["candidate"])
                raw = np.asarray(candidates[chosen][s:e], dtype=np.float64)
                move = params.alpha * np.clip(raw - anchor[s:e], -params.cap, params.cap)
                pred[s:e] = anchor[s:e] + move
        diag.append(
            {
                "well": wid,
                "top_candidate": str(top["candidate"]),
                "chosen": chosen,
                "margin_vs_anchor": margin,
                "top_gap": top_gap,
                "wins": int(wins),
                "mean_abs_move": float(np.mean(np.abs(move))),
                "applied": int(chosen != anchor_name),
            }
        )
    return pred, pd.DataFrame(diag)


def bucket_report(wells, y, full_ref, pred, full_lowo_rmse_by_well: dict[str, float]) -> pd.DataFrame:
    rows = []
    for wid, s, e in well_slices(wells):
        yy = y[s:e]
        rows.append(
            {
                "well": wid,
                "n": e - s,
                "full_ref_rmse": float(np.sqrt(np.mean((full_ref[s:e] - yy) ** 2))),
                "pred_rmse": float(np.sqrt(np.mean((pred[s:e] - yy) ** 2))),
                "full_lowo_rmse": float(full_lowo_rmse_by_well[wid]),
                "sse_gain": float(np.sum((full_ref[s:e] - yy) ** 2) - np.sum((pred[s:e] - yy) ** 2)),
            }
        )
    pw = pd.DataFrame(rows)
    out = []
    total = float(pw["sse_gain"].sum())
    for name, mask in [
        ("good_le5", pw["full_lowo_rmse"] <= 5),
        ("mid_5_8", (pw["full_lowo_rmse"] > 5) & (pw["full_lowo_rmse"] <= 8)),
        ("bad_8_12", (pw["full_lowo_rmse"] > 8) & (pw["full_lowo_rmse"] <= 12)),
        ("very_bad_gt12", pw["full_lowo_rmse"] > 12),
        ("all", pw["well"].notna()),
    ]:
        g = pw.loc[mask]
        out.append(
            {
                "bucket": name,
                "n_wells": int(len(g)),
                "pred_mean_rmse": float(g["pred_rmse"].mean()) if len(g) else np.nan,
                "full_ref_mean_rmse": float(g["full_ref_rmse"].mean()) if len(g) else np.nan,
                "delta_mean_rmse": float((g["pred_rmse"] - g["full_ref_rmse"]).mean()) if len(g) else np.nan,
                "improved": int((g["pred_rmse"] < g["full_ref_rmse"]).sum()) if len(g) else 0,
                "worsened": int((g["pred_rmse"] > g["full_ref_rmse"]).sum()) if len(g) else 0,
                "sse_gain": float(g["sse_gain"].sum()) if len(g) else 0.0,
                "sse_share": float(g["sse_gain"].sum() / total) if abs(total) > 1e-9 and len(g) else np.nan,
            }
        )
    return pw, pd.DataFrame(out)


def load_vectors() -> dict[str, np.ndarray]:
    full_oof = np.load(ART / "full_lgb5fold/oof.npy").astype(np.float64)
    full_lowo = np.load(LOWO_FULL).astype(np.float64)
    upf = np.load(ART / "upf_level_fold1_v1/full249_upf_level10_cached_gap6_saved5fold_20260712/oof.npy").astype(np.float64)
    upf_sg = np.load(ART / "upflevel_sgpath_v1/run_20260712_075418_full249_upf_base_d/full249_upf_sg_path/oof.npy").astype(np.float64)
    sg_upf = pd.read_parquet(ART / "upflevel_sgpath_v1/upflevel_sg_path_features.parquet", columns=["sg_prop_d"])["sg_prop_d"].to_numpy(np.float64)
    sg_lowo = np.load(TRUE_LOWO / "sg_prop_lowo_anchor.npy").astype(np.float64)
    mb_oof = np.load(ART / "modelb_v2_full249_sgmember_warpsg/run_20260716_043940/modelb_v2_warpsg_rel/oof.npy").astype(np.float64)
    mb_lowo = np.load(LOWO_MB).astype(np.float64)
    warp = np.load(TRUE_LOWO / "warp_oof.npy").astype(np.float64)

    def warp_blend(base, a):
        return base + a * (warp - base)

    return {
        "full249_oof": full_oof,
        "full249_lowo": full_lowo,
        "upf_level": upf,
        "upf_sg_modelb": upf_sg,
        "sg_prop_oof": sg_upf,  # scheme2-compatible UPF-anchor sg
        "sg_prop_lowo": sg_lowo,
        "modelb_v2_oof": mb_oof,
        "modelb_v2_lowo": mb_lowo,
        "warp": warp,
        "warp20_oof": warp_blend(full_oof, 0.20),
        "warp35_oof": warp_blend(full_oof, 0.35),
        "warp50_oof": warp_blend(full_oof, 0.50),
        "warp20_lowo": warp_blend(full_lowo, 0.20),
        "warp35_lowo": warp_blend(full_lowo, 0.35),
        "warp50_lowo": warp_blend(full_lowo, 0.50),
    }


def export_candidates(vecs: dict[str, np.ndarray], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    oof = {
        "full249": vecs["full249_oof"],
        "upf_level": vecs["upf_level"],
        "sg_prop": vecs["sg_prop_oof"],
        "upf_sg_modelb": vecs["upf_sg_modelb"],
        "modelb_v2": vecs["modelb_v2_oof"],
        "warp20": vecs["warp20_oof"],
        "warp35": vecs["warp35_oof"],
        "warp50": vecs["warp50_oof"],
        "raw_warp": vecs["warp"],
    }
    lowo = {
        "full249": vecs["full249_lowo"],
        "upf_level": vecs["upf_level"],  # 5fold proxy
        "sg_prop": vecs["sg_prop_lowo"],
        "upf_sg_modelb": vecs["upf_sg_modelb"],  # 5fold proxy
        "modelb_v2": vecs["modelb_v2_lowo"],
        "warp20": vecs["warp20_lowo"],
        "warp35": vecs["warp35_lowo"],
        "warp50": vecs["warp50_lowo"],
        "raw_warp": vecs["warp"],
    }
    np.savez_compressed(out / "oof_candidates.npz", **{k: v.astype(np.float32) for k, v in oof.items()})
    np.savez_compressed(out / "lowo_candidates.npz", **{k: v.astype(np.float32) for k, v in lowo.items()})
    (out / "export_summary.json").write_text(
        json.dumps(
            {
                "n_rows": int(len(vecs["full249_oof"])),
                "oof_keys": list(oof),
                "lowo_keys": list(lowo),
                "lowo_proxy_note": "upf_level and upf_sg_modelb use 5fold OOF in LOWO-proxy protocol",
            },
            indent=2,
        )
        + "\n"
    )


def param_grid(kind: str) -> list[GateParams]:
    exact = GateParams(**SCHEME2_EXACT)
    grids = [exact]
    if kind in ("e1", "e2"):
        alphas = [0.50, 0.70, 0.85]
        caps = [4.5, 6.0, 8.0]
        margins = [0.50, 0.75, 1.00]
        gaps = [0.03, 0.05, 0.10]
        wins = [1, 2]
    elif kind == "e3":
        alphas = [0.50, 0.70]
        caps = [4.5, 6.0, 8.0]
        margins = [0.75, 1.00, 1.25]
        gaps = [0.05, 0.10]
        wins = [1, 2]
    else:  # e4
        alphas = [0.50, 0.70]
        caps = [4.5, 6.0]
        margins = [0.75, 1.00]
        gaps = [0.05, 0.10]
        wins = [1, 2]
    for a, c, m, g, w in itertools.product(alphas, caps, margins, gaps, wins):
        p = GateParams(alpha=a, cap=c, margin=m, gap=g, req_wins=w)
        if p.name != exact.name:
            grids.append(p)
    # de-dup
    seen = set()
    out = []
    for p in grids:
        if p.name in seen:
            continue
        seen.add(p.name)
        out.append(p)
    return out


def _eval_params_worker(payload: dict) -> dict:
    """Evaluate one gate param set (designed for process pool)."""
    wells = payload["wells"]
    y = payload["y"]
    candidates = payload["candidates"]
    costs = payload["costs"]
    families = payload["families"]
    order = payload["order"]
    anchor = payload["anchor"]
    full_ref = payload["full_ref"]
    full_lowo_rmse_by_well = payload["full_lowo_rmse_by_well"]
    experiment = payload["experiment"]
    protocol = payload["protocol"]
    p = GateParams(**payload["params"])
    pred, diag = conservative_candidate_gate(
        wells,
        candidates,
        costs,
        families=families,
        anchor_name=anchor,
        candidate_order=order,
        params=p,
    )
    met = diagnose(wells, y, pred)
    pw, buck = bucket_report(wells, y, full_ref, pred, full_lowo_rmse_by_well)
    good_delta = float(buck.loc[buck["bucket"] == "good_le5", "delta_mean_rmse"].iloc[0])
    vbad_delta = float(buck.loc[buck["bucket"] == "very_bad_gt12", "delta_mean_rmse"].iloc[0])
    choice = diag["chosen"].value_counts().to_dict()
    applied = int(diag["applied"].sum())
    row = {
        "experiment": experiment,
        "protocol": protocol,
        "params": p.name,
        "exact_scheme2": int(p.name == GateParams(**SCHEME2_EXACT).name),
        **met,
        "applied_wells": applied,
        "applied_frac": applied / max(len(diag), 1),
        "good_bucket_delta": good_delta,
        "very_bad_bucket_delta": vbad_delta,
        "choice_counts": json.dumps(choice, sort_keys=True),
        **{f"p_{k}": v for k, v in asdict(p).items()},
    }
    return {
        "row": row,
        "pred": pred.astype(np.float32),
        "diag": diag,
        "buck": buck,
        "pw": pw,
        "params_name": p.name,
    }


def run_experiment(
    name: str,
    protocol: str,
    wells,
    y,
    candidates: dict[str, np.ndarray],
    families: dict[str, str],
    order: tuple[str, ...],
    anchor: str,
    base_traj_gr: pd.DataFrame,
    caches: list[dict],
    params_list: list[GateParams],
    full_ref_for_bucket: np.ndarray,
    full_lowo_rmse_by_well: dict[str, float],
    out_dir: Path,
    n_jobs: int = 160,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_sup = time.time()
    costs = add_support(base_traj_gr, candidates, families, order, caches)
    costs.to_parquet(out_dir / f"costs_{protocol}.parquet", index=False)
    print(f"[{name}/{protocol}] support ready in {time.time()-t_sup:.1f}s; sweeping {len(params_list)} params on {n_jobs} workers", flush=True)

    base_payload = {
        "wells": wells,
        "y": y,
        "candidates": candidates,
        "costs": costs,
        "families": families,
        "order": order,
        "anchor": anchor,
        "full_ref": full_ref_for_bucket,
        "full_lowo_rmse_by_well": full_lowo_rmse_by_well,
        "experiment": name,
        "protocol": protocol,
    }
    payloads = [{**base_payload, "params": asdict(p)} for p in params_list]

    rows = []
    best = None
    exact_name = GateParams(**SCHEME2_EXACT).name
    with ProcessPoolExecutor(max_workers=min(int(n_jobs), max(1, len(payloads)))) as ex:
        futs = [ex.submit(_eval_params_worker, pl) for pl in payloads]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            row = res["row"]
            rows.append(row)
            done += 1
            if best is None or row["rmse"] < best[0]:
                best = (row["rmse"], res)
            if res["params_name"] == exact_name:
                tag = f"{protocol}_{exact_name}"
                np.save(out_dir / f"pred_{tag}.npy", res["pred"])
                res["diag"].to_csv(out_dir / f"diag_{tag}.csv", index=False)
                res["buck"].to_csv(out_dir / f"bucket_{tag}.csv", index=False)
            if done % 20 == 0 or done == len(payloads):
                print(f"[{name}/{protocol}] grid {done}/{len(payloads)}", flush=True)

    assert best is not None
    br, bres = best
    brow = bres["row"]
    np.save(out_dir / f"pred_{protocol}_best.npy", bres["pred"])
    bres["diag"].to_csv(out_dir / f"diag_{protocol}_best.csv", index=False)
    bres["buck"].to_csv(out_dir / f"bucket_{protocol}_best.csv", index=False)
    bres["pw"].to_csv(out_dir / f"per_well_{protocol}_best.csv", index=False)
    (out_dir / f"best_{protocol}.json").write_text(json.dumps(brow, indent=2) + "\n")
    df = pd.DataFrame(rows).sort_values("rmse")
    df.to_csv(out_dir / f"grid_{protocol}.csv", index=False)
    print(
        f"[{name}/{protocol}] best rmse={br:.6f} params={brow['params']} "
        f"goodΔ={brow['good_bucket_delta']:+.4f} applied={brow['applied_wells']} "
        f"choices={brow['choice_counts']}",
        flush=True,
    )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--n-jobs", type=int, default=160)
    ap.add_argument("--skip-cache-rebuild", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    needed = ["well", "id", "target", "md_since", "dz", "gr", "last_tvt"]
    df = pd.read_parquet(CACHE / "Xy.parquet", columns=needed)
    wells = df["well"].astype(str).to_numpy()
    y = df["target"].to_numpy(np.float64)

    vecs = load_vectors()
    export_candidates(vecs, out)
    print("[export] candidate npz written", flush=True)

    # full249 LOWO per-well RMSE for buckets
    full_lowo_rmse_by_well = {}
    for wid, s, e in well_slices(wells):
        err = vecs["full249_lowo"][s:e] - y[s:e]
        full_lowo_rmse_by_well[wid] = float(np.sqrt(np.mean(err**2)))

    cache_path = out / "well_caches.pkl"
    if args.skip_cache_rebuild and cache_path.exists():
        import pickle

        caches = pickle.loads(cache_path.read_bytes())
        print(f"[cache] loaded {len(caches)} from {cache_path}", flush=True)
    else:
        caches = build_caches(df, n_jobs=int(args.n_jobs))
        import pickle

        cache_path.write_bytes(pickle.dumps(caches, protocol=pickle.HIGHEST_PROTOCOL))

    # All unique candidate arrays we need traj/gr for
    all_cands = {
        "full249_oof": vecs["full249_oof"],
        "full249_lowo": vecs["full249_lowo"],
        "upf_level": vecs["upf_level"],
        "upf_sg_modelb": vecs["upf_sg_modelb"],
        "sg_prop_oof": vecs["sg_prop_oof"],
        "sg_prop_lowo": vecs["sg_prop_lowo"],
        "modelb_v2_oof": vecs["modelb_v2_oof"],
        "modelb_v2_lowo": vecs["modelb_v2_lowo"],
        "warp20_oof": vecs["warp20_oof"],
        "warp35_oof": vecs["warp35_oof"],
        "warp50_oof": vecs["warp50_oof"],
        "warp20_lowo": vecs["warp20_lowo"],
        "warp35_lowo": vecs["warp35_lowo"],
        "warp50_lowo": vecs["warp50_lowo"],
    }
    traj_gr_path = out / "traj_gr_all_candidates.parquet"
    if traj_gr_path.exists() and args.skip_cache_rebuild:
        traj_gr = pd.read_parquet(traj_gr_path)
        print(f"[traj_gr] loaded {traj_gr_path}", flush=True)
    else:
        print(f"[traj_gr] computing for {len(all_cands)} candidates...", flush=True)
        t1 = time.time()
        traj_gr = compute_traj_gr(caches, all_cands)
        traj_gr.to_parquet(traj_gr_path, index=False)
        print(f"[traj_gr] done elapsed={time.time()-t1:.1f}s rows={len(traj_gr)}", flush=True)

    def subset_costs(mapping: dict[str, str]) -> pd.DataFrame:
        # mapping: logical_name -> traj_gr candidate key
        parts = []
        for logical, key in mapping.items():
            sub = traj_gr.loc[traj_gr["candidate"] == key, ["well", "traj_cost", "gr_cost"]].copy()
            sub["candidate"] = logical
            parts.append(sub)
        return pd.concat(parts, ignore_index=True)

    FAM_BASE = {
        "full249": "gbdt_anchor",
        "upf_level": "pf_level",
        "sg_prop": "sg_path",
        "upf_sg_modelb": "gbdt_pf_sg",
        "modelb_v2": "gbdt_sgmember_warp",
        "warp20": "warp",
        "warp35": "warp",
        "warp50": "warp",
        "warp35_anchor": "warp_anchor",
        "full249_raw": "gbdt_anchor",
    }

    summaries = []

    # ----- E1 -----
    e1 = out / "E1_scheme2_plus_modelb_v2"
    for protocol, mapping, cands in [
        (
            "oof",
            {
                "full249": "full249_oof",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_oof",
            },
            {
                "full249": vecs["full249_oof"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_oof"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": vecs["modelb_v2_oof"],
            },
        ),
        (
            "lowo_proxy",
            {
                "full249": "full249_lowo",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_lowo",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_lowo",
            },
            {
                "full249": vecs["full249_lowo"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_lowo"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": vecs["modelb_v2_lowo"],
            },
        ),
    ]:
        order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "modelb_v2")
        fam = {k: FAM_BASE[k] for k in order}
        grid = run_experiment(
            "E1",
            protocol,
            wells,
            y,
            cands,
            fam,
            order,
            "full249",
            subset_costs(mapping),
            caches,
            param_grid("e1"),
            vecs["full249_oof"] if protocol == "oof" else vecs["full249_lowo"],
            full_lowo_rmse_by_well,
            e1,
            n_jobs=int(args.n_jobs),
        )
        summaries.append(grid)

    # ----- E2 -----
    e2 = out / "E2_scheme2_plus_warp35"
    for protocol, mapping, cands in [
        (
            "oof",
            {
                "full249": "full249_oof",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
                "warp35": "warp35_oof",
            },
            {
                "full249": vecs["full249_oof"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_oof"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "warp35": vecs["warp35_oof"],
            },
        ),
        (
            "lowo_proxy",
            {
                "full249": "full249_lowo",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_lowo",
                "upf_sg_modelb": "upf_sg_modelb",
                "warp35": "warp35_lowo",
            },
            {
                "full249": vecs["full249_lowo"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_lowo"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "warp35": vecs["warp35_lowo"],
            },
        ),
    ]:
        order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "warp35")
        fam = {k: FAM_BASE[k] for k in order}
        grid = run_experiment(
            "E2",
            protocol,
            wells,
            y,
            cands,
            fam,
            order,
            "full249",
            subset_costs(mapping),
            caches,
            param_grid("e2"),
            vecs["full249_oof"] if protocol == "oof" else vecs["full249_lowo"],
            full_lowo_rmse_by_well,
            e2,
            n_jobs=int(args.n_jobs),
        )
        summaries.append(grid)

    # ----- E3 -----
    e3 = out / "E3_scheme2_plus_modelb_warp_family"
    for protocol, mapping, cands in [
        (
            "oof",
            {
                "full249": "full249_oof",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_oof",
                "warp20": "warp20_oof",
                "warp35": "warp35_oof",
                "warp50": "warp50_oof",
            },
            {
                "full249": vecs["full249_oof"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_oof"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": vecs["modelb_v2_oof"],
                "warp20": vecs["warp20_oof"],
                "warp35": vecs["warp35_oof"],
                "warp50": vecs["warp50_oof"],
            },
        ),
        (
            "lowo_proxy",
            {
                "full249": "full249_lowo",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_lowo",
                "upf_sg_modelb": "upf_sg_modelb",
                "modelb_v2": "modelb_v2_lowo",
                "warp20": "warp20_lowo",
                "warp35": "warp35_lowo",
                "warp50": "warp50_lowo",
            },
            {
                "full249": vecs["full249_lowo"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_lowo"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
                "modelb_v2": vecs["modelb_v2_lowo"],
                "warp20": vecs["warp20_lowo"],
                "warp35": vecs["warp35_lowo"],
                "warp50": vecs["warp50_lowo"],
            },
        ),
    ]:
        order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "modelb_v2", "warp20", "warp35", "warp50")
        fam = {k: FAM_BASE[k] for k in order}
        grid = run_experiment(
            "E3",
            protocol,
            wells,
            y,
            cands,
            fam,
            order,
            "full249",
            subset_costs(mapping),
            caches,
            param_grid("e3"),
            vecs["full249_oof"] if protocol == "oof" else vecs["full249_lowo"],
            full_lowo_rmse_by_well,
            e3,
            n_jobs=int(args.n_jobs),
        )
        summaries.append(grid)

    # ----- E4 strict: anchor value = warp35, key still full249 -----
    e4 = out / "E4_warp35_anchor"
    for protocol, mapping, cands in [
        (
            "oof",
            {
                "full249": "warp35_oof",  # anchor key full249 but value warp35
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
            },
            {
                "full249": vecs["warp35_oof"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_oof"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
            },
        ),
        (
            "lowo_proxy",
            {
                "full249": "warp35_lowo",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_lowo",
                "upf_sg_modelb": "upf_sg_modelb",
            },
            {
                "full249": vecs["warp35_lowo"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_lowo"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
            },
        ),
    ]:
        order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb")
        # family of anchor key: treat as warp_anchor so raw families still independent
        fam = {
            "full249": "warp_anchor",
            "upf_level": "pf_level",
            "sg_prop": "sg_path",
            "upf_sg_modelb": "gbdt_pf_sg",
        }
        grid = run_experiment(
            "E4",
            protocol,
            wells,
            y,
            cands,
            fam,
            order,
            "full249",
            subset_costs(mapping),
            caches,
            param_grid("e4"),
            vecs["warp35_oof"] if protocol == "oof" else vecs["warp35_lowo"],
            full_lowo_rmse_by_well,
            e4,
            n_jobs=int(args.n_jobs),
        )
        summaries.append(grid)

    # E4 audit: warp35 anchor + raw full249 as extra candidate
    e4a = out / "E4_audit_keep_raw_full249"
    for protocol, mapping, cands in [
        (
            "oof",
            {
                "warp35_anchor": "warp35_oof",
                "full249_raw": "full249_oof",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_oof",
                "upf_sg_modelb": "upf_sg_modelb",
            },
            {
                "warp35_anchor": vecs["warp35_oof"],
                "full249_raw": vecs["full249_oof"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_oof"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
            },
        ),
        (
            "lowo_proxy",
            {
                "warp35_anchor": "warp35_lowo",
                "full249_raw": "full249_lowo",
                "upf_level": "upf_level",
                "sg_prop": "sg_prop_lowo",
                "upf_sg_modelb": "upf_sg_modelb",
            },
            {
                "warp35_anchor": vecs["warp35_lowo"],
                "full249_raw": vecs["full249_lowo"],
                "upf_level": vecs["upf_level"],
                "sg_prop": vecs["sg_prop_lowo"],
                "upf_sg_modelb": vecs["upf_sg_modelb"],
            },
        ),
    ]:
        order = ("warp35_anchor", "full249_raw", "upf_level", "sg_prop", "upf_sg_modelb")
        fam = {k: FAM_BASE[k] for k in order}
        grid = run_experiment(
            "E4_audit",
            protocol,
            wells,
            y,
            cands,
            fam,
            order,
            "warp35_anchor",
            subset_costs(mapping),
            caches,
            param_grid("e4"),
            vecs["warp35_oof"] if protocol == "oof" else vecs["warp35_lowo"],
            full_lowo_rmse_by_well,
            e4a,
            n_jobs=int(args.n_jobs),
        )
        summaries.append(grid)

    # Baseline scheme2 exact for reference
    base_dir = out / "E0_scheme2_baseline"
    order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb")
    fam = {k: FAM_BASE[k] for k in order}
    for protocol, mapping, cands in [
        (
            "oof",
            {"full249": "full249_oof", "upf_level": "upf_level", "sg_prop": "sg_prop_oof", "upf_sg_modelb": "upf_sg_modelb"},
            {"full249": vecs["full249_oof"], "upf_level": vecs["upf_level"], "sg_prop": vecs["sg_prop_oof"], "upf_sg_modelb": vecs["upf_sg_modelb"]},
        ),
        (
            "lowo_proxy",
            {"full249": "full249_lowo", "upf_level": "upf_level", "sg_prop": "sg_prop_lowo", "upf_sg_modelb": "upf_sg_modelb"},
            {"full249": vecs["full249_lowo"], "upf_level": vecs["upf_level"], "sg_prop": vecs["sg_prop_lowo"], "upf_sg_modelb": vecs["upf_sg_modelb"]},
        ),
    ]:
        grid = run_experiment(
            "E0",
            protocol,
            wells,
            y,
            cands,
            fam,
            order,
            "full249",
            subset_costs(mapping),
            caches,
            [GateParams(**SCHEME2_EXACT)],
            vecs["full249_oof"] if protocol == "oof" else vecs["full249_lowo"],
            full_lowo_rmse_by_well,
            base_dir,
            n_jobs=int(args.n_jobs),
        )
        summaries.append(grid)

    all_df = pd.concat(summaries, ignore_index=True)
    all_df.to_csv(out / "all_experiments_grid.csv", index=False)

    # Best OOF CV among E1-E4 (and exact rows highlighted)
    oof = all_df[all_df["protocol"] == "oof"].copy()
    best_oof = oof.sort_values(["rmse", "good_bucket_delta"]).iloc[0]
    # Prefer among exact scheme2 params if close? User asked CV best.
    leaderboard = (
        oof.sort_values("rmse")
        .groupby("experiment", as_index=False)
        .first()[["experiment", "params", "rmse", "level", "swing", "good_bucket_delta", "very_bad_bucket_delta", "applied_wells", "choice_counts"]]
    )
    leaderboard.to_csv(out / "leaderboard_oof_best_per_experiment.csv", index=False)
    (out / "BEST_OOF.json").write_text(json.dumps(best_oof.to_dict(), indent=2, default=str) + "\n")

    print("\n=== OOF best per experiment ===", flush=True)
    print(leaderboard.to_string(index=False), flush=True)
    print("\n=== GLOBAL BEST OOF ===", flush=True)
    print(best_oof[["experiment", "params", "rmse", "level", "swing", "good_bucket_delta", "applied_wells", "choice_counts"]].to_string(), flush=True)

    meta = {"elapsed_s": time.time() - t0, "n_jobs": int(args.n_jobs), "out": str(out), "best_oof": best_oof.to_dict()}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"[done] elapsed={time.time()-t0:.1f}s out={out}", flush=True)


if __name__ == "__main__":
    main()
