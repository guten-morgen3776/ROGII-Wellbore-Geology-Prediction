#!/usr/bin/env python3
"""P01 recipe under keep=60: WARP35 + loose PairGate + ModelB-v3 (exp249 sidecars).

Baseline P01 CV: 6.719738 (keep=24 online decode).
This run rebuilds exp249-anchor sg+member with KEEP=60, reuses keep60 WARP sg,
retrains ModelB-v3, then runs the same PairGate as P01.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
CV = ROOT / "cv"
OUT = ROOT / "cv/artifacts/keep60_p01_modelb_v3_pairgate_20260719"
ART = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
KEEP60 = ROOT / "cv/artifacts/keep60_full_scheme2_20260718"
WARP_SG_KEEP60 = KEEP60 / "warp_anchor_sg_path_features.parquet"
SCHEME2_ART = ROOT / "cv/artifacts/scheme2_candidate_pool_20260716"
P01_SUMMARY = ROOT / "cv/artifacts/modelb_v3_gate_factorial_ablation_20260718/P01_pair_warp35_v3/summary.json"
KEEP = 60

# Prefer project GBDT env
VENV_PY = ROOT / ".venv_gbdt/bin/python"
PY = str(VENV_PY if VENV_PY.exists() else sys.executable)

sys.path.insert(0, str(CV))
for p in [ROOT / ".python_pkgs", ROOT / ".venv_gbdt/lib/python3.12/site-packages"]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def patch_keep(k: int = KEEP) -> None:
    """Monkeypatch online libs so vp_score top-K uses k instead of 24."""
    asset = ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"
    if str(asset) not in sys.path:
        sys.path.insert(0, str(asset))
    import member_path_online_lib as memb
    from sg_path_online_lib import (
        _entropy_norm,
        _path_for_row,
        _softmax,
        _well_slices,
        apply_ramped_move,
        make_typewell_sequence,
        segmented_posterior_path,
    )

    def sg_proposal_keep(test_df, data_root, scored, well_index, path_drift, base):
        slices = _well_slices(test_df["well"].astype(str).to_numpy())
        out = np.asarray(base, dtype=np.float64).copy()
        meta_rows = []
        meta_by_wi = well_index.set_index("well_index", drop=False)
        for wi, group in scored.groupby("well_index", sort=True):
            if int(wi) not in meta_by_wi.index:
                continue
            meta = meta_by_wi.loc[int(wi)]
            wid = str(meta["well_id"])
            if wid not in slices:
                continue
            start, end = slices[wid]
            n = int(end - start)
            keep = group.sort_values(
                ["vp_score", "score_rank", "candidate_idx"], ascending=[False, True, True]
            ).head(int(k))
            if len(keep) < 2:
                continue
            paths = np.asarray([_path_for_row(row, path_drift, n) for _, row in keep.iterrows()], dtype=np.float64)
            scores = pd.to_numeric(keep["vp_score"], errors="coerce").fillna(-1e9).to_numpy(np.float64)
            try:
                tw = pd.read_csv(Path(data_root) / "test" / f"{wid}__typewell.csv")
                seq = make_typewell_sequence(tw)
            except Exception:
                seq = None
            posterior_path = segmented_posterior_path(
                paths, scores, seq, float(meta["last_known"]),
                segment_len=64, score_weight=0.15, geology_beta=0.4,
                transition_sigma=2.0, jump_sigma=18.0, temperature=1.0,
            )
            ramped = apply_ramped_move(base[start:end], posterior_path, alpha=0.64, clip=12.0)
            move = float(np.mean(np.abs(ramped - base[start:end])))
            top_scores = np.sort(scores)[::-1][: min(8, len(scores))]
            weights = _softmax(top_scores, 1.0)
            entropy = _entropy_norm(weights)
            if entropy <= 1.01 and move <= 30.0:
                out[start:end] = ramped
            meta_rows.append(
                {
                    "well": wid,
                    "n_candidates": int(len(group)),
                    "n_keep": int(len(keep)),
                    "move_mae": move,
                    "cluster_entropy_norm": entropy,
                    "top_cluster_prob": float(weights[0]) if len(weights) else 1.0,
                    "applied": float(entropy <= 1.01 and move <= 30.0),
                }
            )
        return out.astype(np.float32), pd.DataFrame(meta_rows)

    def member_paths_keep(test_df, data_root, scored, clusters, well_index, path_drift, base):
        from member_path_online_lib import MEMBER_WEIGHT_NAMES, MEMBER_WEIGHTS, _cluster_metrics

        slices = _well_slices(test_df["well"].astype(str).to_numpy())
        metrics = _cluster_metrics(clusters).set_index("well_index", drop=False)
        meta_by_wi = well_index.set_index("well_index", drop=False)
        paths_out = {MEMBER_WEIGHT_NAMES[w]: np.asarray(base, dtype=np.float64).copy() for w in MEMBER_WEIGHTS}
        meta_rows = []
        for wi, group0 in scored.groupby("well_index", sort=True):
            if int(wi) not in meta_by_wi.index:
                continue
            meta = meta_by_wi.loc[int(wi)]
            wid = str(meta["well_id"])
            if wid not in slices:
                continue
            start, end = slices[wid]
            n = int(end - start)
            if n <= 0:
                continue
            entropy = float(metrics.loc[int(wi), "cluster_entropy_norm"]) if int(wi) in metrics.index else 1.0
            top_prob = float(metrics.loc[int(wi), "top_cluster_prob"]) if int(wi) in metrics.index else 0.0
            try:
                tw = pd.read_csv(Path(data_root) / "test" / f"{wid}__typewell.csv")
                seq = make_typewell_sequence(tw)
            except Exception:
                seq = None
            for weight in MEMBER_WEIGHTS:
                name = MEMBER_WEIGHT_NAMES[weight]
                group = group0.copy()
                group["vp_score"] = (
                    pd.to_numeric(group["tab_score"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                    + 0.05 * pd.to_numeric(group["member_score"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                    + float(weight)
                    * pd.to_numeric(group["member_tab_score"], errors="coerce").fillna(0.0).to_numpy(np.float64)
                )
                keep = group.sort_values(
                    ["vp_score", "score_rank", "candidate_idx"], ascending=[False, True, True]
                ).head(int(k))
                if len(keep) < 2:
                    continue
                cand_paths = np.asarray(
                    [_path_for_row(row, path_drift, n) for _, row in keep.iterrows()], dtype=np.float64
                )
                scores = pd.to_numeric(keep["vp_score"], errors="coerce").fillna(-1e9).to_numpy(np.float64)
                posterior_path = segmented_posterior_path(
                    cand_paths, scores, seq, float(meta["last_known"]),
                    segment_len=64, score_weight=0.15, geology_beta=0.4,
                    transition_sigma=2.0, jump_sigma=18.0, temperature=1.0,
                )
                direct_move = float(np.mean(np.abs(posterior_path - base[start:end])))
                if entropy <= 1.01 and top_prob >= 0.0 and direct_move <= 30.0:
                    paths_out[name][start:end] = apply_ramped_move(
                        base[start:end], posterior_path, alpha=0.64, clip=12.0
                    )
            meta_rows.append(
                {
                    "well": wid,
                    "n_candidates": int(len(group0)),
                    "cluster_entropy_norm": entropy,
                    "top_cluster_prob": top_prob,
                }
            )
        return {kk: vv.astype(np.float32) for kk, vv in paths_out.items()}, pd.DataFrame(meta_rows)

    memb._sg_proposal_from_scored = sg_proposal_keep
    memb._member_paths_from_scored = member_paths_keep
    print(f"[patch] KEEP={k}", flush=True)


def patch_candidate_pool_processes(n_jobs: int) -> None:
    """Patch BOTH sg and member modules — member binds build_candidate_pool at import time."""
    asset = ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"
    if str(asset) not in sys.path:
        sys.path.insert(0, str(asset))
    import member_path_online_lib as memb
    import sg_path_online_lib as sg
    from joblib import Parallel, delayed

    os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(n_jobs)

    def build_candidate_pool(test_df, data_root, base_drift):
        import live_v2_candidate_generator as livevp

        source = test_df[["id", "well", "last_tvt"]].copy()
        source["_row_idx"] = sg._row_index_from_id(source["id"])
        source["tvt"] = (
            pd.to_numeric(source["last_tvt"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            + np.asarray(base_drift, dtype=np.float64)
        )
        wells = [(i, str(wid), grp.copy()) for i, (wid, grp) in enumerate(source.groupby("well", sort=False))]
        print(f"[sg-candidates] wells={len(wells)} workers={n_jobs} prefer=processes", flush=True)
        parts = Parallel(n_jobs=int(n_jobs), prefer="processes", batch_size=1)(
            delayed(sg._candidate_records_one_well)(livevp, data_root, wi, wid, grp) for wi, wid, grp in wells
        )
        well_rows, record_rows = [], []
        arrays_acc = {"path_drift": [], "cal_gr": [], "gr_residual": []}
        offsets = {key: 0 for key in arrays_acc}
        for meta, records, arrays in parts:
            well_rows.append(meta)
            records = records.copy()
            if len(records):
                records["record_start"] = (
                    pd.to_numeric(records["record_start"], errors="coerce").fillna(0).astype(int)
                    + offsets["path_drift"]
                )
                record_rows.append(records)
            for key in arrays_acc:
                arr = np.asarray(arrays.get(key, np.zeros(0, dtype=np.float32)), dtype=np.float32)
                arrays_acc[key].append(arr)
                offsets[key] += int(len(arr))
        candidates = pd.concat(record_rows, ignore_index=True) if record_rows else pd.DataFrame()
        well_index = pd.DataFrame(well_rows)
        arrays_out = {
            key: (np.concatenate(vals).astype(np.float32) if vals else np.zeros(0, dtype=np.float32))
            for key, vals in arrays_acc.items()
        }
        print(f"[sg-candidates] rows={len(candidates)} path_values={len(arrays_out['path_drift'])}", flush=True)
        return candidates, well_index, arrays_out

    sg.build_candidate_pool = build_candidate_pool
    memb.build_candidate_pool = build_candidate_pool


def mark(stage: str) -> Path:
    return OUT / f"_done_{stage}"


def stage_sidecars_and_train(n_jobs: int) -> Path:
    """Build exp249 keep60 sidecars + train ModelB-v3; return oof path."""
    oofs = sorted(OUT.glob("run_*/modelb_v3_exp249_sgmember_warpsg_rel/oof.npy"))
    if mark("train").exists() and oofs:
        print(f"[reuse] {oofs[-1]}", flush=True)
        return oofs[-1]

    if not WARP_SG_KEEP60.exists():
        raise FileNotFoundError(f"missing keep60 warp sg: {WARP_SG_KEEP60}")

    # Patch keep BEFORE training imports member_path helpers
    patch_keep(KEEP)
    patch_candidate_pool_processes(n_jobs)

    import public_train19_exp249_modelb_v3 as V3

    # Re-assert keep / process pool after any import side effects from V3
    patch_keep(KEEP)
    patch_candidate_pool_processes(n_jobs)

    argv_backup = list(sys.argv)
    sys.argv = [
        "public_train19_exp249_modelb_v3.py",
        "--out-root",
        str(OUT),
        "--force-sidecar",
        "--warp-sg-sidecar",
        str(WARP_SG_KEEP60),
        "--sg-workers",
        str(n_jobs),
        "--lgb-jobs",
        str(n_jobs),
    ]
    t0 = time.time()
    try:
        V3.main()
    finally:
        sys.argv = argv_backup

    oofs = sorted(OUT.glob("run_*/modelb_v3_exp249_sgmember_warpsg_rel/oof.npy"))
    if not oofs:
        raise FileNotFoundError("ModelB-v3 keep60 training finished but oof.npy missing")
    oof = oofs[-1]
    oof_arr = np.load(oof).astype(np.float64)
    # quick diagnose against Xy
    xy = pd.read_parquet(V3.DEFAULT_XY, columns=["well", "target"])
    met = V3.diagnose(xy["well"].astype(str).to_numpy(), xy["target"].to_numpy(np.float64), oof_arr)
    print(f"[train] ModelB-v3 keep60 OOF={met} elapsed={time.time()-t0:.1f}s", flush=True)
    mark("train").write_text(json.dumps({"oof": str(oof), "keep": KEEP, **met}, indent=2, default=str))
    return oof


def stage_pairgate(modelb_oof: Path, n_jobs: int) -> dict:
    import scheme2_candidate_pool_experiments_20260716 as S
    import warp35_anchor_modelb_experiments_20260717 as E

    out_dir = OUT / "P01_pair_warp35_v3_keep60"
    if mark("pair").exists() and (out_dir / "summary_oof.json").exists():
        return json.loads((out_dir / "summary_oof.json").read_text())

    df = pd.read_parquet(S.CACHE / "Xy.parquet", columns=["well", "id", "target", "md_since", "dz", "gr", "last_tvt"])
    wells = df["well"].astype(str).to_numpy()
    y = df["target"].to_numpy(np.float64)
    vecs = S.load_vectors()
    mb = np.load(modelb_oof).astype(np.float64)
    assert len(mb) == len(y)

    full_lowo_rmse_by_well = {}
    for wid, s, e in S.well_slices(wells):
        err = vecs["full249_lowo"][s:e] - y[s:e]
        full_lowo_rmse_by_well[wid] = float(np.sqrt(np.mean(err**2)))

    caches = pickle.loads((SCHEME2_ART / "well_caches.pkl").read_bytes())
    traj_gr = pd.read_parquet(SCHEME2_ART / "traj_gr_all_candidates.parquet")

    print(f"[cost] compute ModelB-v3 keep60 traj/gr n_jobs={n_jobs}", flush=True)
    # reuse factorial helper if available
    try:
        from modelb_v3_gate_factorial_ablation_20260718 import compute_traj_gr_parallel

        v3_costs = compute_traj_gr_parallel(caches, {"modelb_v3_oof": mb}, n_jobs=n_jobs)
    except Exception:
        v3_costs = S.compute_traj_gr(caches, {"modelb_v3_oof": mb})
    v3_costs.to_parquet(OUT / "modelb_v3_keep60_traj_gr.parquet", index=False)

    def subset_costs(mapping: dict[str, str]) -> pd.DataFrame:
        parts = []
        for logical, key in mapping.items():
            table = v3_costs if key.startswith("modelb_v3") else traj_gr
            sub = table.loc[table["candidate"] == key, ["well", "traj_cost", "gr_cost"]].copy()
            sub["candidate"] = logical
            parts.append(sub)
        return pd.concat(parts, ignore_index=True)

    # P01: slot name full249 holds WARP35; challenger slot historically called modelb_v2 in order
    mapping = {"full249": "warp35_oof", "modelb_v2": "modelb_v3_oof"}
    cands = {"full249": vecs["warp35_oof"], "modelb_v2": mb}
    order = ("full249", "modelb_v2")
    fam = {"full249": "warp_anchor", "modelb_v2": "gbdt_sgmember_warp"}

    print("[pair] P01 PairGate keep60…", flush=True)
    row = E.run_one(
        "P01_pair_warp35_v3_keep60",
        "oof",
        wells,
        y,
        cands,
        fam,
        order,
        "full249",
        subset_costs(mapping),
        caches,
        E.LOOSE_PAIR,
        vecs["warp35_oof"],
        full_lowo_rmse_by_well,
        out_dir,
    )
    mb_met = S.diagnose(wells, y, mb)
    p01 = json.loads(P01_SUMMARY.read_text()) if P01_SUMMARY.exists() else {}
    report = {
        "recipe": "P01 keep60: WARP35 + PairGate(a1/c12/m0/g0) + ModelB-v3(exp249 keep60 sidecars)",
        "pairgate_keep60": row,
        "modelb_v3_keep60_direct": mb_met,
        "P01_baseline_rmse": p01.get("rmse"),
        "d_vs_P01": float(row["rmse"]) - float(p01["rmse"]) if p01.get("rmse") is not None else None,
        "keep60_pair_v2_rmse": 6.495738653794648,  # prior EXP1 keep60 ModelB-v2
    }
    (OUT / "COMPARE_REPORT.json").write_text(json.dumps(report, indent=2, default=str))
    mark("pair").write_text(json.dumps(row, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ["P01_baseline_rmse", "d_vs_P01", "pairgate_keep60"]}, indent=2, default=str), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=128)
    ap.add_argument("--pair-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.pair_only:
        oofs = sorted(OUT.glob("run_*/modelb_v3_exp249_sgmember_warpsg_rel/oof.npy"))
        if not oofs:
            raise FileNotFoundError("no trained oof; run without --pair-only first")
        oof = oofs[-1]
    else:
        oof = stage_sidecars_and_train(args.n_jobs)

    report = stage_pairgate(oof, args.n_jobs)
    report["elapsed_s"] = time.time() - t0
    report["out"] = str(OUT)
    (OUT / "FINAL_REPORT.json").write_text(json.dumps(report, indent=2, default=str))
    print("\n======== FINAL ========", flush=True)
    print(json.dumps(report, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
