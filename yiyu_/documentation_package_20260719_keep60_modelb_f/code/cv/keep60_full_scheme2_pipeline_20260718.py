#!/usr/bin/env python3
"""Full keep=60 Scheme2 pipeline (2026-07-18).

Stages (checkpointed under OUT):
  1) full249-anchor sg+member sidecars with KEEP=60
  2) WARP-anchor sg sidecar with KEEP=60
  3) Train ModelB-v2 (5-fold) on new sidecars
  4) Recompute Scheme2 traj/gr for new modelb (+ keep60 sg_prop)
  5) Run EXP2-style Scheme2 (WARP35 anchor + exact Scheme2) OOF
  6) Compare vs S00 EXP2 baseline 7.101739

Requires PYTHONPATH to include local lightgbm (see run wrapper).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/rogii")
# local lightgbm
for p in [
    ROOT / ".python_pkgs",
    ROOT / ".venv_gbdt/lib/python3.12/site-packages",
]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

CV = ROOT / "cv"
sys.path.insert(0, str(CV))
ASSET = ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"
sys.path.insert(0, str(ASSET))

ART = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
CACHE = ART / "full_train19_cache"
KEEP_CV = ROOT / "cv/artifacts/sg_keep_cv_24_42_60_20260718"
OUT = ROOT / "cv/artifacts/keep60_full_scheme2_20260718"
DATA = ROOT / "datasets/rogii-wellbore-geology-prediction"
PSEUDO = ART / "sgpath_member_full249_anchor_v1/pseudo_comp_root"
FULL249 = ART / "full_lgb5fold/oof.npy"
WARP = ROOT / "cv/sub6_run/artifacts/warp_oof.npy"
SCHEME2_CACHE = ROOT / "cv/artifacts/scheme2_candidate_pool_20260716"
S00_SUMMARY = ROOT / "cv/artifacts/warp35_anchor_modelb_20260717/EXP2_scheme2_warp35_plus_modelb/summary_oof.json"

KEEP = 60


def patch_keep(k: int = KEEP) -> None:
    import member_path_online_lib as memb
    import sg_path_online_lib as sg

    def _patch_head(fn, label: str):
        src = fn.__code__
        # wrap by replacing .head(24) call sites via monkeypatch of DataFrame method on sorted frames — instead rewrite functions
        return fn

    # Direct replacement of the two keep lines by wrapping the scored-group sort helpers
    orig_sg = memb._sg_proposal_from_scored
    orig_mem = memb._member_paths_from_scored

    def sg_proposal_keep(test_df, data_root, scored, well_index, path_drift, base):
        # temporarily patch pandas Series/DataFrame head used only inside — cleaner: copy logic with k
        from sg_path_online_lib import (
            _entropy_norm,
            _path_for_row,
            _softmax,
            _well_slices,
            apply_ramped_move,
            make_typewell_sequence,
            segmented_posterior_path,
        )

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
            applied = bool(entropy <= 1.01 and move <= 30.0)
            if applied:
                out[start:end] = ramped
            meta_rows.append(
                {
                    "well": wid,
                    "n_candidates": int(len(group)),
                    "n_keep": int(len(keep)),
                    "move_mae": move,
                    "cluster_entropy_norm": entropy,
                    "top_cluster_prob": float(weights[0]) if len(weights) else 1.0,
                    "applied": float(applied),
                }
            )
        return out.astype(np.float32), pd.DataFrame(meta_rows)

    def member_paths_keep(test_df, data_root, scored, clusters, well_index, path_drift, base):
        from member_path_online_lib import MEMBER_WEIGHT_NAMES, MEMBER_WEIGHTS, _cluster_metrics
        from sg_path_online_lib import (
            _path_for_row,
            _well_slices,
            apply_ramped_move,
            make_typewell_sequence,
            segmented_posterior_path,
        )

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
    sg.generate_sg_proposal  # touch
    # also patch sg_path generate_sg_proposal keep for warp-only builds
    import types

    def generate_sg_proposal_keep(test_df, data_root, asset_root, base_drift):
        from sg_path_online_lib import (
            PREFIX_COST_COLS,
            _mean_cost,
            build_candidate_pool,
            build_cluster_table,
            score_clusters_with_selector,
        )

        candidates, well_index, arrays = build_candidate_pool(test_df, data_root, base_drift)
        if candidates.empty:
            raise RuntimeError("empty pool")
        clusters, clustered = build_cluster_table(candidates)
        clusters = score_clusters_with_selector(clusters, asset_root)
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
        return sg_proposal_keep(test_df, data_root, scored, well_index, arrays["path_drift"], base_drift)

    sg.generate_sg_proposal = generate_sg_proposal_keep
    print(f"[patch] KEEP={k}", flush=True)


def mark(stage: str) -> Path:
    return OUT / f"_done_{stage}"


def stage1_full249_sidecars(workers: int) -> tuple[Path, Path]:
    sg_path = OUT / "full249_anchor_sg_path_features.parquet"
    memb_path = OUT / "full249_anchor_member_path_features.parquet"
    if mark("stage1").exists() and sg_path.exists() and memb_path.exists():
        print("[stage1] reuse", flush=True)
        return sg_path, memb_path

    from public_train19_sgpath_cheapbase_v002 import ensure_pseudo_root
    from member_path_online_lib import (
        _add_member_selector_columns,
        _member_feature_frame,
        _sg_feature_frame,
        score_member_candidates,
    )
    from sg_path_online_lib import (
        build_cluster_table,
        score_clusters_with_selector,
    )

    ensure_pseudo_root(DATA, PSEUDO, force=False)
    patch_keep(KEEP)

    needed = [
        "well", "id", "target", "last_tvt", "frac", "md_since",
        "ext_all", "ext_200", "ext_50", "pf_ancc_d", "beam_mean_d", "beam_med_d",
        "sc_ens_d", "cal_proj_d", "noc_proj_d",
    ]
    df = pd.read_parquet(CACHE / "Xy.parquet", columns=needed)
    base = np.load(FULL249).astype(np.float64)
    assert len(df) == len(base)

    # reuse candidate arrays from keep-cv
    print("[stage1] load keep-cv candidates", flush=True)
    candidates = pd.read_parquet(KEEP_CV / "candidates.parquet")
    well_index = pd.read_csv(KEEP_CV / "well_index.csv")
    path_drift = np.load(KEEP_CV / "path_drift.npy")

    print("[stage1] cluster+selector (ET+LGB)", flush=True)
    clusters, clustered = build_cluster_table(candidates)
    clusters = score_clusters_with_selector(clusters, ASSET)
    scored = clustered.merge(
        clusters[["well_index", "cluster_id", "tab_score"]], on=["well_index", "cluster_id"], how="left"
    )
    scored["tab_score"] = pd.to_numeric(scored["tab_score"], errors="coerce").fillna(
        float(clusters["tab_score"].median())
    )
    scored = _add_member_selector_columns(scored, clusters)
    scored = score_member_candidates(scored, ASSET)
    # member_score already set by _add_member_selector_columns (prefix continuity)
    scored["vp_score"] = scored["tab_score"].to_numpy(np.float64) + 0.05 * scored["member_score"].to_numpy(np.float64)

    scored.to_parquet(OUT / "full249_scored_keep60.parquet", index=False)
    clusters.to_parquet(OUT / "full249_clusters_keep60.parquet", index=False)

    import member_path_online_lib as memb

    print("[stage1] sg_prop keep60", flush=True)
    sg_prop, sg_meta = memb._sg_proposal_from_scored(df, PSEUDO, scored, well_index, path_drift, base)
    sg_side = _sg_feature_frame(df, base.astype(np.float32), sg_prop, sg_meta, base_source="full249_oof")
    print("[stage1] member paths keep60", flush=True)
    member_paths, member_meta = memb._member_paths_from_scored(
        df, PSEUDO, scored, clusters, well_index, path_drift, base
    )
    member_side = _member_feature_frame(df, base.astype(np.float32), member_paths, sg_side)

    sg_side.to_parquet(sg_path, index=False)
    member_side.to_parquet(memb_path, index=False)
    sg_meta.to_csv(OUT / "full249_sg_meta.csv", index=False)
    member_meta.to_csv(OUT / "full249_member_meta.csv", index=False)
    np.save(OUT / "sg_prop_keep60.npy", sg_prop)
    # quick CV
    y = df["target"].to_numpy(np.float64)
    rmse = float(np.sqrt(np.mean((sg_prop.astype(np.float64) - y) ** 2)))
    print(f"[stage1] sg_prop RMSE={rmse:.6f} sg={sg_side.shape} memb={member_side.shape}", flush=True)
    mark("stage1").write_text(json.dumps({"sg_prop_rmse": rmse, "keep": KEEP}))
    return sg_path, memb_path


def stage2_warp_sg(workers: int) -> Path:
    warp_sg_path = OUT / "warp_anchor_sg_path_features.parquet"
    if mark("stage2").exists() and warp_sg_path.exists():
        print("[stage2] reuse", flush=True)
        return warp_sg_path

    from public_train19_sgpath_cheapbase_v002 import ensure_pseudo_root
    import sg_path_online_lib as sg
    from joblib import Parallel, delayed

    ensure_pseudo_root(DATA, PSEUDO, force=False)
    patch_keep(KEEP)
    os.environ["ROGII_SGPATH_CAND_WORKERS"] = str(workers)

    # Force process backend — threads+GIL wastes 128 cores
    _orig_build = sg.build_candidate_pool

    def build_candidate_pool_proc(test_df, data_root, base_drift):
        import live_v2_candidate_generator as livevp

        source = test_df[["id", "well", "last_tvt"]].copy()
        source["_row_idx"] = sg._row_index_from_id(source["id"])
        source["tvt"] = (
            pd.to_numeric(source["last_tvt"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            + np.asarray(base_drift, dtype=np.float64)
        )
        wells = [(i, str(wid), grp.copy()) for i, (wid, grp) in enumerate(source.groupby("well", sort=False))]
        n_jobs = int(os.environ.get("ROGII_SGPATH_CAND_WORKERS", "2") or "2")
        print(f"[sg-candidates] wells={len(wells)} workers={n_jobs} prefer=processes", flush=True)
        parts = Parallel(n_jobs=n_jobs, prefer="processes", batch_size=1)(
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
        print(
            f"[sg-candidates] rows={len(candidates)} path_values={len(arrays_out['path_drift'])}",
            flush=True,
        )
        return candidates, well_index, arrays_out

    sg.build_candidate_pool = build_candidate_pool_proc

    needed = [
        "well", "id", "target", "last_tvt", "frac", "md_since",
        "ext_all", "ext_200", "ext_50", "pf_ancc_d", "beam_mean_d", "beam_med_d",
        "sc_ens_d", "cal_proj_d", "noc_proj_d",
    ]
    df = pd.read_parquet(CACHE / "Xy.parquet", columns=needed)
    warp = np.load(WARP).astype(np.float32)
    assert len(df) == len(warp)
    df = df.copy()
    df["public_lgb_base_d"] = warp
    print("[stage2] building WARP-anchor sg keep60 (candidate rebuild, processes)…", flush=True)
    t0 = time.time()
    sg_side = sg.build_sg_path_features(df, PSEUDO, ASSET, base_source="public_lgb_base_d")
    sg_side.to_parquet(warp_sg_path, index=False)
    y = df["target"].to_numpy(np.float64)
    prop = sg_side["sg_prop_d"].to_numpy(np.float64)
    rmse = float(np.sqrt(np.mean((prop - y) ** 2)))
    print(f"[stage2] warp sg_prop RMSE={rmse:.6f} elapsed={time.time()-t0:.1f}s", flush=True)
    mark("stage2").write_text(json.dumps({"warp_sg_prop_rmse": rmse, "keep": KEEP, "elapsed_s": time.time() - t0}))
    sg.build_candidate_pool = _orig_build
    return warp_sg_path


def stage3_train_modelb(sg_path: Path, memb_path: Path, warp_sg_path: Path) -> Path:
    mb_root = OUT / "modelb_v2_keep60"
    # find latest run oof
    existing = sorted(mb_root.glob("run_*/modelb_v2_warpsg_rel/oof.npy"))
    if mark("stage3").exists() and existing:
        print(f"[stage3] reuse {existing[-1]}", flush=True)
        return existing[-1]

    import subprocess

    cmd = [
        sys.executable,
        str(CV / "public_train19_sgpath_member_warp_modelb_v2.py"),
        "--sg-sidecar",
        str(sg_path),
        "--member-sidecar",
        str(memb_path),
        "--warp-sg-sidecar",
        str(warp_sg_path),
        "--out-root",
        str(mb_root),
        "--profiles",
        "modelb_v2_warpsg_rel",
        "--lgb-jobs",
        "128",
    ]
    env = os.environ.copy()
    pp = [
        str(ROOT / ".python_pkgs"),
        str(ROOT / ".venv_gbdt/lib/python3.12/site-packages"),
        str(CV),
        env.get("PYTHONPATH", ""),
    ]
    env["PYTHONPATH"] = ":".join([p for p in pp if p])
    print("[stage3] train ModelB-v2 keep60…", flush=True)
    print("[stage3]", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)
    oofs = sorted(mb_root.glob("run_*/modelb_v2_warpsg_rel/oof.npy"))
    if not oofs:
        raise FileNotFoundError(f"no oof under {mb_root}")
    oof_path = oofs[-1]
    y = pd.read_parquet(CACHE / "Xy.parquet", columns=["target"])["target"].to_numpy(np.float64)
    oof = np.load(oof_path).astype(np.float64)
    rmse = float(np.sqrt(np.mean((oof - y) ** 2)))
    print(f"[stage3] ModelB OOF RMSE={rmse:.6f} elapsed={time.time()-t0:.1f}s path={oof_path}", flush=True)
    mark("stage3").write_text(json.dumps({"modelb_oof_rmse": rmse, "oof": str(oof_path), "elapsed_s": time.time() - t0}))
    return oof_path


def stage4_and_5_scheme2(modelb_oof: Path, sg_prop_keep60: Path) -> dict:
    import scheme2_candidate_pool_experiments_20260716 as S
    import warp35_anchor_modelb_experiments_20260717 as E

    out_dir = OUT / "EXP2_scheme2_warp35_plus_modelb_keep60"
    if mark("stage5").exists() and (out_dir / "summary_oof.json").exists():
        print("[stage5] reuse", flush=True)
        return json.loads((out_dir / "summary_oof.json").read_text())

    needed = ["well", "id", "target", "md_since", "dz", "gr", "last_tvt"]
    df = pd.read_parquet(S.CACHE / "Xy.parquet", columns=needed)
    wells = df["well"].astype(str).to_numpy()
    y = df["target"].to_numpy(np.float64)
    vecs = S.load_vectors()

    # inject keep60 modelb + sg_prop
    mb = np.load(modelb_oof).astype(np.float64)
    assert len(mb) == len(y)
    vecs["modelb_v2_oof"] = mb
    if sg_prop_keep60.exists():
        sp = np.load(sg_prop_keep60).astype(np.float64)
        assert len(sp) == len(y)
        vecs["sg_prop_oof"] = sp
        print("[stage4] injected keep60 sg_prop into Scheme2 pool", flush=True)

    full_lowo_rmse_by_well = {}
    for wid, s, e in S.well_slices(wells):
        err = vecs["full249_lowo"][s:e] - y[s:e]
        full_lowo_rmse_by_well[wid] = float(np.sqrt(np.mean(err**2)))

    caches = pickle.loads((SCHEME2_CACHE / "well_caches.pkl").read_bytes())
    traj_gr = pd.read_parquet(SCHEME2_CACHE / "traj_gr_all_candidates.parquet")

    # recompute traj/gr for replaced candidates
    print("[stage4] recompute traj/gr for modelb_v2_oof (+sg_prop_oof)", flush=True)
    recompute = {"modelb_v2_oof": vecs["modelb_v2_oof"]}
    if sg_prop_keep60.exists():
        recompute["sg_prop_oof"] = vecs["sg_prop_oof"]
    new_costs = S.compute_traj_gr(caches, recompute)
    # replace rows in traj_gr
    keep_mask = ~traj_gr["candidate"].isin(list(recompute.keys()))
    traj_gr = pd.concat([traj_gr.loc[keep_mask], new_costs], ignore_index=True)
    traj_gr.to_parquet(OUT / "traj_gr_with_keep60.parquet", index=False)
    mark("stage4").write_text("ok")

    def subset_costs(mapping: dict[str, str]) -> pd.DataFrame:
        parts = []
        for logical, key in mapping.items():
            sub = traj_gr.loc[traj_gr["candidate"] == key, ["well", "traj_cost", "gr_cost"]].copy()
            sub["candidate"] = logical
            parts.append(sub)
        return pd.concat(parts, ignore_index=True)

    mapping = {
        "full249": "warp35_oof",
        "upf_level": "upf_level",
        "sg_prop": "sg_prop_oof",
        "upf_sg_modelb": "upf_sg_modelb",
        "modelb_v2": "modelb_v2_oof",
    }
    cands = {
        "full249": vecs["warp35_oof"],
        "upf_level": vecs["upf_level"],
        "sg_prop": vecs["sg_prop_oof"],
        "upf_sg_modelb": vecs["upf_sg_modelb"],
        "modelb_v2": vecs["modelb_v2_oof"],
    }
    order = ("full249", "upf_level", "sg_prop", "upf_sg_modelb", "modelb_v2")
    fam = {
        "full249": "warp_anchor",
        "upf_level": "pf_level",
        "sg_prop": "sg_path",
        "upf_sg_modelb": "gbdt_pf_sg",
        "modelb_v2": "gbdt_sgmember_warp",
    }
    print("[stage5] Scheme2 EXP2 OOF keep60…", flush=True)
    row = E.run_one(
        "EXP2_scheme2_warp35_modelb_keep60",
        "oof",
        wells,
        y,
        cands,
        fam,
        order,
        "full249",
        subset_costs(mapping),
        caches,
        E.SCHEME2_EXACT,
        vecs["warp35_oof"],
        full_lowo_rmse_by_well,
        out_dir,
    )
    # also baselines
    baselines = {}
    for label, arr in [
        ("warp35_direct", vecs["warp35_oof"]),
        ("modelb_v2_keep60_direct", vecs["modelb_v2_oof"]),
        ("sg_prop_keep60_direct", vecs["sg_prop_oof"]),
        ("full249_direct", vecs["full249_oof"]),
        ("s00_modelb_v2_old_direct", S.load_vectors()["modelb_v2_oof"]),
    ]:
        met = S.diagnose(wells, y, arr)
        baselines[label] = met
        print(f"[baseline] {label} rmse={met['rmse']:.6f}", flush=True)
    (OUT / "baselines.json").write_text(json.dumps(baselines, indent=2))
    mark("stage5").write_text(json.dumps(row, indent=2, default=str))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--from-stage", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sg_path = memb_path = warp_sg = modelb = None
    if args.from_stage <= 1:
        sg_path, memb_path = stage1_full249_sidecars(args.workers)
    else:
        sg_path = OUT / "full249_anchor_sg_path_features.parquet"
        memb_path = OUT / "full249_anchor_member_path_features.parquet"

    if args.from_stage <= 2:
        warp_sg = stage2_warp_sg(args.workers)
    else:
        warp_sg = OUT / "warp_anchor_sg_path_features.parquet"

    if args.from_stage <= 3:
        modelb = stage3_train_modelb(sg_path, memb_path, warp_sg)
    else:
        modelb = OUT / "modelb_v2_keep60/modelb_v2_warpsg_rel/oof.npy"

    sg_prop = OUT / "sg_prop_keep60.npy"
    row = stage4_and_5_scheme2(modelb, sg_prop)

    s00 = json.loads(S00_SUMMARY.read_text()) if S00_SUMMARY.exists() else {}
    report = {
        "keep": KEEP,
        "exp2_keep60_oof": row,
        "s00_exp2_oof_rmse": s00.get("rmse"),
        "delta_vs_s00": (float(row["rmse"]) - float(s00["rmse"])) if s00.get("rmse") is not None else None,
        "elapsed_s": time.time() - t0,
        "out": str(OUT),
    }
    (OUT / "FINAL_REPORT.json").write_text(json.dumps(report, indent=2, default=str))
    print("\n======== FINAL ========", flush=True)
    print(json.dumps(report, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
