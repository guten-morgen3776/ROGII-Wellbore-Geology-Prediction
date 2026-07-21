#!/usr/bin/env python3
"""Competition submission: ModelB-f2 loose PairGate with full249_warp (WARP35) anchor, KEEP=60.

ModelB-f2 = keep=60 full249-anchor sg/member + warp sg (+cross).
Gate: alpha=1, cap=12, margin=0, gap=0.
Local OOF CV ~6.495739.
"""
from __future__ import annotations

import glob
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

os.environ["MODE"] = "infer"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("N_JOBS", os.environ.get("ROGII_N_JOBS", "4"))
os.environ.setdefault("LOG_WELL_EVERY", "1")
os.environ.setdefault("TRAIN_XGB_DEVICE", "cpu")
os.environ.setdefault("XGB_GPU_FALLBACK", "1")
os.environ.setdefault("INFER_LGB_DEVICE", "cpu")

LOCAL_ROOT = Path("/root/rogii")
WARP_WEIGHT = 0.35
LOCAL_DATASET = LOCAL_ROOT / "datasets/rogii-wellbore-geology-prediction"
BASE_ASSET_CANDS = [
    Path("/kaggle/input/rogii-public-train19-lgb5fold-assets"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-public-train19-lgb5fold-assets"),
    LOCAL_ROOT / "datasets_upload/rogii-public-train19-lgb5fold-assets",
]
MEMBER_ASSET_CANDS = [
    Path("/kaggle/input/rogii-online-common-memberpath-assets-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-online-common-memberpath-assets-v001"),
    LOCAL_ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001",
]
KEEP = 60
FINAL_ASSET_CANDS = [
    Path("/kaggle/input/rogii-modelb-f2-full249-warp-keep60-assets-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-modelb-f2-full249-warp-keep60-assets-v001"),
    LOCAL_ROOT / "datasets_upload/rogii-modelb-f2-full249-warp-keep60-assets-v001",
]
WARP_ASSET_CANDS = [
    Path("/kaggle/input/rogii-warp-arm-v001"),
    Path("/kaggle/input/datasets/yiyu0716/rogii-warp-arm-v001"),
    LOCAL_ROOT / "my_explainer_submissions/datasets/exp207-warp",
]
OUT_PATH = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent / "submission.csv"
SUMMARY_PATH = OUT_PATH.with_name("submission_summary.json")
GATE_DIAG_PATH = OUT_PATH.with_name("modelb_v2_pairgate_diag.csv")

GATE_ALPHA = 1.0
GATE_CAP = 12.0
GATE_MARGIN = 0.0
GATE_GAP = 0.0
GATE_REQ_WINS = 1
GATE_W_TRAJ = 0.5
GATE_W_GR = 1.0

if LOCAL_DATASET.exists() and not Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction").exists():
    os.environ.setdefault("DATA_DIR", str(LOCAL_DATASET))


def stamp(label: str, start: float) -> float:
    now = time.time()
    print(f"[timing] {label}={now - start:.2f}s total={now - T0:.2f}s", flush=True)
    return now


def file_hash(items: list[str]) -> str:
    return hashlib.md5(",".join(items).encode()).hexdigest()[:8]


def find_root(cands: list[Path], marker: str, label: str) -> Path:
    for root in cands:
        if (root / marker).exists():
            print(f"[asset] {label}={root}", flush=True)
            return root
    for marker_path in glob.glob(f"/kaggle/input/**/{marker}", recursive=True):
        root = Path(marker_path).parent
        print(f"[asset] {label}={root} via glob", flush=True)
        return root
    raise FileNotFoundError(f"{label} asset not found marker={marker}")


def configure_feature_env(manifest: dict[str, object]) -> None:
    feature_env = manifest.get("public_train19_feature_env", {})
    if not isinstance(feature_env, dict):
        feature_env = {}
    defaults = {
        "LIKPF_MSEED": 8,
        "MULTISCALE": 0,
        "POSTERIOR": 0,
        "DIPFUSE": 0,
        "TRAJ": 0,
        "LINMDZ": 0,
        "GRFEATS2": 0,
        "PMF": 1,
        "REPSECTION": 0,
        "SELFCORR": 0,
        "GEOSPECTRUM": 0,
        "RATEFEAT": 0,
        "DETERMINISTIC": 0,
        "EVALCAL": 0,
        "GLOBALDECODE": 0,
        "GEOPEARSON": 0,
        "NMODES": 3,
        "MODESK": 1,
        "MODECONF": 1,
        "PNS": 48,
        "PNP": 400,
    }
    for key, value in {**defaults, **feature_env}.items():
        os.environ[str(key)] = str(value)


def materialize_source(asset_root: Path, name: str) -> Path:
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name, LOCAL_ROOT / "cv" / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_full249_anchor_sources")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{name} not found")


def load_public_source(base_asset: Path):
    source_path = materialize_source(base_asset, "public_xgb_train19_source.py")
    source_dir = str(source_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    print(f"[source] public={source_path}", flush=True)
    return importlib.import_module("public_xgb_train19_source")


def configure_online_modules(member_asset: Path) -> None:
    for name in ["live_v2_candidate_generator.py", "sg_path_online_lib.py", "member_path_online_lib.py"]:
        path = materialize_source(member_asset, name)
        d = str(path.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
    import live_v2_candidate_generator as livevp

    livevp._SURFACE_PRIOR_CACHE.clear()
    if hasattr(livevp, "VP_DIVERSE_TOPK"):
        livevp.VP_DIVERSE_TOPK = int(os.environ.get("ROGII_SGPATH_DIVERSE_TOPK", "60") or "60")
    if os.environ.get("ROGII_KEEP_SURFACE_EVENT_COSTS", "0") != "1":
        def _skip_surface_event_cost_columns(records, paths, hw, surface_tops, row_idx):
            return records
        livevp._add_surface_event_cost_columns = _skip_surface_event_cost_columns
        print("[source] skipped unused pseudo_event_* surface cost columns", flush=True)
    print(f"[source] live_v2={Path(livevp.__file__).resolve()}", flush=True)
    patch_keep(KEEP)



def patch_keep(k: int = 60) -> None:
    """Monkeypatch online libs so vp_score top-K uses k instead of hardcoded 24."""
    import member_path_online_lib as memb
    import sg_path_online_lib as sg
    from sg_path_online_lib import (
        PREFIX_COST_COLS,
        _entropy_norm,
        _mean_cost,
        _path_for_row,
        _softmax,
        _well_slices,
        apply_ramped_move,
        build_candidate_pool,
        build_cluster_table,
        make_typewell_sequence,
        score_clusters_with_selector,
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

    def generate_sg_proposal_keep(test_df, data_root, asset_root, base_drift):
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

    memb._sg_proposal_from_scored = sg_proposal_keep
    memb._member_paths_from_scored = member_paths_keep
    sg.generate_sg_proposal = generate_sg_proposal_keep
    print(f"[patch] KEEP={k}", flush=True)



def make_visible_comp_root(comp_root: Path, *, max_wells: int) -> tuple[Path, list[str]]:
    test_dir = comp_root / "test"
    wells = sorted(p.name.split("__horizontal_well.csv")[0] for p in test_dir.glob("*__horizontal_well.csv"))
    if int(max_wells) <= 0:
        print(f"[visible-root] using full test root wells={len(wells)} root={comp_root}", flush=True)
        return comp_root, wells
    keep = wells[: int(max_wells)]
    if len(wells) <= len(keep):
        return comp_root, keep
    out_root = Path("/tmp/rogii_visible_full249_anchor_comp")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_test = out_root / "test"
    out_test.mkdir(parents=True, exist_ok=True)
    train_src = comp_root / "train"
    if train_src.exists():
        os.symlink(train_src, out_root / "train", target_is_directory=True)
    for wid in keep:
        for suffix in ("horizontal_well", "typewell"):
            src = test_dir / f"{wid}__{suffix}.csv"
            if src.exists():
                shutil.copy2(src, out_test / src.name)
    sample = test_dir / "sample_submission.csv"
    if not sample.exists() and (comp_root / "sample_submission.csv").exists():
        sample = comp_root / "sample_submission.csv"
    if sample.exists():
        sub = pd.read_csv(sample)
        mask = sub["id"].astype(str).str.split("_").str[0].isin(keep)
        sub_visible = sub.loc[mask].copy()
        sub_visible.to_csv(out_test / "sample_submission.csv", index=False)
        sub_visible.to_csv(out_root / "sample_submission.csv", index=False)
    print(f"[visible-root] source_wells={len(wells)} keep={len(keep)} root={out_root} ids={keep}", flush=True)
    return out_root, keep


def ensure_fold_dir(root: Path, subdir: str, zip_name: str | None = None) -> Path:
    direct = root / subdir
    if sorted(direct.glob("fold*.txt")):
        return direct
    if zip_name is not None and (root / zip_name).exists():
        out_dir = Path("/tmp") / f"rogii_{subdir}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(root / zip_name) as zf:
            zf.extractall(out_dir)
        for cand in [out_dir / subdir, out_dir]:
            if sorted(cand.glob("fold*.txt")):
                return cand
    raise FileNotFoundError(f"no fold*.txt in {root}/{subdir}")


def predict_lgb(model_dir: Path, features: list[str], test_df: pd.DataFrame, label: str) -> np.ndarray:
    import lightgbm as lgb

    models = sorted(model_dir.glob("fold*.txt"))
    if len(models) != 5:
        raise RuntimeError(f"{label}: expected 5 fold models, found {len(models)}")
    missing = [c for c in features if c not in test_df.columns]
    if missing:
        raise RuntimeError(f"{label}: missing generated features: {missing[:30]} count={len(missing)}")
    x = test_df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    pred = np.zeros(len(x), dtype=np.float64)
    for idx, model_path in enumerate(models, 1):
        booster = lgb.Booster(model_file=str(model_path))
        p = np.asarray(booster.predict(x), dtype=np.float64)
        pred += p / len(models)
        print(f"[predict:{label}] fold={idx}/5 mean={float(np.mean(p)):.6f} std={float(np.std(p)):.6f}", flush=True)
    print(f"[predict:{label}] ensemble mean={float(np.mean(pred)):.6f} std={float(np.std(pred)):.6f}", flush=True)
    return pred


def compute_warp_drift(test_df: pd.DataFrame, data_root: Path, warp_asset: Path) -> np.ndarray:
    sys.path.insert(0, str(warp_asset))
    import deploy_warp as warp

    device = "cpu"
    print(f"[warp] device={device} asset={warp_asset}", flush=True)
    models = warp.load_bundle(warp_asset / "warp_raw_bundle.pt", device)
    wells = test_df["well"].astype(str).to_numpy()
    drift = np.zeros(len(test_df), dtype=np.float32)
    unique_wells = pd.unique(wells)
    for wi, wid in enumerate(unique_wells, 1):
        mask = wells == wid
        hw = pd.read_csv(data_root / "test" / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(data_root / "test" / f"{wid}__typewell.csv")
        sample = warp.build_gr_features_one(hw, tw)
        if sample is not None:
            pred_tvt = warp.predict_ensemble(models, sample, device)
            drift[mask] = (pred_tvt - sample["last_tvt"]).astype(np.float32)
        if wi % 20 == 0 or wi == 1:
            print(f"[warp] wells={wi}/{len(unique_wells)}", flush=True)
    print(f"[warp] drift mean={float(np.mean(drift)):.6f} std={float(np.std(drift)):.6f}", flush=True)
    return drift


def add_cross_features(work: pd.DataFrame) -> list[str]:
    cols: list[str] = []

    def add(name: str, values: np.ndarray | pd.Series) -> None:
        work[name] = np.asarray(values, dtype=np.float32)
        cols.append(name)

    sg = work["sg_prop_d"].to_numpy(np.float32)
    warp_sg = work["warp_sg_prop_d"].to_numpy(np.float32)
    memb_best = work["memb_prop_best_d"].to_numpy(np.float32)
    memb_mean = work["memb_prop_mean_d"].to_numpy(np.float32)
    full_base = work["public_lgb_base_d"].to_numpy(np.float32)
    warp_base = work["warp_base_d"].to_numpy(np.float32)
    pf = work["pf_ancc_d"].to_numpy(np.float32) if "pf_ancc_d" in work.columns else full_base
    beam = work["beam_mean_d"].to_numpy(np.float32) if "beam_mean_d" in work.columns else full_base
    sc = work["sc_ens_d"].to_numpy(np.float32) if "sc_ens_d" in work.columns else full_base

    add("warp_sg_minus_sg_prop", warp_sg - sg)
    add("abs_warp_sg_minus_sg_prop", np.abs(warp_sg - sg))
    add("warp_sg_minus_memb_best", warp_sg - memb_best)
    add("abs_warp_sg_minus_memb_best", np.abs(warp_sg - memb_best))
    add("warp_sg_minus_memb_mean", warp_sg - memb_mean)
    add("abs_warp_sg_minus_memb_mean", np.abs(warp_sg - memb_mean))
    add("warp_sg_minus_full249_base", warp_sg - full_base)
    add("abs_warp_sg_minus_full249_base", np.abs(warp_sg - full_base))
    add("warp_sg_minus_warp_base", warp_sg - warp_base)
    add("sg_prop_minus_full249_base", sg - full_base)

    blend035 = (0.65 * sg + 0.35 * warp_sg).astype(np.float32)
    add("blend035_fullsg_warpsg_d", blend035)
    add("blend035_minus_full249_base", blend035 - full_base)
    add("blend035_minus_memb_best", blend035 - memb_best)
    add("abs_blend035_minus_sg_prop", np.abs(blend035 - sg))

    stack = np.vstack([sg, warp_sg, memb_best, memb_mean, full_base, warp_base, pf, beam, sc]).astype(np.float32)
    add("src_stack_warp_sg_std", np.nanstd(stack, axis=0))
    add("src_stack_warp_sg_range", np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0))
    add("src_stack_warp_sg_mean", np.nanmean(stack, axis=0))
    print(f"[cross] added={len(cols)}", flush=True)
    return cols


def _fill_series(arr: np.ndarray | pd.Series, default: float = 85.0) -> np.ndarray:
    s = pd.Series(arr, dtype="float64")
    if s.notna().sum() == 0:
        return np.full(len(s), default, dtype=np.float64)
    return s.interpolate(limit_direction="both").ffill().bfill().fillna(default).to_numpy(np.float64)


def _prep_typewell(tw: pd.DataFrame, gr_window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float64)
    gr = _fill_series(pd.to_numeric(tw["GR"], errors="coerce"), 85.0)
    ok = np.isfinite(tvt) & np.isfinite(gr)
    tvt = tvt[ok]
    gr = gr[ok]
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    if gr_window and gr_window > 1 and len(gr) >= gr_window:
        gr = pd.Series(gr).rolling(gr_window, center=True, min_periods=1).mean().to_numpy(np.float64)
    return tvt, gr


def _fit_affine(known_tvt: np.ndarray, known_gr: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> tuple[float, float, float]:
    mask = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if int(mask.sum()) < 8 or len(tw_tvt) < 8:
        return 1.0, 0.0, 30.0
    x = np.interp(known_tvt[mask], tw_tvt, tw_gr)
    y = known_gr[mask]
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        b = float(np.nanmedian(y - x)) if len(x) else 0.0
        resid = y - (x + b) if len(x) else np.asarray([30.0], dtype=np.float64)
        return 1.0, b, float(np.clip(np.nanstd(resid), 8.0, 55.0))
    a, b = np.polyfit(x, y, 1)
    for _ in range(2):
        resid = y - (a * x + b)
        med = float(np.nanmedian(resid))
        mad = float(np.nanmedian(np.abs(resid - med))) + 1e-6
        keep = np.abs(resid - med) < 4.0 * 1.4826 * mad
        if int(keep.sum()) < 16:
            break
        x = x[keep]
        y = y[keep]
        a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    return float(np.clip(a, 0.35, 2.5)), float(b), float(np.clip(np.nanstd(resid), 8.0, 55.0))


def _well_slices(wells: np.ndarray) -> list[tuple[str, int, int]]:
    arr = np.asarray(wells).astype(str)
    out: list[tuple[str, int, int]] = []
    start = 0
    while start < len(arr):
        end = start + 1
        while end < len(arr) and arr[end] == arr[start]:
            end += 1
        out.append((str(arr[start]), start, end))
        start = end
    return out


def _segment_endpoints(n: int, seg_rows: int = 128, max_segments: int = 16) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    k = min(max_segments, max(1, int(np.ceil(n / max(1, seg_rows)))))
    return np.unique(np.linspace(0, n - 1, k + 1, dtype=np.int64)[1:]).astype(np.int64)


def _trajectory_cost(cand: np.ndarray, md: np.ndarray, dz: np.ndarray) -> float:
    ends = _segment_endpoints(len(cand), 128, 16)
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


def _datum_cost(cand: np.ndarray, gr: np.ndarray, last_tvt: float, tw_tvt: np.ndarray, tw_gr_cal: np.ndarray, sigma: float) -> float:
    n = len(cand)
    if n == 0:
        return 999.0
    idx = np.arange(0, n, 8, dtype=np.int64)
    if len(idx) == 0 or idx[-1] != n - 1:
        idx = np.r_[idx, n - 1]
    tvt_abs = float(last_tvt) + np.asarray(cand, dtype=np.float64)[idx]
    exp = np.interp(tvt_abs, tw_tvt, tw_gr_cal)
    obs = np.asarray(gr, dtype=np.float64)[idx]
    resid = obs - exp
    return float(np.nanmean(np.log1p((resid / max(float(sigma), 1e-6)) ** 2)))


def _zscore_costs(costs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = costs.copy()
    for col in cols:
        vals = out[col].to_numpy(np.float64)
        med = float(np.nanmedian(vals))
        iqr = float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25))
        scale = iqr if iqr > 1e-9 else float(np.nanstd(vals) + 1e-9)
        out[col + "_z"] = (vals - med) / scale
    return out


def apply_modelb_v2_pair_gate(work: pd.DataFrame, data_root: Path, full249: np.ndarray, modelb_v2: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    wells = work["well"].astype(str).to_numpy()
    costs: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        g = work.iloc[start:end]
        hw = pd.read_csv(data_root / "test" / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(data_root / "test" / f"{wid}__typewell.csv")
        known_mask = hw["TVT_input"].notna().to_numpy()
        known_tvt = pd.to_numeric(hw.loc[known_mask, "TVT_input"], errors="coerce").to_numpy(np.float64)
        known_gr = _fill_series(pd.to_numeric(hw.loc[known_mask, "GR"], errors="coerce"), 85.0)
        tw_tvt, tw_gr = _prep_typewell(tw, gr_window=5)
        a, b, sigma = _fit_affine(known_tvt, known_gr, tw_tvt, tw_gr)
        tw_gr_cal = a * tw_gr + b
        gr = _fill_series(g["gr"].to_numpy(np.float64), 85.0)
        md = g["md_since"].to_numpy(np.float64)
        dz = g["dz"].to_numpy(np.float64)
        last_tvt = float(g["last_tvt"].iloc[0])
        for name, arr in [("full249", full249[start:end]), ("modelb_v2", modelb_v2[start:end])]:
            costs.append(
                {
                    "well": wid,
                    "candidate": name,
                    "traj_cost": _trajectory_cost(arr, md, dz),
                    "gr_cost": _datum_cost(arr, gr, last_tvt, tw_tvt, tw_gr_cal, sigma),
                }
            )
    cost_df = _zscore_costs(pd.DataFrame(costs), ["traj_cost", "gr_cost"])
    cost_by_well = {str(w): g.copy() for w, g in cost_df.groupby("well", sort=False)}
    pred = np.asarray(full249, dtype=np.float64).copy()
    rows: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        sc = cost_by_well[wid].copy()
        sc["score"] = GATE_W_TRAJ * sc["traj_cost_z"].to_numpy(np.float64) + GATE_W_GR * sc["gr_cost_z"].to_numpy(np.float64)
        ordered = sc.sort_values(["score", "candidate"], ascending=[True, True]).reset_index(drop=True)
        full_row = ordered.loc[ordered["candidate"] == "full249"].iloc[0]
        cand_row = ordered.loc[ordered["candidate"] == "modelb_v2"].iloc[0]
        top = ordered.iloc[0]
        margin = float(full_row["score"] - cand_row["score"])
        top_gap = float(ordered.iloc[1]["score"] - ordered.iloc[0]["score"])
        wins = int(float(cand_row["traj_cost_z"]) < float(full_row["traj_cost_z"]))
        wins += int(float(cand_row["gr_cost_z"]) < float(full_row["gr_cost_z"]))
        applied = str(top["candidate"]) == "modelb_v2" and margin >= GATE_MARGIN and top_gap >= GATE_GAP and wins >= GATE_REQ_WINS
        move = np.zeros(end - start, dtype=np.float64)
        if applied:
            move = GATE_ALPHA * np.clip(modelb_v2[start:end] - full249[start:end], -GATE_CAP, GATE_CAP)
            pred[start:end] = full249[start:end] + move
        rows.append(
            {
                "well": wid,
                "top_candidate": str(top["candidate"]),
                "applied": int(applied),
                "margin_vs_full249": margin,
                "top_gap": top_gap,
                "wins": int(wins),
                "mean_abs_move": float(np.mean(np.abs(move))),
                "max_abs_move": float(np.max(np.abs(move))) if len(move) else 0.0,
                "full249_score": float(full_row["score"]),
                "modelb_v2_score": float(cand_row["score"]),
            }
        )
    return pred.astype(np.float64), pd.DataFrame(rows)


def main() -> None:
    t = T0
    base_asset = find_root(BASE_ASSET_CANDS, "public_xgb_train19_source.py", "base_full249")
    member_asset = find_root(MEMBER_ASSET_CANDS, "member_selector_online_common_lgb.txt", "memberpath")
    final_asset = find_root(FINAL_ASSET_CANDS, "final_lgb_modelb_v2_warpsg_rel_folds/fold1.txt", "modelb_v2")
    warp_asset = find_root(WARP_ASSET_CANDS, "deploy_warp.py", "warp")
    base_manifest = json.loads((base_asset / "manifest.json").read_text(encoding="utf-8"))
    manifest = json.loads((final_asset / "manifest.json").read_text(encoding="utf-8"))
    final_features = json.loads((final_asset / "feature_columns.json").read_text(encoding="utf-8"))
    base_features = json.loads((base_asset / "feature_columns.json").read_text(encoding="utf-8"))
    configure_feature_env(base_manifest)
    print(
        f"[asset] final_recipe={manifest.get('recipe')} local_cv={manifest.get('local_cv_rmse')} "
        f"base_features={len(base_features)} final_features={len(final_features)} hash={file_hash(final_features)}",
        flush=True,
    )
    base_model_dir = ensure_fold_dir(base_asset, "lgb_public_train19_folds", "lgb_public_train19_folds.zip")
    final_model_dir = ensure_fold_dir(
        final_asset,
        "final_lgb_modelb_v2_warpsg_rel_folds",
        "final_lgb_modelb_v2_warpsg_rel_folds.zip",
    )
    public = load_public_source(base_asset)
    configure_online_modules(member_asset)
    print(f"[data] DATA={public.DATA} KAGGLE={public.KAGGLE}", flush=True)
    t = stamp("asset_and_source_load", t)

    max_wells = int(os.environ.get("ROGII_MAX_TEST_WELLS", "0") or "0")
    full_data_root = public.DATA.parent if public.DATA.name == "test" else public.DATA
    if not ((full_data_root / "train").exists() and (full_data_root / "test").exists()):
        full_data_root = public.DATA.parent
    data_root, visible_wells = make_visible_comp_root(full_data_root, max_wells=max_wells)
    si, dfield = public._build_imputers(T0)
    test_df = public._build_full(data_root / "test", False, si, dfield, T0, "test")
    test_df = test_df[test_df["well"].astype(str).isin(visible_wells)].reset_index(drop=True)
    print(f"[features] visible_df={test_df.shape} wells={len(visible_wells)} ids={visible_wells}", flush=True)
    t = stamp("public_feature_build_and_filter", t)

    test_df["public_lgb_base_d"] = predict_lgb(base_model_dir, base_features, test_df, "base_full249").astype(np.float32)
    t = stamp("base_full249_lgb_predict", t)

    test_df["warp_base_d"] = compute_warp_drift(test_df, data_root, warp_asset)
    t = stamp("warp_predict", t)

    from member_path_online_lib import build_sg_and_member_path_features
    from sg_path_online_lib import build_sg_path_features

    sg_side, member_side = build_sg_and_member_path_features(test_df, data_root, member_asset, base_source="public_lgb_base_d")
    test_df = pd.concat([test_df.reset_index(drop=True), sg_side.reset_index(drop=True), member_side.reset_index(drop=True)], axis=1)
    t = stamp("sg_and_member_path_features", t)

    warp_sg_side = build_sg_path_features(test_df, data_root, member_asset, base_source="warp_base_d")
    warp_sg_side = warp_sg_side.add_prefix("warp_")
    test_df = pd.concat([test_df.reset_index(drop=True), warp_sg_side.reset_index(drop=True)], axis=1)
    add_cross_features(test_df)
    t = stamp("warp_sg_path_and_cross_features", t)

    for col in ("sg_abs_move_d", "memb_prop_best_d", "memb_path_mtw4_d", "memb_candidate_disagree_std"):
        arr = pd.to_numeric(test_df[col], errors="coerce").to_numpy(float)
        print(f"[audit] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    missing = [c for c in final_features if c not in test_df.columns]
    print(f"[audit] feature_missing_count={len(missing)}", flush=True)
    if missing:
        raise RuntimeError(f"feature mismatch: {missing[:40]}")

    modelb_v2_drift = predict_lgb(final_model_dir, final_features, test_df, "modelb_v2_warpsg_rel")
    full249_drift = test_df["public_lgb_base_d"].to_numpy(np.float64)
    warp_drift = test_df["warp_base_d"].to_numpy(np.float64)
    gate_anchor = ((1.0 - WARP_WEIGHT) * full249_drift + WARP_WEIGHT * warp_drift).astype(np.float64)
    print(
        f"[warp35-anchor] weight={WARP_WEIGHT} mean={float(np.mean(gate_anchor)):.6f} "
        f"std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - full249_drift))):.6f}",
        flush=True,
    )
    drift, gate_diag = apply_modelb_v2_pair_gate(test_df, data_root, gate_anchor, modelb_v2_drift)
    gate_diag.to_csv(GATE_DIAG_PATH, index=False)
    print(
        f"[gate] applied={int(gate_diag['applied'].sum())}/{len(gate_diag)} "
        f"mean_abs_vs_anchor={float(np.mean(np.abs(drift - gate_anchor))):.6f} "
        f"params=alpha{GATE_ALPHA}_cap{GATE_CAP}_m{GATE_MARGIN}_g{GATE_GAP}_w{GATE_REQ_WINS}",
        flush=True,
    )
    tvt = test_df["last_tvt"].to_numpy(np.float64) + drift
    out_full = pd.DataFrame({"id": test_df["id"].to_numpy(), "tvt": tvt})
    sample_path = data_root / "sample_submission.csv"
    if not sample_path.exists():
        sample_path = data_root / "test" / "sample_submission.csv"
    sample = pd.read_csv(sample_path)
    out = sample[["id"]].merge(out_full, on="id", how="left")
    missing_pred = int(out["tvt"].isna().sum())
    if missing_pred:
        raise RuntimeError(f"submission has {missing_pred} missing predictions")
    out.to_csv(OUT_PATH, index=False)
    summary = {
        "recipe": "modelb_f2_pairgate_full249_warp_keep60_cv6495739",
        "semantic_local_cv": 6.495739,
        "modelb_f2_direct_cv": 5.854847,
        "warp35_direct_cv": 7.362776,
        "keep": KEEP,
        "anchor": "full249_warp_WARP35",
        "warp_weight": WARP_WEIGHT,
        "candidate": "modelb_f2_warpsg_rel_keep60",
        "gate_params": {
            "alpha": GATE_ALPHA,
            "cap": GATE_CAP,
            "margin": GATE_MARGIN,
            "gap": GATE_GAP,
            "req_wins": GATE_REQ_WINS,
            "w_traj": GATE_W_TRAJ,
            "w_gr": GATE_W_GR,
        },
        "rows": int(len(out)),
        "wells": int(test_df["well"].nunique()),
        "applied_wells": int(gate_diag["applied"].sum()),
        "mean_abs_vs_anchor": float(np.mean(np.abs(drift - gate_anchor))),
        "mean_abs_vs_full249": float(np.mean(np.abs(drift - full249_drift))),
        "private_safe": "Uses official test visible columns, full hidden GR, known heel TVT_input calibration, and pretrained assets only.",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    perwell_std = float(pd.DataFrame({"well": test_df["well"].to_numpy(), "tvt": tvt}).groupby("well")["tvt"].std().median())
    print(
        f"[sanity] rows={len(out)} wells={test_df['well'].nunique()} pred_mean={float(np.nanmean(tvt)):.6f} "
        f"pred_std={float(np.nanstd(tvt)):.6f} perwell_std_med={perwell_std:.6f}",
        flush=True,
    )
    stamp("final_lgb_predict_and_write", t)
    print(f"[done] wrote {OUT_PATH} summary={SUMMARY_PATH} total_elapsed={time.time() - T0:.2f}s", flush=True)


T0 = time.time()

if __name__ == "__main__":
    main()
