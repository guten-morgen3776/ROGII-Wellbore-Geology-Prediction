#!/usr/bin/env python3
"""EXP2: Strict Scheme2 gate with warp35 anchor + ModelB-v2 in the pool.

Anchor key remains 'full249' but value is warp35 = 0.65*full249 + 0.35*WARP.
Pool: upf_level, sg_prop (UPF-anchor), upf_sg_modelb, modelb_v2.
Gate: Scheme2-exact alpha=0.70, cap=6, margin=0.75, gap=0.05, req_wins=1.
Local OOF CV ~7.101739 / LOWO-proxy ~7.182616.

Set ROGII_MAX_TEST_WELLS to a positive number only for local smoke/runtime tests.
"""

from __future__ import annotations

import glob
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import time
import warnings
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

T0 = time.time()

os.environ["MODE"] = "infer"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("N_JOBS", os.environ.get("ROGII_N_JOBS", "4"))
os.environ.setdefault("LOG_WELL_EVERY", "1")
os.environ.setdefault("TRAIN_XGB_DEVICE", "cpu")
os.environ.setdefault("XGB_GPU_FALLBACK", "1")
os.environ.setdefault("INFER_LGB_DEVICE", "cpu")


LOCAL_ROOT = Path("/root/rogii")
LOCAL_DATASET = LOCAL_ROOT / "datasets/rogii-wellbore-geology-prediction"
LOCAL_ASSET = LOCAL_ROOT / "datasets_upload/rogii-public-train19-lgb5fold-assets"
KAGGLE_ASSET = Path("/kaggle/input/rogii-public-train19-lgb5fold-assets")
LOCAL_UPF_ASSET = LOCAL_ROOT / "datasets_upload/rogii-full249-upflevel-lgb5fold-assets-v001"
KAGGLE_UPF_ASSET = Path("/kaggle/input/rogii-full249-upflevel-lgb5fold-assets-v001")
LOCAL_SG_ASSET = LOCAL_ROOT / "datasets_upload/rogii-public-train19-sgpath-lgb5fold-assets"
KAGGLE_SG_ASSET = Path("/kaggle/input/rogii-public-train19-sgpath-lgb5fold-assets")
LOCAL_UPF_SG_MODELB_ASSET = LOCAL_ROOT / "datasets_upload/rogii-upflevel-sgpath-modelb-assets-v001"
KAGGLE_UPF_SG_MODELB_ASSET = Path("/kaggle/input/rogii-upflevel-sgpath-modelb-assets-v001")
LOCAL_WARP_ASSET = LOCAL_ROOT / "my_explainer_submissions/datasets/exp207-warp"
KAGGLE_WARP_ASSET = Path("/kaggle/input/rogii-warp-arm-v001")
LOCAL_MEMBER_ASSET = LOCAL_ROOT / "datasets_upload/rogii-online-common-memberpath-assets-v001"
KAGGLE_MEMBER_ASSET = Path("/kaggle/input/rogii-online-common-memberpath-assets-v001")
KEEP = 60
LOCAL_MODELB_ASSET = LOCAL_ROOT / "datasets_upload/rogii-modelb-f2-full249-warp-keep60-assets-v001"
KAGGLE_MODELB_ASSET = Path("/kaggle/input/rogii-modelb-f2-full249-warp-keep60-assets-v001")
SOURCE_NAME = "public_xgb_train19_source.py"
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent

WARP_WEIGHT = 0.35
TOP4_ANCHOR_MODE = "exp2_scheme2_warp35_plus_modelb"
TOP4_TAU = 0.7
TOP4_ALPHA = 0.8
TOP4_CLIP = 99.0
TOP4_W_TRAJ = 1.0
TOP4_W_GR = 0.5
TOP4_W_SUPPORT = 0.2
TOP4_CANDIDATES = ("sg_prop", "upf_sg_modelb", "upf_level", "modelb_v2", "full249")

GATE_ALPHA = 0.70
GATE_CAP = 6.0
GATE_MARGIN = 0.75
GATE_GAP = 0.05
GATE_REQ_WINS = 1
GATE_W_TRAJ = 0.5
GATE_W_GR = 1.0
GATE_W_SUPPORT = 0.2

if LOCAL_DATASET.exists() and not Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction").exists():
    os.environ.setdefault("DATA_DIR", str(LOCAL_DATASET))


STRUCT_SEED = 1745
STRUCT_MOM = 0.998
STRUCT_VN = 0.002
STRUCT_PN = 0.005
STRUCT_RP = 0.1
STRUCT_RR = 0.001
STRUCT_RATE_OFFSETS = (-0.004, 0.0, 0.004)
STRUCT_RATE_CLIP = 0.08


@dataclass(frozen=True)
class FamilyConfig:
    name: str
    prior: float
    tau: float
    n_seeds: int
    n_particles: int
    obs_power: float
    resamp_frac: float
    rate_noise_scale: float = 1.0
    resample_rate_noise_scale: float = 1.0
    init_rate_noise_scale: float = 1.0
    init_pos_noise_scale: float = 1.0
    early_rate_noise_scale: float = 1.0
    early_rate_frac: float = 0.0


FAMILIES = (
    FamilyConfig("struct", 1.0 / 6.0, 3.0, 16, 120, 1.00, 0.50),
    FamilyConfig("softobs", 1.0 / 6.0, 3.0, 32, 300, 0.55, 0.35),
    FamilyConfig("rate075", 1.0 / 3.0, 8.0, 16, 120, 0.60, 0.35, rate_noise_scale=0.75, resample_rate_noise_scale=0.75),
    FamilyConfig(
        "starttight",
        1.0 / 3.0,
        8.0,
        16,
        120,
        0.60,
        0.35,
        rate_noise_scale=0.75,
        resample_rate_noise_scale=0.75,
        init_rate_noise_scale=0.50,
        init_pos_noise_scale=0.75,
        early_rate_noise_scale=0.55,
        early_rate_frac=0.25,
    ),
)

UPF_FEATURES = [
    "upf_path_d",
    "upf_level_d",
    "upf_level_vs_full249_base",
    "upf_level_vs_pf_ancc",
    "upf_mode_std",
    "upf_mode_range",
    "upf_entropy",
    "upf_top_prob",
    "upf_top2_gap_ft",
    "upf_neartie_10_25",
]


def stamp(label: str, start: float) -> float:
    now = time.time()
    print(f"[timing] {label}={now - start:.2f}s total={now - T0:.2f}s", flush=True)
    return now


def file_hash(items: list[str]) -> str:
    return hashlib.md5(",".join(items).encode()).hexdigest()[:8]


def find_comp_root() -> Path:
    candidates = [
        Path("/kaggle/input/competitions/rogii-wellbore-geology-prediction"),
        Path("/kaggle/input/rogii-wellbore-geology-prediction"),
        Path(os.environ.get("DATA_DIR", "")),
        LOCAL_DATASET,
    ]
    for root in candidates:
        if root and (root / "train").exists() and (root / "test").exists():
            return root
    raise FileNotFoundError("competition data root not found")


def make_visible_comp_root(comp_root: Path, max_wells: int) -> tuple[Path, list[str]]:
    test_dir = comp_root / "test"
    wells = sorted(p.name.split("__horizontal_well.csv")[0] for p in test_dir.glob("*__horizontal_well.csv"))
    keep = wells[: int(max_wells)]
    if len(keep) == len(wells):
        print(f"[visible-root] source already has {len(keep)} test wells: {keep}", flush=True)
        return comp_root, keep

    out_root = Path("/tmp/rogii_visible_upflevel_comp")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_test = out_root / "test"
    out_test.mkdir(parents=True, exist_ok=True)
    os.symlink(comp_root / "train", out_root / "train", target_is_directory=True)
    for wid in keep:
        for suffix in ("horizontal_well", "typewell"):
            src = test_dir / f"{wid}__{suffix}.csv"
            if src.exists():
                shutil.copy2(src, out_test / src.name)
    sample = comp_root / "sample_submission.csv"
    if not sample.exists():
        sample = test_dir / "sample_submission.csv"
    if sample.exists():
        sub = pd.read_csv(sample)
        mask = sub["id"].astype(str).str.split("_").str[0].isin(keep)
        sub_visible = sub.loc[mask].copy()
        sub_visible.to_csv(out_root / "sample_submission.csv", index=False)
        sub_visible.to_csv(out_test / "sample_submission.csv", index=False)
    print(f"[visible-root] source_wells={len(wells)} keep={len(keep)} root={out_root} ids={keep}", flush=True)
    return out_root, keep


def find_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_PUBLIC_TRAIN19_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_ASSET, LOCAL_ASSET])
    for root in candidates:
        if (root / "feature_columns.json").exists() and (root / "manifest.json").exists():
            return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        mani = root / "manifest.json"
        if not mani.exists():
            continue
        try:
            recipe = json.loads(mani.read_text(encoding="utf-8")).get("recipe", "")
        except Exception:
            recipe = ""
        if recipe == "public_train19_features_lgb_5fold_raw_drift":
            return root
    raise FileNotFoundError("public train19 LGB asset root not found")


def find_upf_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_UPFLEVEL_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_UPF_ASSET, LOCAL_UPF_ASSET])
    for root in candidates:
        if (root / "feature_columns.json").exists() and (root / "manifest.json").exists():
            try:
                recipe = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("recipe", "")
            except Exception:
                recipe = ""
            if recipe == "full249_plus_upf_level10_cached_gap6_lgb5fold":
                return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        mani = root / "manifest.json"
        if not mani.exists():
            continue
        try:
            recipe = json.loads(mani.read_text(encoding="utf-8")).get("recipe", "")
        except Exception:
            recipe = ""
        if recipe == "full249_plus_upf_level10_cached_gap6_lgb5fold":
            return root
    raise FileNotFoundError("full249+UPF final LGB asset root not found")


def find_sg_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_SGPATH_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_SG_ASSET, LOCAL_SG_ASSET])
    for root in candidates:
        if (root / "sg_path_online_lib.py").exists() and (root / "live_v2_candidate_generator.py").exists():
            return root
    for src in glob.glob("/kaggle/input/**/sg_path_online_lib.py", recursive=True):
        root = Path(src).parent
        if (root / "live_v2_candidate_generator.py").exists():
            return root
    raise FileNotFoundError("sg_path online asset root not found")


def find_upf_sg_modelb_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_UPF_SG_MODELB_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend([KAGGLE_UPF_SG_MODELB_ASSET, LOCAL_UPF_SG_MODELB_ASSET])
    for root in candidates:
        if (root / "feature_columns.json").exists() and (root / "manifest.json").exists():
            try:
                recipe = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("recipe", "")
            except Exception:
                recipe = ""
            if recipe == "full249_upf_level10_gap6_anchor_sgpath_modelb_lgb5fold":
                return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        mani = root / "manifest.json"
        if not mani.exists():
            continue
        try:
            recipe = json.loads(mani.read_text(encoding="utf-8")).get("recipe", "")
        except Exception:
            recipe = ""
        if recipe == "full249_upf_level10_gap6_anchor_sgpath_modelb_lgb5fold":
            return root
    raise FileNotFoundError("UPF sg_path Model-B asset root not found")


def find_warp_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_WARP_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_WARP_ASSET,
            Path("/kaggle/input/datasets/yiyu0716/rogii-warp-arm-v001"),
            LOCAL_WARP_ASSET,
        ]
    )
    for root in candidates:
        if (root / "deploy_warp.py").exists() and (root / "warp_raw_bundle.pt").exists():
            return root
    for marker in glob.glob("/kaggle/input/**/deploy_warp.py", recursive=True):
        root = Path(marker).parent
        if (root / "warp_raw_bundle.pt").exists():
            return root
    raise FileNotFoundError("WARP asset root not found (deploy_warp.py + warp_raw_bundle.pt)")


def find_member_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_MEMBER_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_MEMBER_ASSET,
            Path("/kaggle/input/datasets/yiyu0716/rogii-online-common-memberpath-assets-v001"),
            LOCAL_MEMBER_ASSET,
        ]
    )
    for root in candidates:
        if (root / "member_selector_online_common_lgb.txt").exists() or (root / "member_path_online_lib.py").exists():
            return root
    for marker in glob.glob("/kaggle/input/**/member_path_online_lib.py", recursive=True):
        return Path(marker).parent
    raise FileNotFoundError("online common memberpath asset root not found")


def find_modelb_asset_root() -> Path:
    candidates = []
    env_asset = os.environ.get("ROGII_MODELB_ASSET")
    if env_asset:
        candidates.append(Path(env_asset))
    candidates.extend(
        [
            KAGGLE_MODELB_ASSET,
            Path("/kaggle/input/datasets/yiyu0716/rogii-modelb-f2-full249-warp-keep60-assets-v001"),
            Path("/kaggle/input/rogii-modelb-f2-full249-warp-keep60-assets-v001"),
            LOCAL_MODELB_ASSET,
        ]
    )
    for root in candidates:
        folds = root / "final_lgb_modelb_v2_warpsg_rel_folds"
        if (root / "feature_columns.json").exists() and (
            folds.exists() or (root / "final_lgb_modelb_v2_warpsg_rel_folds.zip").exists()
        ):
            return root
    for fj in glob.glob("/kaggle/input/**/feature_columns.json", recursive=True):
        root = Path(fj).parent
        if (root / "final_lgb_modelb_v2_warpsg_rel_folds").exists() or (
            root / "final_lgb_modelb_v2_warpsg_rel_folds.zip"
        ).exists():
            return root
    raise FileNotFoundError("ModelB-v2 warpsg asset root not found")


def ensure_modelb_model_dir(asset_root: Path) -> Path:
    direct = asset_root / "final_lgb_modelb_v2_warpsg_rel_folds"
    if sorted(direct.glob("fold*.txt")):
        return direct
    zpath = asset_root / "final_lgb_modelb_v2_warpsg_rel_folds.zip"
    if zpath.exists():
        out_dir = Path("/tmp/rogii_modelb_v2_warpsg_folds")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        for cand in (out_dir / "final_lgb_modelb_v2_warpsg_rel_folds", out_dir):
            if sorted(cand.glob("fold*.txt")):
                return cand
    raise FileNotFoundError(f"no ModelB-v2 fold*.txt under {asset_root}")


def materialize_member_source(asset_root: Path, name: str) -> Path:
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name, LOCAL_MEMBER_ASSET / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_memberpath_sources")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{name} not found in member asset root {asset_root}")


def configure_member_modules(asset_root: Path) -> None:
    for name in ("live_v2_candidate_generator.py", "sg_path_online_lib.py", "member_path_online_lib.py"):
        path = materialize_member_source(asset_root, name)
        d = str(path.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
        # Force re-import from this asset when switching between member vs UPF sg libs.
        mod = name.replace(".py", "")
        if mod in sys.modules:
            del sys.modules[mod]
    print(f"[source] member modules from {asset_root}", flush=True)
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



def add_modelb_cross_features(work: pd.DataFrame) -> list[str]:
    cols: list[str] = []

    def add(name: str, values) -> None:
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


def predict_modelb_v2_drift(
    test_df: pd.DataFrame,
    data_root: Path,
    base_pred: np.ndarray,
    warp_pred: np.ndarray,
    member_asset: Path,
    modelb_asset: Path,
) -> np.ndarray:
    """Build ModelB-v2 features on an isolated frame so Scheme2 UPF-sg columns stay clean."""
    mb_df = test_df.copy()
    mb_df["public_lgb_base_d"] = np.asarray(base_pred, dtype=np.float32)
    mb_df["warp_base_d"] = np.asarray(warp_pred, dtype=np.float32)
    configure_member_modules(member_asset)
    from member_path_online_lib import build_sg_and_member_path_features
    from sg_path_online_lib import build_sg_path_features

    sg_side, member_side = build_sg_and_member_path_features(
        mb_df, data_root, member_asset, base_source="public_lgb_base_d"
    )
    mb_df = pd.concat([mb_df.reset_index(drop=True), sg_side.reset_index(drop=True), member_side.reset_index(drop=True)], axis=1)
    warp_sg_side = build_sg_path_features(mb_df, data_root, member_asset, base_source="warp_base_d")
    warp_sg_side = warp_sg_side.add_prefix("warp_")
    mb_df = pd.concat([mb_df.reset_index(drop=True), warp_sg_side.reset_index(drop=True)], axis=1)
    add_modelb_cross_features(mb_df)

    final_features = json.loads((modelb_asset / "feature_columns.json").read_text(encoding="utf-8"))
    model_dir = ensure_modelb_model_dir(modelb_asset)
    missing = [c for c in final_features if c not in mb_df.columns]
    if missing:
        raise RuntimeError(f"ModelB-v2 missing features: {missing[:40]}")
    pred = predict_lgb(model_dir, final_features, mb_df, "modelb_v2_warpsg_rel")
    print(
        f"[modelb_v2] drift mean={float(np.mean(pred)):.6f} std={float(np.std(pred)):.6f}",
        flush=True,
    )
    return pred.astype(np.float64)


def predict_warp_drift(warp_asset: Path, test_df: pd.DataFrame, data_root: Path) -> np.ndarray:
    """Online WARP drift on official test wells (CPU; matches warp-v001 kernel)."""
    sys.path.insert(0, str(warp_asset))
    import deploy_warp as warp  # noqa: WPS433

    device = "cpu"
    print(f"[warp] asset={warp_asset} device={device}", flush=True)
    models = warp.load_bundle(warp_asset / "warp_raw_bundle.pt", device)
    wells = test_df["well"].astype(str).to_numpy()
    drift_warp = np.zeros(len(test_df), dtype=np.float32)
    uw = np.unique(wells)
    for wi, wid in enumerate(uw):
        m = wells == wid
        hw_path = data_root / "test" / f"{wid}__horizontal_well.csv"
        tw_path = data_root / "test" / f"{wid}__typewell.csv"
        hw = pd.read_csv(hw_path)
        tw = pd.read_csv(tw_path)
        S = warp.build_gr_features_one(hw, tw)
        if S is not None:
            pred_tvt = warp.predict_ensemble(models, S, device)
            drift_warp[m] = (pred_tvt - S["last_tvt"]).astype(np.float32)
        if (wi + 1) % 20 == 0:
            print(f"[warp] {wi + 1}/{len(uw)} wells", flush=True)
    print(
        f"[warp] drift mean={float(drift_warp.mean()):.6f} std={float(drift_warp.std()):.6f}",
        flush=True,
    )
    return drift_warp.astype(np.float64)


def ensure_model_dir(asset_root: Path) -> Path:
    direct = asset_root / "lgb_public_train19_folds"
    if sorted(direct.glob("fold*.txt")):
        return direct
    zpath = asset_root / "lgb_public_train19_folds.zip"
    if zpath.exists():
        out_dir = Path("/tmp/rogii_public_train19_lgb5fold_assets")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        for cand in (out_dir / "lgb_public_train19_folds", out_dir):
            if sorted(cand.glob("fold*.txt")):
                return cand
    raise FileNotFoundError(f"no fold*.txt models under {asset_root}")


def ensure_final_model_dir(asset_root: Path) -> Path:
    direct = asset_root / "final_lgb_folds"
    if sorted(direct.glob("model_fold*.txt")):
        return direct
    zpath = asset_root / "final_lgb_folds.zip"
    if zpath.exists():
        out_dir = Path("/tmp/rogii_full249_upflevel_lgb5fold_assets")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out_dir)
        for cand in (out_dir / "final_lgb_folds", out_dir):
            if sorted(cand.glob("model_fold*.txt")):
                return cand
    raise FileNotFoundError(f"no model_fold*.txt models under {asset_root}")


def ensure_upf_sg_modelb_dir(asset_root: Path) -> Path:
    direct = asset_root / "upf_sg_modelb_folds"
    if sorted(direct.glob("model_fold*.txt")):
        return direct
    raise FileNotFoundError(f"no model_fold*.txt models under {direct}")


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


def materialize_public_source(asset_root: Path) -> Path:
    candidates = [Path(__file__).resolve().with_name(SOURCE_NAME), asset_root / SOURCE_NAME, LOCAL_ASSET / SOURCE_NAME]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_public_train19_source")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / SOURCE_NAME
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{SOURCE_NAME} not found")


def load_public_source(asset_root: Path):
    source_path = materialize_public_source(asset_root)
    source_dir = str(source_path.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    print(f"[source] using {source_path}", flush=True)
    return importlib.import_module("public_xgb_train19_source")


def materialize_sg_source(asset_root: Path, name: str) -> Path:
    candidates = [Path(__file__).resolve().with_name(name), asset_root / name, LOCAL_SG_ASSET / name]
    for src in candidates:
        if src.exists():
            if str(src).startswith("/kaggle/input/"):
                dst_dir = Path("/tmp/rogii_sgpath_sources")
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / name
                shutil.copy2(src, dst)
                return dst
            return src
    raise FileNotFoundError(f"{name} not found in sg asset root {asset_root}")


def configure_sg_modules(asset_root: Path) -> None:
    for name in ("live_v2_candidate_generator.py", "sg_path_online_lib.py"):
        path = materialize_sg_source(asset_root, name)
        d = str(path.parent)
        if d not in sys.path:
            sys.path.insert(0, d)
    import live_v2_candidate_generator as livevp

    if hasattr(livevp, "_SURFACE_PRIOR_CACHE"):
        livevp._SURFACE_PRIOR_CACHE.clear()
    if hasattr(livevp, "VP_DIVERSE_TOPK"):
        livevp.VP_DIVERSE_TOPK = int(os.environ.get("ROGII_SGPATH_DIVERSE_TOPK", "60") or "60")
    print(f"[source] live_v2={Path(livevp.__file__).resolve()}", flush=True)


def predict_lgb(model_dir: Path, features: list[str], test_df: pd.DataFrame, label: str) -> np.ndarray:
    import lightgbm as lgb

    models = sorted(model_dir.glob("fold*.txt")) or sorted(model_dir.glob("model_fold*.txt"))
    if len(models) != 5:
        raise RuntimeError(f"expected 5 fold models, found {len(models)}")
    miss = [c for c in features if c not in test_df.columns]
    if miss:
        raise RuntimeError(f"missing generated features: {miss[:30]}")
    x = test_df[features].replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)
    pred = np.zeros(len(x), dtype=np.float64)
    for idx, model_path in enumerate(models, 1):
        booster = lgb.Booster(model_file=str(model_path))
        p = np.asarray(booster.predict(x), dtype=np.float64)
        pred += p / len(models)
        print(f"[predict:{label}] fold={idx}/5 mean={float(np.mean(p)):.6f} std={float(np.std(p)):.6f}", flush=True)
    return pred


def _robust_rate(tvt: np.ndarray, z: np.ndarray, md: np.ndarray) -> float | None:
    u = np.asarray(tvt, dtype=np.float64) + np.asarray(z, dtype=np.float64)
    md = np.asarray(md, dtype=np.float64)
    du = np.diff(u)
    dm = np.diff(md)
    ok = np.isfinite(du) & np.isfinite(dm) & (dm > 0)
    if int(ok.sum()) < 3:
        return None
    vals = du[ok] / dm[ok]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return None
    lo, hi = np.nanquantile(vals, [0.05, 0.95])
    vals = vals[(vals >= lo) & (vals <= hi)]
    if len(vals) == 0:
        return None
    return float(np.nanmedian(vals))


def _rate_bank(hw: pd.DataFrame) -> np.ndarray:
    known = hw[hw["TVT_input"].notna()]
    hs = int(len(known))
    tvt = hw["TVT_input"].to_numpy(np.float64)
    z = hw["Z"].to_numpy(np.float64)
    md = hw["MD"].to_numpy(np.float64)
    base_rates: list[float] = []
    for win in (30, 60, 120, 300, 800, hs):
        start = max(0, hs - int(win))
        rate = _robust_rate(tvt[start:hs], z[start:hs], md[start:hs])
        if rate is not None and np.isfinite(rate):
            base_rates.append(rate)
    if not base_rates:
        base_rates = [0.0]
    bank: list[float] = []
    for rate in base_rates[:4]:
        for off in STRUCT_RATE_OFFSETS:
            val = float(np.clip(rate + off, -STRUCT_RATE_CLIP, STRUCT_RATE_CLIP))
            if not any(abs(val - prev) < 1e-6 for prev in bank):
                bank.append(val)
    return np.asarray(bank or [0.0], dtype=np.float64)


def _run_pf_family_bank(
    hw: pd.DataFrame,
    tw: pd.DataFrame,
    rates: np.ndarray,
    cfg: FamilyConfig,
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray]:
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].to_numpy(np.float64)
    tw_gr = tw_s["GR"].astype(float).interpolate(limit_direction="both").fillna(tw_s["GR"].mean()).to_numpy(np.float64)
    known = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    s_count = int(cfg.n_seeds)
    if len(ev) == 0:
        return np.empty((s_count, 0), dtype=np.float32), np.zeros(s_count, dtype=np.float64)

    last = known.iloc[-1]
    last_tvt = float(last["TVT_input"])
    last_z = float(last["Z"])
    prev_md = float(last["MD"])
    tw_at_k = np.interp(known["TVT_input"].to_numpy(np.float64), tw_tvt, tw_gr)
    gr_known = known["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    gs = float(np.clip(np.nanstd(gr_known - tw_at_k), 10.0, 60.0))
    if not np.isfinite(gs) or gs <= 0:
        gs = 30.0

    n = int(cfg.n_particles)
    seed = int((STRUCT_SEED + 104729 * (FAMILIES.index(cfg) + 1) + int(seed_base)) % (2**32 - 1))
    rng = np.random.default_rng(seed)
    rate_mu = np.asarray([float(rates[i % len(rates)]) for i in range(s_count)], dtype=np.float64)
    pos = last_tvt + last_z + 2.0 * cfg.init_pos_noise_scale * rng.standard_normal((s_count, n))
    rate = rate_mu[:, None] + 0.01 * cfg.init_rate_noise_scale * rng.standard_normal((s_count, n))
    weights = np.ones((s_count, n), dtype=np.float64) / n
    gr_all = hw["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    out = np.empty((s_count, len(ev)), dtype=np.float32)
    log_lik = np.zeros(s_count, dtype=np.float64)
    ev_indices = list(ev.index)
    denom = max(len(ev_indices) - 1, 1)

    for step_i, ridx in enumerate(ev_indices):
        md_i = float(hw.at[ridx, "MD"])
        z_i = float(hw.at[ridx, "Z"])
        gr_i = float(gr_all[ridx])
        dm_step = max(md_i - prev_md, 1.0)
        local_rate_scale = cfg.rate_noise_scale
        if cfg.early_rate_frac > 0.0 and (step_i / denom) <= cfg.early_rate_frac:
            local_rate_scale *= cfg.early_rate_noise_scale
        rate_n = STRUCT_MOM * rate + (1.0 - STRUCT_MOM) * rate_mu[:, None]
        rate_n = rate_n + STRUCT_VN * local_rate_scale * rng.standard_normal((s_count, n))
        pos_n = pos + rate_n * dm_step + STRUCT_PN * rng.standard_normal((s_count, n))
        tvt_p = np.clip(pos_n - z_i, tw_tvt[0] - 100.0, tw_tvt[-1] + 100.0)
        pos_n = tvt_p + z_i

        expected_gr = np.interp(tvt_p.ravel(), tw_tvt, tw_gr).reshape(s_count, n)
        d = (gr_i - expected_gr) / gs
        lk = np.exp(-0.5 * cfg.obs_power * np.minimum(d * d, 80.0))
        lk = np.maximum(lk, 1e-30)
        avg_lk = np.sum(weights * lk, axis=1)
        log_lik += np.log(np.maximum(avg_lk, 1e-30))
        weights_n = weights * lk
        sw = np.sum(weights_n, axis=1)
        ok = sw > 0
        weights_n[ok] = weights_n[ok] / sw[ok, None]
        if np.any(~ok):
            weights_n[~ok] = 1.0 / n
        n_eff = 1.0 / np.sum(weights_n * weights_n, axis=1)
        resample = n_eff < cfg.resamp_frac * n
        if np.any(resample):
            for si in np.flatnonzero(resample):
                cum = np.cumsum(weights_n[si])
                u0 = rng.uniform(0, 1.0 / n)
                idx = np.clip(np.searchsorted(cum, u0 + np.arange(n) / n), 0, n - 1)
                pos[si] = pos_n[si, idx] + STRUCT_RP * rng.standard_normal(n)
                rate[si] = rate_n[si, idx] + STRUCT_RR * cfg.resample_rate_noise_scale * rng.standard_normal(n)
                weights[si] = 1.0 / n
            keep = ~resample
            pos[keep] = pos_n[keep]
            rate[keep] = rate_n[keep]
            weights[keep] = weights_n[keep]
        else:
            pos = pos_n
            rate = rate_n
            weights = weights_n
        out[:, step_i] = np.sum(weights * (pos - z_i), axis=1).astype(np.float32)
        prev_md = md_i
    return out, log_lik


def _softmax_lik(liks: np.ndarray, tau: float) -> np.ndarray:
    liks = np.asarray(liks, dtype=np.float64)
    if len(liks) == 0:
        return liks
    x = (liks - float(np.nanmax(liks))) / float(tau)
    w = np.exp(np.clip(x, -700.0, 0.0))
    sw = float(w.sum())
    return w / sw if sw > 0 else np.ones_like(w) / len(w)


def _cluster_modes(levels: np.ndarray, weights: np.ndarray, cluster_gap: float) -> tuple[np.ndarray, np.ndarray]:
    if len(levels) == 0:
        return np.asarray([0.0], dtype=np.float64), np.asarray([1.0], dtype=np.float64)
    order = np.argsort(levels)
    levels_s = levels[order]
    weights_s = weights[order]
    clusters: list[list[int]] = []
    cur = [0]
    for i in range(1, len(levels_s)):
        if float(levels_s[i] - levels_s[i - 1]) > float(cluster_gap):
            clusters.append(cur)
            cur = [i]
        else:
            cur.append(i)
    clusters.append(cur)
    mode_levels = []
    mode_probs = []
    for idx in clusters:
        ww = weights_s[idx]
        pp = float(ww.sum())
        if pp <= 0:
            continue
        mode_probs.append(pp)
        mode_levels.append(float(np.sum(ww * levels_s[idx]) / pp))
    probs = np.asarray(mode_probs, dtype=np.float64)
    vals = np.asarray(mode_levels, dtype=np.float64)
    probs = probs / float(probs.sum()) if probs.sum() > 0 else np.ones_like(probs) / len(probs)
    return vals, probs


def _well_upf_features(
    well: str,
    g: pd.DataFrame,
    data_root: Path,
    base_pred: np.ndarray,
    cluster_gap: float,
) -> pd.DataFrame:
    hw = pd.read_csv(data_root / "test" / f"{well}__horizontal_well.csv")
    tw = pd.read_csv(data_root / "test" / f"{well}__typewell.csv")
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) != len(g):
        raise RuntimeError(f"{well}: event rows mismatch hw={len(ev)} feature_table={len(g)}")
    known = hw[hw["TVT_input"].notna()]
    last_tvt = float(known["TVT_input"].iloc[-1]) if len(known) else float(g["last_tvt"].iloc[0])
    rates = _rate_bank(hw)
    well_seed_base = zlib.crc32(str(well).encode("utf-8")) & 0xFFFFFFFF

    all_paths: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    fam_stats: dict[str, object] = {}
    for cfg in FAMILIES:
        t_family = time.time()
        path_abs, fam_liks = _run_pf_family_bank(hw, tw, rates, cfg, well_seed_base)
        paths = (path_abs.astype(np.float32) - np.float32(last_tvt)).astype(np.float32)
        seed_w = _softmax_lik(np.asarray(fam_liks, dtype=np.float64), cfg.tau)
        all_paths.append(paths)
        all_weights.append((cfg.prior * seed_w).astype(np.float64))
        fam_stats[cfg.name] = {
            "sec": float(time.time() - t_family),
            "seeds": int(cfg.n_seeds),
            "particles": int(cfg.n_particles),
            "rows": int(len(ev)),
        }
        print(
            f"[upf] well={well} family={cfg.name} seeds={cfg.n_seeds} particles={cfg.n_particles} "
            f"rows={len(ev)} sec={time.time() - t_family:.2f}",
            flush=True,
        )

    paths = np.concatenate(all_paths, axis=0).astype(np.float32)
    weights = np.concatenate(all_weights, axis=0).astype(np.float64)
    weights = weights / float(weights.sum())
    levels = paths.mean(axis=1).astype(np.float64)
    upf_path = (weights[:, None] * paths.astype(np.float64)).sum(axis=0)
    upf_level = float(np.sum(weights * levels))

    mode_levels, mode_probs = _cluster_modes(levels, weights, cluster_gap)
    by_prob = np.argsort(mode_probs)[::-1]
    mode_levels = mode_levels[by_prob]
    mode_probs = mode_probs[by_prob]
    if len(mode_probs) > 1:
        top2_gap = float(abs(mode_levels[0] - mode_levels[1]))
        near_tie = float(10.0 <= top2_gap <= 25.0 and mode_probs[1] >= 0.60 * mode_probs[0] and mode_probs[1] >= 0.20)
    else:
        top2_gap = 0.0
        near_tie = 0.0
    mode_std = float(np.sqrt(np.sum(mode_probs * (mode_levels - upf_level) ** 2)))
    if len(mode_probs) <= 1:
        entropy = 0.0
    else:
        entropy = float(-np.sum(mode_probs * np.log(np.maximum(mode_probs, 1e-12))) / math.log(len(mode_probs)))
    csum = np.cumsum(mode_probs)
    keep = (mode_probs > 0.03) | (csum <= 0.95)
    if len(keep):
        keep[0] = True
    kept_levels = mode_levels[keep] if np.any(keep) else mode_levels[:1]
    mode_range = float(np.max(kept_levels) - np.min(kept_levels)) if len(kept_levels) else 0.0
    base_level = float(np.mean(base_pred[g.index.to_numpy()]))
    pf_ancc_level = float(np.mean(g["pf_ancc_d"].to_numpy(np.float64)))

    part = pd.DataFrame(
        {
            "upf_path_d": upf_path.astype(np.float32),
            "upf_level_d": np.float32(upf_level),
            "upf_level_vs_full249_base": np.float32(upf_level - base_level),
            "upf_level_vs_pf_ancc": np.float32(upf_level - pf_ancc_level),
            "upf_mode_std": np.float32(mode_std),
            "upf_mode_range": np.float32(mode_range),
            "upf_entropy": np.float32(entropy),
            "upf_top_prob": np.float32(mode_probs[0] if len(mode_probs) else 1.0),
            "upf_top2_gap_ft": np.float32(top2_gap),
            "upf_neartie_10_25": np.float32(near_tie),
        },
        index=g.index,
    )
    return part


def build_upf_sidecar(test_df: pd.DataFrame, data_root: Path, base_pred: np.ndarray) -> pd.DataFrame:
    t0 = time.time()
    cluster_gap = float(os.environ.get("ROGII_UPF_CLUSTER_GAP", "6"))
    parts = []
    for pos, (well, g) in enumerate(test_df.groupby(test_df["well"].astype(str), sort=False), 1):
        t_well = time.time()
        part = _well_upf_features(str(well), g, data_root, base_pred, cluster_gap)
        parts.append(part)
        print(
            f"[upf] well_done {pos}/{test_df['well'].nunique()} {well} rows={len(g)} "
            f"sec={time.time() - t_well:.2f} elapsed={time.time() - t0:.2f}",
            flush=True,
        )
    side = pd.concat(parts).sort_index().replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    if len(side) != len(test_df):
        raise RuntimeError(f"UPF sidecar length mismatch: {len(side)} != {len(test_df)}")
    return side


def _fill_series(values: np.ndarray | pd.Series, fallback: float = 85.0) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=np.float64))
        .interpolate(limit_direction="both")
        .bfill()
        .ffill()
        .fillna(float(fallback))
        .to_numpy(np.float64)
    )


def _moving_mean_edge(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if int(window) <= 1 or len(arr) == 0:
        return arr.copy()
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, len(arr) if len(arr) % 2 == 1 else max(1, len(arr) - 1))
    if w <= 1:
        return arr.copy()
    pad = w // 2
    return np.convolve(np.pad(arr, (pad, pad), mode="edge"), np.ones(w, dtype=np.float64) / w, mode="valid")


def _prep_typewell(tw: pd.DataFrame, gr_window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float64)
    gr = _fill_series(pd.to_numeric(tw["GR"], errors="coerce"), 85.0)
    mask = np.isfinite(tvt) & np.isfinite(gr)
    tvt = tvt[mask]
    gr = gr[mask]
    if len(tvt) < 2:
        return np.array([0.0, 1.0], dtype=np.float64), np.array([85.0, 85.0], dtype=np.float64)
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    uniq, idx = np.unique(tvt, return_index=True)
    gr = gr[idx]
    if gr_window > 1:
        gr = _moving_mean_edge(gr, int(gr_window))
    return uniq.astype(np.float64), gr.astype(np.float64)


def _fit_affine(known_tvt: np.ndarray, known_gr: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> tuple[float, float, float]:
    mask = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if int(mask.sum()) < 16:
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
    if max_segments > 0:
        k = min(max_segments, max(1, int(math.ceil(n / max(1, seg_rows)))))
        ends = np.unique(np.linspace(0, n - 1, k + 1, dtype=np.int64)[1:])
    else:
        ends = np.arange(min(seg_rows, n) - 1, n, seg_rows, dtype=np.int64)
        if len(ends) == 0 or ends[-1] != n - 1:
            ends = np.r_[ends, n - 1]
    return ends.astype(np.int64)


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
    if len(resid) > 1:
        dp = np.diff(resid)
        persist = float(np.mean(np.log1p((dp / 0.012) ** 2)))
    else:
        persist = 0.0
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
    sig = max(float(sigma), 1e-6)
    return float(np.nanmean(np.log1p((resid / sig) ** 2)))


def _support_cost(name: str, cand: np.ndarray, paths: dict[str, np.ndarray], families: dict[str, str]) -> float:
    fam = families.get(name, "unknown")
    dists: list[float] = []
    for other in TOP4_CANDIDATES:
        if other == name or other not in paths:
            continue
        if families.get(other, "unknown") == fam:
            continue
        diff = np.asarray(cand, dtype=np.float64) - np.asarray(paths[other], dtype=np.float64)
        dists.append(float(np.nanmedian(np.abs(diff))))
    if not dists:
        return 0.0
    best = min(dists)
    return float(np.log1p((best / 10.0) ** 2))


def _zscore_costs(costs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = costs.copy()
    for col in cols:
        vals = out[col].to_numpy(np.float64)
        med = float(np.nanmedian(vals))
        iqr = float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25))
        scale = iqr if iqr > 1e-9 else float(np.nanstd(vals) + 1e-9)
        out[col + "_z"] = (vals - med) / scale
    return out


def _softmax_neg(scores: np.ndarray, tau: float) -> np.ndarray:
    vals = np.asarray(scores, dtype=np.float64)
    vals = vals - float(np.nanmin(vals))
    z = -vals / max(float(tau), 1e-9)
    z -= float(np.nanmax(z))
    w = np.exp(np.clip(z, -80.0, 0.0))
    return w / max(float(w.sum()), 1e-12)


def semantic_top4_drift(work: pd.DataFrame, data_root: Path, candidates: dict[str, np.ndarray], anchor_name: str) -> tuple[np.ndarray, pd.DataFrame]:
    n = len(work)
    for name in TOP4_CANDIDATES:
        if name not in candidates:
            raise RuntimeError(f"missing top4 candidate {name}")
        if len(candidates[name]) != n:
            raise RuntimeError(f"candidate {name} length mismatch {len(candidates[name])} != {n}")
    families = {
        "sg_prop": "sg_path",
        "upf_sg_modelb": "gbdt_pf_sg",
        "upf_level": "pf",
        "modelb_v2": "gbdt_sgmember_warp",
        "full249": "warp_anchor",
    }
    costs: list[dict[str, object]] = []
    wells = work["well"].astype(str).to_numpy()
    for wid, start, end in _well_slices(wells):
        g = work.iloc[start:end]
        hpath = data_root / "test" / f"{wid}__horizontal_well.csv"
        twpath = data_root / "test" / f"{wid}__typewell.csv"
        hw = pd.read_csv(hpath)
        tw = pd.read_csv(twpath)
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
        local_paths = {name: np.asarray(arr[start:end], dtype=np.float64) for name, arr in candidates.items()}
        for name in TOP4_CANDIDATES:
            cand = local_paths[name]
            costs.append(
                {
                    "well": wid,
                    "candidate": name,
                    "traj_cost": _trajectory_cost(cand, md, dz),
                    "gr_cost": _datum_cost(cand, gr, last_tvt, tw_tvt, tw_gr_cal, sigma),
                    "support_cost": _support_cost(name, cand, local_paths, families),
                }
            )
    cost_df = _zscore_costs(pd.DataFrame(costs), ["traj_cost", "gr_cost", "support_cost"])
    cost_by_well = {str(w): g.copy() for w, g in cost_df.groupby("well", sort=False)}
    anchor = np.asarray(candidates[anchor_name], dtype=np.float64)
    pred = anchor.copy()
    diag_rows: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        scores_df = cost_by_well[wid].copy()
        scores_df["score"] = (
            TOP4_W_TRAJ * scores_df["traj_cost_z"].to_numpy(np.float64)
            + TOP4_W_GR * scores_df["gr_cost_z"].to_numpy(np.float64)
            + TOP4_W_SUPPORT * scores_df["support_cost_z"].to_numpy(np.float64)
        )
        scores_df = scores_df.set_index("candidate").loc[list(TOP4_CANDIDATES)].reset_index()
        scores = scores_df["score"].to_numpy(np.float64)
        weights = _softmax_neg(scores, TOP4_TAU)
        mat = np.vstack([np.asarray(candidates[name][start:end], dtype=np.float64) for name in TOP4_CANDIDATES])
        raw = weights @ mat
        move = raw - anchor[start:end]
        if TOP4_CLIP < 98.0:
            move = np.clip(move, -TOP4_CLIP, TOP4_CLIP)
        pred[start:end] = anchor[start:end] + TOP4_ALPHA * move
        order = np.argsort(scores)
        diag_rows.append(
            {
                "well": wid,
                "top1": TOP4_CANDIDATES[int(order[0])],
                "weights": json.dumps({TOP4_CANDIDATES[i]: float(weights[i]) for i in range(len(TOP4_CANDIDATES))}, sort_keys=True),
                "mean_abs_move": float(np.mean(np.abs(pred[start:end] - anchor[start:end]))),
            }
        )
    return pred.astype(np.float64), pd.DataFrame(diag_rows)


def full249_conservative_gate_drift(
    work: pd.DataFrame,
    data_root: Path,
    candidates: dict[str, np.ndarray],
) -> tuple[np.ndarray, pd.DataFrame]:
    n = len(work)
    for name in TOP4_CANDIDATES:
        if name not in candidates:
            raise RuntimeError(f"missing gate candidate {name}")
        if len(candidates[name]) != n:
            raise RuntimeError(f"candidate {name} length mismatch {len(candidates[name])} != {n}")
    families = {
        "sg_prop": "sg_path",
        "upf_sg_modelb": "gbdt_pf_sg",
        "upf_level": "pf",
        "modelb_v2": "gbdt_sgmember_warp",
        "full249": "warp_anchor",
    }
    costs: list[dict[str, object]] = []
    wells = work["well"].astype(str).to_numpy()
    for wid, start, end in _well_slices(wells):
        g = work.iloc[start:end]
        hpath = data_root / "test" / f"{wid}__horizontal_well.csv"
        twpath = data_root / "test" / f"{wid}__typewell.csv"
        hw = pd.read_csv(hpath)
        tw = pd.read_csv(twpath)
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
        local_paths = {name: np.asarray(arr[start:end], dtype=np.float64) for name, arr in candidates.items()}
        for name in TOP4_CANDIDATES:
            cand = local_paths[name]
            costs.append(
                {
                    "well": wid,
                    "candidate": name,
                    "traj_cost": _trajectory_cost(cand, md, dz),
                    "gr_cost": _datum_cost(cand, gr, last_tvt, tw_tvt, tw_gr_cal, sigma),
                    "support_cost": _support_cost(name, cand, local_paths, families),
                }
            )

    cost_df = _zscore_costs(pd.DataFrame(costs), ["traj_cost", "gr_cost", "support_cost"])
    cost_by_well = {str(w): g.copy() for w, g in cost_df.groupby("well", sort=False)}
    anchor = np.asarray(candidates["full249"], dtype=np.float64)
    pred = anchor.copy()
    diag_rows: list[dict[str, object]] = []
    for wid, start, end in _well_slices(wells):
        scores_df = cost_by_well[wid].copy()
        scores_df["score"] = (
            GATE_W_TRAJ * scores_df["traj_cost_z"].to_numpy(np.float64)
            + GATE_W_GR * scores_df["gr_cost_z"].to_numpy(np.float64)
            + GATE_W_SUPPORT * scores_df["support_cost_z"].to_numpy(np.float64)
        )
        scores_df = scores_df.set_index("candidate").loc[list(TOP4_CANDIDATES)].reset_index()
        ordered = scores_df.sort_values(["score", "candidate"], ascending=[True, True]).reset_index(drop=True)
        full_row = ordered.loc[ordered["candidate"] == "full249"].iloc[0]
        top = ordered.iloc[0]
        second_score = float(ordered.iloc[1]["score"]) if len(ordered) > 1 else float(top["score"])
        chosen = "full249"
        wins = 0
        margin = float(full_row["score"] - top["score"])
        top_gap = float(second_score - top["score"])
        move = np.zeros(end - start, dtype=np.float64)
        if str(top["candidate"]) != "full249":
            wins = int(float(top["traj_cost_z"]) < float(full_row["traj_cost_z"]))
            wins += int(float(top["gr_cost_z"]) < float(full_row["gr_cost_z"]))
            wins += int(float(top["support_cost_z"]) < float(full_row["support_cost_z"]))
            if margin >= GATE_MARGIN and top_gap >= GATE_GAP and wins >= GATE_REQ_WINS:
                chosen = str(top["candidate"])
                raw = np.asarray(candidates[chosen][start:end], dtype=np.float64)
                move = GATE_ALPHA * np.clip(raw - anchor[start:end], -GATE_CAP, GATE_CAP)
                pred[start:end] = anchor[start:end] + move
        diag_rows.append(
            {
                "well": wid,
                "top_candidate": str(top["candidate"]),
                "chosen": chosen,
                "margin_vs_full249": margin,
                "top_gap": top_gap,
                "wins": int(wins),
                "mean_abs_move": float(np.mean(np.abs(move))),
                "max_abs_move": float(np.max(np.abs(move))) if len(move) else 0.0,
                "applied": float(chosen != "full249"),
                "weights": json.dumps(
                    {
                        "w_traj": GATE_W_TRAJ,
                        "w_gr": GATE_W_GR,
                        "w_support": GATE_W_SUPPORT,
                    },
                    sort_keys=True,
                ),
            }
        )
    return pred.astype(np.float64), pd.DataFrame(diag_rows)


def main() -> None:
    step = time.time()
    max_wells = int(os.environ.get("ROGII_MAX_TEST_WELLS", "0"))
    comp_root = find_comp_root()
    if max_wells > 0:
        data_root, keep_wells = make_visible_comp_root(comp_root, max_wells=max_wells)
        step = stamp("data_visible_root", step)
    else:
        data_root = comp_root
        keep_wells = sorted(p.name.split("__horizontal_well.csv")[0] for p in (data_root / "test").glob("*__horizontal_well.csv"))
        print(f"[data-root] full test root={data_root} wells={len(keep_wells)}", flush=True)
        step = stamp("data_root", step)

    asset_root = find_asset_root()
    manifest = json.loads((asset_root / "manifest.json").read_text(encoding="utf-8"))
    features = json.loads((asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    configure_feature_env(manifest)
    model_dir = ensure_model_dir(asset_root)
    upf_asset_root = find_upf_asset_root()
    upf_manifest = json.loads((upf_asset_root / "manifest.json").read_text(encoding="utf-8"))
    final_features = json.loads((upf_asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    upf_features = json.loads((upf_asset_root / "upf_features.json").read_text(encoding="utf-8"))
    if upf_features != UPF_FEATURES:
        raise RuntimeError(f"UPF feature mismatch: asset={upf_features} code={UPF_FEATURES}")
    final_model_dir = ensure_final_model_dir(upf_asset_root)
    sg_asset_root = find_sg_asset_root()
    upf_sg_modelb_asset_root = find_upf_sg_modelb_asset_root()
    warp_asset_root = find_warp_asset_root()
    member_asset_root = find_member_asset_root()
    modelb_asset_root = find_modelb_asset_root()
    upf_sg_modelb_manifest = json.loads((upf_sg_modelb_asset_root / "manifest.json").read_text(encoding="utf-8"))
    upf_sg_modelb_features = json.loads((upf_sg_modelb_asset_root / "feature_columns.json").read_text(encoding="utf-8"))
    upf_sg_modelb_dir = ensure_upf_sg_modelb_dir(upf_sg_modelb_asset_root)
    modelb_manifest = json.loads((modelb_asset_root / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"[asset] root={asset_root} recipe={manifest.get('recipe')} local_cv={manifest.get('local_cv_rmse')} "
        f"features={len(features)} hash={file_hash(features)} model_dir={model_dir}",
        flush=True,
    )
    print(
        f"[asset-final] root={upf_asset_root} recipe={upf_manifest.get('recipe')} cv={upf_manifest.get('cv_rmse')} "
        f"features={len(final_features)} hash={file_hash(final_features)} model_dir={final_model_dir}",
        flush=True,
    )
    print(
        f"[asset-sg] root={sg_asset_root} has_online_lib={(sg_asset_root / 'sg_path_online_lib.py').exists()}",
        flush=True,
    )
    print(
        f"[asset-upf-sg-modelb] root={upf_sg_modelb_asset_root} recipe={upf_sg_modelb_manifest.get('recipe')} "
        f"cv={upf_sg_modelb_manifest.get('local_cv_rmse')} features={len(upf_sg_modelb_features)} "
        f"hash={file_hash(upf_sg_modelb_features)} model_dir={upf_sg_modelb_dir}",
        flush=True,
    )
    print(f"[asset-warp] root={warp_asset_root} weight={WARP_WEIGHT}", flush=True)
    print(
        f"[asset-modelb] root={modelb_asset_root} recipe={modelb_manifest.get('recipe')} "
        f"cv={modelb_manifest.get('local_cv_rmse')} member={member_asset_root}",
        flush=True,
    )
    print(
        "[upf-config] "
        + json.dumps([cfg.__dict__ for cfg in FAMILIES], sort_keys=True)
        + f" cluster_gap={os.environ.get('ROGII_UPF_CLUSTER_GAP', '6')}",
        flush=True,
    )
    step = stamp("asset_load", step)

    public = load_public_source(asset_root)
    public.DATA = data_root
    os.environ["DATA_DIR"] = str(data_root)
    print(f"[data] public.DATA={public.DATA} keep_wells={keep_wells}", flush=True)
    si, dfield = public._build_imputers(T0)
    step = stamp("public_imputers", step)

    test_df = public._build_full(public.DATA / "test", False, si, dfield, T0, "test")
    test_df = test_df.reset_index(drop=True)
    print(
        f"[features] full249 test_df={test_df.shape} wells={test_df['well'].nunique()} "
        f"feature_hash_expected={file_hash(features)}",
        flush=True,
    )
    for col in ["last_tvt", "pf_ancc_d", "cal_proj", "noc_proj"]:
        if col in test_df.columns:
            arr = test_df[col].to_numpy(float)
            print(f"[audit] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    step = stamp("public_full249_feature_build", step)

    base_pred = predict_lgb(model_dir, features, test_df, "public_base")
    step = stamp("public_lgb5_predict", step)

    warp_pred = predict_warp_drift(warp_asset_root, test_df, data_root)
    gate_anchor = ((1.0 - WARP_WEIGHT) * base_pred.astype(np.float64) + WARP_WEIGHT * warp_pred).astype(np.float64)
    print(
        f"[warp35-anchor] weight={WARP_WEIGHT} mean={float(np.mean(gate_anchor)):.6f} "
        f"std={float(np.std(gate_anchor)):.6f} "
        f"mean_abs_vs_full249={float(np.mean(np.abs(gate_anchor - base_pred))):.6f}",
        flush=True,
    )
    step = stamp("warp35_anchor", step)

    modelb_v2_drift = predict_modelb_v2_drift(
        test_df, data_root, base_pred, warp_pred, member_asset_root, modelb_asset_root
    )
    step = stamp("modelb_v2_predict", step)

    upf = build_upf_sidecar(test_df, data_root, base_pred)
    for col in UPF_FEATURES:
        arr = upf[col].to_numpy(float)
        print(f"[upf-audit] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    step = stamp("online_upf_level10", step)

    work = test_df.copy()
    for col in UPF_FEATURES:
        work[col] = upf[col].to_numpy(np.float32)
    missing_final = [c for c in final_features if c not in work.columns]
    if missing_final:
        raise RuntimeError(f"missing final model features: {missing_final[:30]}")

    final_drift = predict_lgb(final_model_dir, final_features, work, "full249_upf")
    step = stamp("final_lgb5_predict", step)

    work["full249_upf_base_d"] = final_drift.astype(np.float32)
    # Re-bind Scheme2 UPF-sg lib after ModelB member modules polluted sys.modules.
    for mod in ("live_v2_candidate_generator", "sg_path_online_lib", "member_path_online_lib"):
        if mod in sys.modules:
            del sys.modules[mod]
    configure_sg_modules(sg_asset_root)
    from sg_path_online_lib import build_sg_path_features

    sg = build_sg_path_features(work, data_root, sg_asset_root, base_source="full249_upf_base_d")
    work = pd.concat([work.reset_index(drop=True), sg.reset_index(drop=True)], axis=1)
    for col in ["sg_base_d", "sg_prop_d", "sg_abs_move_d", "sg_candidate_disagree_std", "sg_candidate_disagree_range"]:
        arr = pd.to_numeric(work[col], errors="coerce").to_numpy(float)
        print(f"[sg-audit-main] {col}: mean={np.nanmean(arr):.6f} std={np.nanstd(arr):.6f}", flush=True)
    if float(pd.to_numeric(work["sg_abs_move_d"], errors="coerce").fillna(0.0).mean()) <= 1e-6:
        raise RuntimeError("sg_path proposal is degenerate; refusing semantic top4 submission")
    step = stamp("sg_path_upf_anchor", step)

    upf_sg_modelb_drift = predict_lgb(upf_sg_modelb_dir, upf_sg_modelb_features, work, "upf_sg_modelb")
    step = stamp("upf_sg_modelb_lgb5_predict", step)

    candidates = {
        "sg_prop": pd.to_numeric(work["sg_prop_d"], errors="coerce").fillna(0.0).to_numpy(np.float64),
        "upf_sg_modelb": upf_sg_modelb_drift.astype(np.float64),
        "upf_level": final_drift.astype(np.float64),
        "modelb_v2": modelb_v2_drift,
        # EXP2: key stays 'full249'; value is warp35 anchor.
        "full249": gate_anchor,
    }
    semantic_drift, semantic_diag = full249_conservative_gate_drift(work, data_root, candidates)
    diag_path = OUT_DIR / "full249_gate_diag.csv"
    semantic_diag.to_csv(diag_path, index=False)
    print(
        f"[exp2-scheme2-warp35-modelb] mode={TOP4_ANCHOR_MODE} candidates={TOP4_CANDIDATES} "
        f"alpha={GATE_ALPHA} cap={GATE_CAP} margin={GATE_MARGIN} gap={GATE_GAP} reqwins={GATE_REQ_WINS} "
        f"weights=({GATE_W_TRAJ},{GATE_W_GR},{GATE_W_SUPPORT}) "
        f"mean_abs_vs_anchor={float(np.mean(np.abs(semantic_drift - candidates['full249']))):.6f} "
        f"applied={int(semantic_diag['applied'].sum())}/{len(semantic_diag)} "
        f"diag={diag_path}",
        flush=True,
    )
    for name, arr in candidates.items():
        print(
            f"[candidate] {name}: mean={float(np.nanmean(arr)):.6f} std={float(np.nanstd(arr)):.6f} "
            f"mean_abs_vs_gate={float(np.nanmean(np.abs(arr - semantic_drift))):.6f}",
            flush=True,
        )
    step = stamp("full249_conservative_gate", step)

    tvt = work["last_tvt"].to_numpy(np.float64) + semantic_drift
    out_df = pd.DataFrame({"id": work["id"].to_numpy(), "tvt": tvt})
    sample = pd.read_csv(public.DATA / "sample_submission.csv")
    sub = sample[["id"]].merge(out_df, on="id", how="left")
    n_missing = int(sub["tvt"].isna().sum())
    perwell_std = float(pd.DataFrame({"well": work["well"], "tvt": tvt}).groupby("well")["tvt"].std().median())
    print(
        f"[sanity] rows={len(sub)} missing={n_missing} pred_mean={float(np.nanmean(tvt)):.6f} "
        f"pred_std={float(np.nanstd(tvt)):.6f} perwell_std_med={perwell_std:.6f}",
        flush=True,
    )
    if n_missing:
        raise RuntimeError(f"submission has {n_missing} missing predictions")
    if not np.isfinite(sub["tvt"].to_numpy(float)).all():
        raise RuntimeError("submission contains non-finite predictions")
    if perwell_std <= 0.1:
        raise RuntimeError(f"degenerate per-well std: {perwell_std}")
    out_path = OUT_DIR / "submission.csv"
    sub.to_csv(out_path, index=False)

    summary = {
        "rows": int(len(work)),
        "wells": int(work["well"].nunique()),
        "keep_wells": keep_wells,
        "elapsed_sec": float(time.time() - T0),
        "base_features": int(len(features)),
        "base_feature_hash": file_hash(features),
        "final_features": int(len(final_features)),
        "final_feature_hash": file_hash(final_features),
        "final_cv": upf_manifest.get("cv_rmse"),
        "semantic_local_cv_rmse": 7.082734,
        "keep": KEEP,
        "semantic_recipe": "EXP2 strict Scheme2 + full249_warp + ModelB-f2 keep60",
        "semantic_private_safe": (
            "Online uses only official test horizontal/typewell visible columns, hidden GR, "
            "known TVT_input heel calibration, pretrained OOF-trained model assets, and no hidden target."
        ),
        "semantic_params": {
            "anchor_mode": TOP4_ANCHOR_MODE,
            "sg_base_source": "full249_upf_base_d",
            "posterior_anchor": "full249_key_warp35_value",
            "warp_weight": WARP_WEIGHT,
            "candidates": list(TOP4_CANDIDATES),
            "alpha": GATE_ALPHA,
            "cap": GATE_CAP,
            "margin": GATE_MARGIN,
            "gap": GATE_GAP,
            "reqwins": GATE_REQ_WINS,
            "w_traj": GATE_W_TRAJ,
            "w_gr": GATE_W_GR,
            "w_support": GATE_W_SUPPORT,
        },
        "upf_features": UPF_FEATURES,
        "upf_config": [cfg.__dict__ for cfg in FAMILIES],
        "sg_asset_root": str(sg_asset_root),
        "upf_sg_modelb_asset_root": str(upf_sg_modelb_asset_root),
        "warp_asset_root": str(warp_asset_root),
        "member_asset_root": str(member_asset_root),
        "modelb_asset_root": str(modelb_asset_root),
        "output": str(out_path),
    }
    summary_path = OUT_DIR / "submission_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[done] wrote {out_path} rows={len(sub)}", flush=True)
    print(f"[done] summary {summary_path}", flush=True)
    print(f"[timing] total={time.time() - T0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
