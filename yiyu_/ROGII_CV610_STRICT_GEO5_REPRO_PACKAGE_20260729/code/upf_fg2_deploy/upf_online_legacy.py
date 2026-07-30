#!/usr/bin/env python3
"""Kaggle submission for full249 + online UPF-level LGB 5fold.

This submission:

1. online-generates the public train19/full249 features on the real test set,
2. predicts the public full249 LGB base drift used by one UPF feature,
3. online-generates four U-space PF families and compresses them into 10 UPF
   level features,
4. loads the full249+UPF 5fold LGB models and writes submission.csv.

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
SOURCE_NAME = "public_xgb_train19_source.py"
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent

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
    tvt = work["last_tvt"].to_numpy(np.float64) + final_drift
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
        "upf_features": UPF_FEATURES,
        "upf_config": [cfg.__dict__ for cfg in FAMILIES],
        "output": str(out_path),
    }
    summary_path = OUT_DIR / "submission_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[done] wrote {out_path} rows={len(sub)}", flush=True)
    print(f"[done] summary {summary_path}", flush=True)
    print(f"[timing] total={time.time() - T0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
