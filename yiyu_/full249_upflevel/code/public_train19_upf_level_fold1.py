#!/usr/bin/env python3
"""Fold-1 experiment: compressed U-space PF level posterior features.

This is intentionally a feature-sidecar experiment on top of the deploy-safe
public train19/full249 feature table.  The PF uses only per-well visible prefix
TVT_input, hidden GR, MD/Z, and the same well's typewell GR.  It does not use a
train-space structural cloud, so the generated columns are test-time safe.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from public_train19_lgb5fold_repro import lgb_params, diagnose_level_shape, rmse
from public_train19_trend_reliability_experiment import train_profile


ROOT = Path("/root/rogii")
ART_ROOT = ROOT / "cv/artifacts/public_train19_lgb5fold_20260709"
DEFAULT_XY = ART_ROOT / "full_train19_cache/Xy.parquet"
DEFAULT_FEATURES = ART_ROOT / "full_train19_cache/features.json"
DEFAULT_FULL249_OOF = ART_ROOT / "full_lgb5fold/oof.npy"
DATA_ROOT = ROOT / "datasets/rogii-wellbore-geology-prediction"
OUT_ROOT = ART_ROOT / "upf_level_fold1_v1"
PF_CACHE_ROOT = ROOT / "cv/artifacts/pf_motion_prior"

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
    FamilyConfig("struct", 1.0 / 6.0, 3.0, 300, 1.00, 0.50),
    FamilyConfig("softobs", 1.0 / 6.0, 3.0, 300, 0.55, 0.35),
    FamilyConfig("rate075", 1.0 / 3.0, 8.0, 120, 0.60, 0.35, rate_noise_scale=0.75, resample_rate_noise_scale=0.75),
    FamilyConfig(
        "starttight",
        1.0 / 3.0,
        8.0,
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

CACHED_PF_SOURCES = (
    # name, path, prediction column, family prior
    (
        "struct",
        PF_CACHE_ROOT / "predictions_full_struct_hybrid_revert_s16_p120.pkl",
        "pf_scale_3",
        1.0 / 6.0,
    ),
    (
        "softobs",
        PF_CACHE_ROOT / "predictions_full_struct_hybrid_softobs055_revert_s32_p300.pkl",
        "pf_scale_3",
        1.0 / 6.0,
    ),
    (
        "rate075",
        PF_CACHE_ROOT / "predictions_full_struct_hybrid_softobs060_rate075_revert_s16_p120.pkl",
        "pf_scale_8",
        1.0 / 3.0,
    ),
    (
        "starttight",
        PF_CACHE_ROOT / "predictions_full_struct_hybrid_softobs060_rate075_starttight_revert_s16_p120.pkl",
        "pf_scale_8",
        1.0 / 3.0,
    ),
)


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


def _run_pf_seed(
    hw: pd.DataFrame,
    tw: pd.DataFrame,
    rate_mu: float,
    cfg: FamilyConfig,
    seed: int,
) -> tuple[np.ndarray, float]:
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].to_numpy(np.float64)
    tw_gr = tw_s["GR"].astype(float).interpolate(limit_direction="both").fillna(tw_s["GR"].mean()).to_numpy(np.float64)
    known = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return np.empty(0, dtype=np.float32), 0.0
    last = known.iloc[-1]
    last_tvt = float(last["TVT_input"])
    last_z = float(last["Z"])
    prev_md = float(last["MD"])
    tw_at_k = np.interp(known["TVT_input"].to_numpy(np.float64), tw_tvt, tw_gr)
    gr_known = known["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    gs = float(np.clip(np.nanstd(gr_known - tw_at_k), 10.0, 60.0))
    if not np.isfinite(gs) or gs <= 0:
        gs = 30.0

    rng = np.random.default_rng(int(seed))
    n = int(cfg.n_particles)
    pos = last_tvt + last_z + 2.0 * cfg.init_pos_noise_scale * rng.standard_normal(n)
    rate = float(rate_mu) + 0.01 * cfg.init_rate_noise_scale * rng.standard_normal(n)
    weights = np.ones(n, dtype=np.float64) / n
    gr_all = hw["GR"].astype(float).interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    out = np.empty(len(ev), dtype=np.float32)
    log_lik = 0.0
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
        rate_n = STRUCT_MOM * rate + (1.0 - STRUCT_MOM) * float(rate_mu)
        rate_n = rate_n + STRUCT_VN * local_rate_scale * rng.standard_normal(n)
        pos_n = pos + rate_n * dm_step + STRUCT_PN * rng.standard_normal(n)
        tvt_p = np.clip(pos_n - z_i, tw_tvt[0] - 100.0, tw_tvt[-1] + 100.0)
        pos_n = tvt_p + z_i

        expected_gr = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_i - expected_gr) / gs
        lk = np.exp(-0.5 * cfg.obs_power * np.minimum(d * d, 80.0))
        lk = np.maximum(lk, 1e-30)
        avg_lk = float((weights * lk).sum())
        log_lik += math.log(max(avg_lk, 1e-30))
        weights_n = weights * lk
        sw = float(weights_n.sum())
        weights_n = weights_n / sw if sw > 0 else np.ones(n, dtype=np.float64) / n
        n_eff = 1.0 / float((weights_n * weights_n).sum())
        if n_eff < cfg.resamp_frac * n:
            cum = np.cumsum(weights_n)
            u0 = rng.uniform(0, 1.0 / n)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(n) / n), 0, n - 1)
            pos = pos_n[idx] + STRUCT_RP * rng.standard_normal(n)
            rate = rate_n[idx] + STRUCT_RR * cfg.resample_rate_noise_scale * rng.standard_normal(n)
            weights = np.ones(n, dtype=np.float64) / n
        else:
            pos = pos_n
            rate = rate_n
            weights = weights_n
        out[step_i] = float(np.dot(weights, pos - z_i))
        prev_md = md_i
    return out, float(log_lik)


def _run_pf_family_bank(
    hw: pd.DataFrame,
    tw: pd.DataFrame,
    rates: np.ndarray,
    cfg: FamilyConfig,
    n_seeds: int,
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run all seeds for one PF family in one vectorized bank.

    Returns absolute TVT paths with shape [n_seeds, n_eval] and one log-lik per
    seed.  Resampling remains per-seed because each seed owns an independent
    posterior distribution.
    """
    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].to_numpy(np.float64)
    tw_gr = tw_s["GR"].astype(float).interpolate(limit_direction="both").fillna(tw_s["GR"].mean()).to_numpy(np.float64)
    known = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    s_count = int(n_seeds)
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
    full249_oof: np.ndarray,
    n_seeds: int,
    cluster_gap: float,
) -> pd.DataFrame:
    hw = pd.read_csv(data_root / "train" / f"{well}__horizontal_well.csv")
    tw = pd.read_csv(data_root / "train" / f"{well}__typewell.csv")
    ev = hw[hw["TVT_input"].isna()]
    out_index = g.index.to_numpy()
    if len(ev) != len(g):
        raise RuntimeError(f"{well}: event rows mismatch hw={len(ev)} feature_table={len(g)}")
    known = hw[hw["TVT_input"].notna()]
    last_tvt = float(known["TVT_input"].iloc[-1]) if len(known) else float(g["last_tvt"].iloc[0])
    rates = _rate_bank(hw)
    well_seed_base = zlib.crc32(str(well).encode("utf-8")) & 0xFFFFFFFF

    all_paths: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    for cfg in FAMILIES:
        path_abs, fam_liks = _run_pf_family_bank(hw, tw, rates, cfg, int(n_seeds), well_seed_base)
        paths = (path_abs.astype(np.float32) - np.float32(last_tvt)).astype(np.float32)
        seed_w = _softmax_lik(np.asarray(fam_liks, dtype=np.float64), cfg.tau)
        all_paths.append(paths)
        all_weights.append((cfg.prior * seed_w).astype(np.float64))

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

    base_level = float(np.mean(full249_oof[out_index]))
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


def _weighted_cached_mode_features(
    source_paths: np.ndarray,
    source_weights: np.ndarray,
    full249_oof: np.ndarray,
    df: pd.DataFrame,
    cluster_gap: float,
) -> pd.DataFrame:
    source_paths = np.asarray(source_paths, dtype=np.float32)
    source_weights = np.asarray(source_weights, dtype=np.float64)
    source_weights = source_weights / float(source_weights.sum())
    n_rows = len(df)
    dense_pos = pd.Series(np.arange(n_rows, dtype=np.int64), index=df.index)
    side = pd.DataFrame(index=df.index)
    upf_path = (source_weights[:, None] * source_paths.astype(np.float64)).sum(axis=0).astype(np.float32)
    for col in UPF_FEATURES:
        side[col] = np.zeros(n_rows, dtype=np.float32)
    side["upf_path_d"] = upf_path

    for _, g in df.groupby(df["well"].astype(str), sort=False):
        pos = g.index.to_numpy()
        # df keeps original full-table indices in smoke mode.  The source arrays
        # are dense in the current table order, so map index labels to positions.
        loc = dense_pos.loc[g.index].to_numpy(np.int64)
        paths_w = source_paths[:, loc].astype(np.float64)
        levels = paths_w.mean(axis=1)
        upf_level = float(np.sum(source_weights * levels))
        mode_levels, mode_probs = _cluster_modes(levels, source_weights, float(cluster_gap))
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
        entropy = 0.0 if len(mode_probs) <= 1 else float(
            -np.sum(mode_probs * np.log(np.maximum(mode_probs, 1e-12))) / math.log(len(mode_probs))
        )
        csum = np.cumsum(mode_probs)
        keep = (mode_probs > 0.03) | (csum <= 0.95)
        if len(keep):
            keep[0] = True
        kept_levels = mode_levels[keep] if np.any(keep) else mode_levels[:1]
        mode_range = float(np.max(kept_levels) - np.min(kept_levels)) if len(kept_levels) else 0.0
        base_level = float(np.mean(full249_oof[pos]))
        pf_ancc_level = float(np.mean(g["pf_ancc_d"].to_numpy(np.float64)))
        side.iloc[loc, side.columns.get_loc("upf_level_d")] = np.float32(upf_level)
        side.iloc[loc, side.columns.get_loc("upf_level_vs_full249_base")] = np.float32(upf_level - base_level)
        side.iloc[loc, side.columns.get_loc("upf_level_vs_pf_ancc")] = np.float32(upf_level - pf_ancc_level)
        side.iloc[loc, side.columns.get_loc("upf_mode_std")] = np.float32(mode_std)
        side.iloc[loc, side.columns.get_loc("upf_mode_range")] = np.float32(mode_range)
        side.iloc[loc, side.columns.get_loc("upf_entropy")] = np.float32(entropy)
        side.iloc[loc, side.columns.get_loc("upf_top_prob")] = np.float32(mode_probs[0] if len(mode_probs) else 1.0)
        side.iloc[loc, side.columns.get_loc("upf_top2_gap_ft")] = np.float32(top2_gap)
        side.iloc[loc, side.columns.get_loc("upf_neartie_10_25")] = np.float32(near_tie)
    return side.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)


def build_or_load_cached_sidecar(args: argparse.Namespace, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    sidecar = Path(args.sidecar)
    feat_path = sidecar.with_suffix(".features.json")
    if sidecar.exists() and feat_path.exists() and not bool(args.force_rebuild_sidecar):
        feats = json.loads(feat_path.read_text(encoding="utf-8"))
        side = pd.read_parquet(sidecar)
        print(f"loaded cached-UPF level sidecar {side.shape} from {sidecar}", flush=True)
        return side, feats

    full249_oof = np.load(args.full249_oof).astype(np.float32)
    if len(full249_oof) < int(df.index.max()) + 1:
        raise RuntimeError(f"full249 OOF length {len(full249_oof)} cannot index max df index {int(df.index.max())}")
    source_arrays: list[np.ndarray] = []
    source_weights: list[float] = []
    t0 = time.time()
    for name, path, pred_col, prior in CACHED_PF_SOURCES:
        if not Path(path).exists():
            raise FileNotFoundError(path)
        with open(path, "rb") as fh:
            src = pickle.load(fh)
        if not isinstance(src, pd.DataFrame):
            raise TypeError(f"{path} expected DataFrame, got {type(src)}")
        need_idx = df.index.to_numpy()
        part = src.iloc[need_idx]
        if len(part) != len(df):
            raise RuntimeError(f"{name}: source rows {len(part)} != df rows {len(df)}")
        if not np.array_equal(part["well"].astype(str).to_numpy(), df["well"].astype(str).to_numpy()):
            raise RuntimeError(f"{name}: cached PF source order does not match full249 table")
        arr = part[pred_col].to_numpy(np.float32)
        source_arrays.append(arr)
        source_weights.append(float(prior))
        print(
            f"  cached source {name:10s} col={pred_col:10s} prior={prior:.4f} "
            f"mean={float(np.mean(arr)):.4f} std={float(np.std(arr)):.4f}",
            flush=True,
        )
    source_paths = np.vstack(source_arrays).astype(np.float32)
    side = _weighted_cached_mode_features(
        source_paths=source_paths,
        source_weights=np.asarray(source_weights, dtype=np.float64),
        full249_oof=full249_oof,
        df=df,
        cluster_gap=float(args.cluster_gap),
    )
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    side.to_parquet(sidecar, index=False)
    feat_path.write_text(json.dumps(UPF_FEATURES, indent=2) + "\n", encoding="utf-8")
    stats = {
        "rows": int(len(side)),
        "features": UPF_FEATURES,
        "source_mode": "cached",
        "cluster_gap": float(args.cluster_gap),
        "sources": [
            {"name": name, "path": str(path), "pred_col": pred_col, "prior": float(prior)}
            for name, path, pred_col, prior in CACHED_PF_SOURCES
        ],
        "elapsed_sec": float(time.time() - t0),
        "means": {c: float(side[c].mean()) for c in UPF_FEATURES},
        "stds": {c: float(side[c].std()) for c in UPF_FEATURES},
    }
    sidecar.with_suffix(".summary.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved cached-UPF level sidecar {side.shape} to {sidecar} elapsed={time.time()-t0:.1f}s", flush=True)
    return side, UPF_FEATURES


def build_or_load_sidecar(args: argparse.Namespace, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if str(args.source_mode) == "cached":
        return build_or_load_cached_sidecar(args, df)

    sidecar = Path(args.sidecar)
    feat_path = sidecar.with_suffix(".features.json")
    if sidecar.exists() and feat_path.exists() and not bool(args.force_rebuild_sidecar):
        feats = json.loads(feat_path.read_text(encoding="utf-8"))
        side = pd.read_parquet(sidecar)
        print(f"loaded UPF level sidecar {side.shape} from {sidecar}", flush=True)
        return side, feats

    full249_oof = np.load(args.full249_oof).astype(np.float32)
    if int(args.max_wells) <= 0 and len(full249_oof) != len(df):
        raise RuntimeError(f"full249 OOF length mismatch: {len(full249_oof)} != {len(df)}")
    t0 = time.time()
    grouped = list(df.groupby(df["well"].astype(str), sort=False))
    if int(args.max_wells) > 0:
        grouped = grouped[: int(args.max_wells)]
        keep_idx = np.concatenate([g.index.to_numpy() for _, g in grouped])
        df = df.loc[keep_idx].copy()
        print(f"SMOKE max_wells={args.max_wells} rows={len(df)}", flush=True)

    def _one(pos: int, well: str, g: pd.DataFrame) -> pd.DataFrame:
        if pos == 1 or pos % int(args.progress_every) == 0 or pos == len(grouped):
            print(f"  UPF level well {pos}/{len(grouped)} {well} rows={len(g)} elapsed={time.time()-t0:.1f}s", flush=True)
        return _well_upf_features(str(well), g, Path(args.data_root), full249_oof, int(args.n_seeds), float(args.cluster_gap))

    parts = Parallel(n_jobs=int(args.n_jobs), prefer="processes")(
        delayed(_one)(i, well, g) for i, (well, g) in enumerate(grouped, 1)
    )
    side = pd.concat(parts).sort_index().replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    if int(args.max_wells) <= 0 and len(side) != len(df):
        raise RuntimeError(f"UPF sidecar length mismatch: {len(side)} != {len(df)}")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    side.to_parquet(sidecar, index=False)
    feat_path.write_text(json.dumps(UPF_FEATURES, indent=2) + "\n", encoding="utf-8")
    stats = {
        "rows": int(len(side)),
        "features": UPF_FEATURES,
        "n_seeds": int(args.n_seeds),
        "cluster_gap": float(args.cluster_gap),
        "elapsed_sec": float(time.time() - t0),
        "means": {c: float(side[c].mean()) for c in UPF_FEATURES},
        "stds": {c: float(side[c].std()) for c in UPF_FEATURES},
    }
    sidecar.with_suffix(".summary.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"saved UPF level sidecar {side.shape} to {sidecar} elapsed={time.time()-t0:.1f}s", flush=True)
    return side, UPF_FEATURES


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xy", type=Path, default=DEFAULT_XY)
    ap.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--full249-oof", type=Path, default=DEFAULT_FULL249_OOF)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--sidecar", type=Path, default=OUT_ROOT / "upf_level_features.parquet")
    ap.add_argument("--force-rebuild-sidecar", action="store_true")
    ap.add_argument("--source-mode", choices=["cached", "seedbank"], default="cached")
    ap.add_argument("--profiles", default="baseline_all,all_plus_upf_level10")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--n-seeds", type=int, default=16)
    ap.add_argument("--cluster-gap", type=float, default=8.0)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--progress-every", type=int, default=25)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=1600)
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
    ap.add_argument("--max-train-wells", type=int, default=0)
    ap.add_argument("--max-val-wells", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"run_{stamp}_fold{int(args.fold)}_s{int(args.n_seeds)}_gap{float(args.cluster_gap):g}"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_features = json.loads(Path(args.features).read_text(encoding="utf-8"))
    cols = sorted(set(["well", "id", "target", "last_tvt", "pf_ancc_d"] + base_features))
    df = pd.read_parquet(args.xy, columns=cols)
    if int(args.max_wells) > 0:
        keep_wells = list(dict.fromkeys(df["well"].astype(str).tolist()))[: int(args.max_wells)]
        # Keep original row indices until the UPF sidecar is built; the full249
        # OOF baseline is a full-table array indexed by those original rows.
        df = df[df["well"].astype(str).isin(keep_wells)].copy()
        # Do not reuse full-data sidecars in smoke mode.
        if args.sidecar == OUT_ROOT / "upf_level_features.parquet":
            args.sidecar = out_dir / "upf_level_features_smoke.parquet"
    elif str(args.source_mode) == "cached" and args.sidecar == OUT_ROOT / "upf_level_features.parquet":
        args.sidecar = OUT_ROOT / "upf_level_cached_features.parquet"

    side, upf_features = build_or_load_sidecar(args, df)
    if len(side) != len(df):
        raise RuntimeError(f"sidecar rows {len(side)} != Xy rows {len(df)}")
    work = pd.concat([df.reset_index(drop=True), side.reset_index(drop=True)], axis=1)
    profile_map = {
        "baseline_all": base_features,
        "all_plus_upf_level10": base_features + upf_features,
    }
    rows = []
    for profile in [p.strip() for p in str(args.profiles).split(",") if p.strip()]:
        feats = profile_map[profile]
        print(f"\n=== train profile={profile} n_features={len(feats)} ===", flush=True)
        rows.append(train_profile(work, feats, args, profile, out_dir))
    summary = pd.concat(rows, ignore_index=True).sort_values("rmse")
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "upf_features.json").write_text(json.dumps(upf_features, indent=2) + "\n", encoding="utf-8")
    (out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "base_features": len(base_features),
                "upf_features": upf_features,
                "family_configs": [cfg.__dict__ for cfg in FAMILIES],
                "source_mode": str(args.source_mode),
                "cached_sources": [
                    {"name": name, "path": str(path), "pred_col": pred_col, "prior": float(prior)}
                    for name, path, pred_col, prior in CACHED_PF_SOURCES
                ],
                "note": "Compressed U-space PF level posterior features; cached mode uses deploy-safe aggregate PF family paths.",
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n=== summary sorted ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
