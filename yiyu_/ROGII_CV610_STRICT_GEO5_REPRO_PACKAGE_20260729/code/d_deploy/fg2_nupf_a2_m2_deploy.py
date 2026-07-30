from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import a2_deploy as base_deploy
import upf_torch_deploy


FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
MARKER_FEATURES = [f"tm_tau_{name}_d" for name in FORMATIONS] + [
    f"tm_thick_{FORMATIONS[k]}_{FORMATIONS[k + 1]}" for k in range(5)
]
GAP_FEATURES = [f"tm_surface_gap_{name}" for name in FORMATIONS]
GAP_STATS = ["tm_surface_gap_mean", "tm_surface_gap_std", "tm_surface_gap_range", "tm_surface_gap_maxabs"]
THICK_RESID = [f"tm_surface_thick_resid_{FORMATIONS[k]}_{FORMATIONS[k + 1]}" for k in range(5)]
CONSISTENCY_FEATURES = GAP_FEATURES + GAP_STATS + THICK_RESID
FG2_FEATURES = MARKER_FEATURES + CONSISTENCY_FEATURES
UPF_FEATURES = [
    "upf_path_d", "upf_level_d", "upf_level_vs_full249_base",
    "upf_level_vs_pf_ancc", "upf_mode_std", "upf_mode_range",
    "upf_entropy", "upf_top_prob", "upf_top2_gap_ft", "upf_neartie_10_25",
]
M2_FEATURES = [
    "m2_path_d",
    "m2_minus_full249", "abs_m2_minus_full249",
    "m2_minus_warp", "abs_m2_minus_warp",
    "m2_minus_hmm", "abs_m2_minus_hmm",
    "m2_minus_stride", "abs_m2_minus_stride",
    "m2_minus_upf_path", "abs_m2_minus_upf_path",
    "m2_minus_cons_whs_mean", "abs_m2_minus_cons_whs_mean",
    "m2_minus_cons_all_mean", "abs_m2_minus_cons_all_mean",
    "blend035_full249_m2", "blend035_minus_full249",
    "blend035_minus_cons_whs_mean", "src_stack_m2_std", "src_stack_m2_range",
]


def build_m2_block(a2_side: np.ndarray, a2_features: list[str],
                   upf_side: pd.DataFrame, m2_path: np.ndarray) -> np.ndarray:
    a2 = {name: a2_side[:, i].astype(np.float32, copy=False)
          for i, name in enumerate(a2_features)}
    m2 = np.asarray(m2_path, dtype=np.float32)
    sources = {
        "full249": a2["path_full249_d"],
        "warp": a2["path_warp_d"],
        "hmm": a2["path_hmm_d"],
        "stride": a2["path_stride_d"],
        "upf_path": upf_side["upf_path_d"].to_numpy(np.float32),
        "cons_whs_mean": a2["cons_whs_mean"],
        "cons_all_mean": a2["cons_all_mean"],
    }
    values: dict[str, np.ndarray] = {"m2_path_d": m2}
    for short, source in sources.items():
        delta = m2 - source
        values[f"m2_minus_{short}"] = delta
        values[f"abs_m2_minus_{short}"] = np.abs(delta)
    blend = 0.65 * sources["full249"] + 0.35 * m2
    values["blend035_full249_m2"] = blend
    values["blend035_minus_full249"] = blend - sources["full249"]
    values["blend035_minus_cons_whs_mean"] = blend - sources["cons_whs_mean"]
    stack = np.column_stack([
        sources["full249"], sources["warp"], sources["hmm"], sources["stride"], m2
    ])
    values["src_stack_m2_std"] = np.std(stack, axis=1)
    values["src_stack_m2_range"] = np.max(stack, axis=1) - np.min(stack, axis=1)
    if list(values) != M2_FEATURES:
        raise RuntimeError("M2 feature order drifted")
    block = np.column_stack([values[name] for name in M2_FEATURES]).astype(np.float32)
    if block.shape != (len(m2), 20) or not np.isfinite(block).all():
        raise RuntimeError("M2 block shape/finite failure")
    return block


def _first_missing(values: np.ndarray) -> int:
    idx = np.flatnonzero(~np.isfinite(values))
    if not len(idx) or idx[0] <= 0:
        raise ValueError("invalid hidden tail")
    return int(idx[0])


def _typewell_features(tw: pd.DataFrame, ps_x: float, ps_y: float) -> np.ndarray:
    tw = tw.sort_values("TVT").reset_index(drop=True)
    tvt = tw["TVT"].to_numpy(float)
    gr = pd.Series(tw["GR"].to_numpy(float)).interpolate(limit_direction="both")
    g = gr.to_numpy(float)
    span = max(float(tvt[-1] - tvt[0]), 1.0)
    cols = [tvt, tvt - tvt[0], tvt[-1] - tvt, (tvt - tvt[0]) / span, g,
            np.full(len(tvt), ps_x), np.full(len(tvt), ps_y), np.full(len(tvt), span),
            np.full(len(tvt), np.nanmean(g)), np.full(len(tvt), np.nanstd(g))]
    for window in (5, 11, 21, 51, 101):
        roll = gr.rolling(window, center=True, min_periods=1)
        cols.extend([roll.mean().to_numpy(), roll.std().fillna(0).to_numpy()])
    for lag in (1, 5, 15, 30):
        cols.append(gr.diff(lag).fillna(0).to_numpy())
        cols.append((gr.shift(-lag) - gr.shift(lag)).fillna(0).to_numpy())
    return np.column_stack(cols).astype(np.float32)


def _viterbi_ordered(prob: np.ndarray, advance_penalty: float = 0.35) -> np.ndarray:
    n, states = prob.shape
    emit = np.log(np.maximum(np.minimum(prob, 1.0), 1e-8))
    dp = np.full((n, states), -np.inf, np.float64)
    back = np.zeros((n, states), np.int8)
    dp[0] = emit[0] - 0.8 * np.arange(states)
    for i in range(1, n):
        for j in range(states):
            stay = dp[i - 1, j]
            advance = -np.inf if j == 0 else dp[i - 1, j - 1] - advance_penalty
            if advance > stay:
                dp[i, j] = emit[i, j] + advance
                back[i, j] = 1
            else:
                dp[i, j] = emit[i, j] + stay
    state = int(np.argmax(dp[-1] - 0.25 * (states - 1 - np.arange(states))))
    path = np.empty(n, np.int8)
    for i in range(n - 1, -1, -1):
        path[i] = state
        if i and back[i, state]:
            state -= 1
    return path


def _decode_markers(tw: pd.DataFrame, prob: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    tvt = tw["TVT"].to_numpy(float)
    states = _viterbi_ordered(prob)
    tau = np.full(6, np.nan)
    for k in range(1, 7):
        idx = np.flatnonzero(states == k)
        if len(idx):
            tau[k - 1] = tvt[idx[0]]
    missing = ~np.isfinite(tau)
    tau[missing] = fallback[missing]
    tau = np.clip(tau, tvt[0] - 250.0, tvt[-1] + 250.0)
    for k in range(1, 6):
        tau[k] = max(tau[k], tau[k - 1] + 5.0)
    return tau


class SurfaceModel:
    def __init__(self, path: Path):
        data = np.load(path)
        self.xy = data["xy"].astype(np.float64)
        self.formations = data["formations"].astype(np.float64)
        self.scale = data["scale"].astype(np.float64)
        self.k = int(data["k"][0])
        self.tree = cKDTree(self.xy / self.scale)

    def predict(self, qxy: np.ndarray) -> np.ndarray:
        qxy = np.atleast_2d(qxy).astype(float)
        neighbor_count = min(self.k + 5, len(self.xy))
        dist, idx = self.tree.query(qxy / self.scale, k=neighbor_count, workers=-1)
        dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
        order = np.argpartition(dist, min(self.k - 1, neighbor_count - 1), axis=1)[:, :self.k]
        d = np.take_along_axis(dist, order, axis=1)
        ii = np.take_along_axis(idx, order, axis=1)
        weight = 1.0 / (d + 1e-3)
        xn, yn, fn = self.xy[ii, 0], self.xy[ii, 1], self.formations[ii]
        a = np.zeros((len(qxy), 3, 3), float)
        a[:, 0, 0] = (weight * xn * xn).sum(1)
        a[:, 0, 1] = a[:, 1, 0] = (weight * xn * yn).sum(1)
        a[:, 0, 2] = a[:, 2, 0] = (weight * xn).sum(1)
        a[:, 1, 1] = (weight * yn * yn).sum(1)
        a[:, 1, 2] = a[:, 2, 1] = (weight * yn).sum(1)
        a[:, 2, 2] = weight.sum(1)
        a += np.eye(3)[None] * 1e-9
        rhs = np.stack([(weight[:, :, None] * xn[:, :, None] * fn).sum(1),
                        (weight[:, :, None] * yn[:, :, None] * fn).sum(1),
                        (weight[:, :, None] * fn).sum(1)], axis=1)
        try:
            coef = np.linalg.solve(a, rhs)
        except np.linalg.LinAlgError:
            coef = np.stack([np.linalg.pinv(a[i], rcond=1e-10) @ rhs[i] for i in range(len(a))])
        return qxy[:, 0, None] * coef[:, 0] + qxy[:, 1, None] * coef[:, 1] + coef[:, 2]


def build_fg2_sidecar(comp_root: Path, asset_root: Path, fold: int,
                      ids: np.ndarray, csv_cache: base_deploy.TestCsvCache) -> np.ndarray:
    marker = lgb.Booster(model_file=str(asset_root / "marker_models" / f"marker_fold{fold}.txt"))
    median_tau = np.load(asset_root / "marker_models" / f"median_tau_fold{fold}.npy")
    surface = SurfaceModel(asset_root / "surface_models" / f"surface_fold{fold}.npz")
    lookup = {str(value): i for i, value in enumerate(ids.astype(str))}
    out = np.empty((len(ids), len(FG2_FEATURES)), dtype=np.float32)
    filled = np.zeros(len(ids), dtype=bool)
    for hpath in sorted((comp_root / "test").glob("*__horizontal_well.csv")):
        well = hpath.name.split("__", 1)[0]
        hw = csv_cache.read_csv(hpath)
        tw = csv_cache.read_csv(comp_root / "test" / f"{well}__typewell.csv").sort_values("TVT").reset_index(drop=True)
        ps = _first_missing(hw.TVT_input.to_numpy(float))
        hidden = np.arange(ps, len(hw), dtype=int)
        pos = np.asarray([lookup[f"{well}_{i}"] for i in hidden], dtype=np.int64)
        x_tw = _typewell_features(tw, float(hw.X.iloc[ps - 1]), float(hw.Y.iloc[ps - 1]))
        prob = np.asarray(marker.predict(x_tw), dtype=np.float64)
        if prob.shape != (len(x_tw), 8):
            raise RuntimeError(f"fold{fold} {well}: marker probability shape {prob.shape}")
        fallback = median_tau + float(np.median(tw.TVT) - np.nanmedian(median_tau))
        tau = _decode_markers(tw, prob, fallback)
        last_tvt = float(hw.TVT_input.iloc[ps - 1])
        marker_values = np.r_[tau - last_tvt, np.diff(tau)]
        surf = surface.predict(hw[["X", "Y"]].to_numpy(float))
        z = hw.Z.to_numpy(float)
        u = hw.TVT_input.to_numpy(float)[:ps] + z[:ps]
        formation_base = np.nanmedian(u[:, None] - surf[:ps], axis=0)
        gap = tau - formation_base
        consistency = np.r_[gap, np.mean(gap), np.std(gap), np.ptp(gap),
                            np.max(np.abs(gap)), np.diff(tau) - np.diff(formation_base)]
        values = np.r_[marker_values, consistency].astype(np.float32)
        out[pos] = values[None, :]
        filled[pos] = True
    if not filled.all() or not np.isfinite(out).all():
        raise RuntimeError(f"fold{fold}: FG2 sidecar coverage/finite failure")
    return out


def _family_aggregate_upf(frame: pd.DataFrame, comp_root: Path,
                          base_pred: np.ndarray) -> pd.DataFrame:
    return upf_torch_deploy.build_upf_sidecar(
        frame, comp_root, base_pred, UPF_FEATURES
    )
    # Retained below only as an audit reference for the superseded scalar CPU
    # approximation. The deployed route above uses the original Torch PF.
    """
    start = time.time()
    pf_exact.DATA_ROOT = comp_root
    pf_exact._STRUCT_CLOUD = None
    pf_exact.init_struct_cloud()
    result = pd.DataFrame(np.zeros((len(frame), 10), dtype=np.float32), columns=UPF_FEATURES)
    for index, (well, group) in enumerate(frame.groupby(frame.well.astype(str), sort=False), 1):
        hw = pd.read_csv(comp_root / "test" / f"{well}__horizontal_well.csv")
        tw = pd.read_csv(comp_root / "test" / f"{well}__typewell.csv")
        known = hw[hw.TVT_input.notna()]
        event = hw[hw.TVT_input.isna()]
        if len(event) != len(group):
            raise RuntimeError(f"{well}: UPF event rows mismatch")
        last_tvt = float(known.TVT_input.iloc[-1])
        configs = [
            (16, 120, 1.00, 0.50, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, "pf_scale_3", 1.0 / 6.0),
            (32, 300, 0.55, 0.35, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, "pf_scale_3", 1.0 / 6.0),
            (16, 120, 0.60, 0.35, 0.75, 0.75, 1.0, 1.0, 1.0, 0.0, "pf_scale_8", 1.0 / 3.0),
            (16, 120, 0.60, 0.35, 0.75, 0.75, 0.50, 0.75, 0.55, 0.25, "pf_scale_8", 1.0 / 3.0),
        ]
        family_paths, priors = [], []
        for seeds, particles, obs, resamp, rate_scale, rr_scale, init_rate, init_pos, early_scale, early_frac, scale, prior in configs:
            family = pf_exact.run_struct_pf_by_scale(
                hw, tw, str(well), n_particles=particles, n_seeds=seeds,
                obs_power=obs, resamp_frac=resamp,
                rate_noise_scale=rate_scale,
                resample_rate_noise_scale=rr_scale,
                init_rate_noise_scale=init_rate,
                init_pos_noise_scale=init_pos,
                early_rate_noise_scale=early_scale,
                early_rate_frac=early_frac,
            )
            family_paths.append(family[scale][event.index].astype(np.float64) - last_tvt)
            priors.append(prior)
        paths = np.vstack(family_paths).astype(np.float64)
        weights = np.asarray(priors, dtype=np.float64); weights /= weights.sum()
        levels = paths.mean(axis=1)
        upf_path = weights @ paths
        upf_level = float(weights @ levels)
        mode_levels, mode_probs = upf_legacy._cluster_modes(levels, weights, 6.0)
        order = np.argsort(mode_probs)[::-1]
        mode_levels, mode_probs = mode_levels[order], mode_probs[order]
        if len(mode_probs) > 1:
            top2_gap = float(abs(mode_levels[0] - mode_levels[1]))
            near_tie = float(10.0 <= top2_gap <= 25.0 and mode_probs[1] >= .6 * mode_probs[0] and mode_probs[1] >= .2)
        else:
            top2_gap, near_tie = 0.0, 0.0
        mode_std = float(np.sqrt(np.sum(mode_probs * (mode_levels - upf_level) ** 2)))
        entropy = 0.0 if len(mode_probs) <= 1 else float(
            -np.sum(mode_probs * np.log(np.maximum(mode_probs, 1e-12))) / np.log(len(mode_probs)))
        csum = np.cumsum(mode_probs)
        keep = (mode_probs > .03) | (csum <= .95)
        if len(keep): keep[0] = True
        kept = mode_levels[keep] if np.any(keep) else mode_levels[:1]
        mode_range = float(np.max(kept) - np.min(kept)) if len(kept) else 0.0
        pos = group.index.to_numpy(np.int64)
        base_level = float(np.mean(base_pred[pos]))
        pf_level = float(np.mean(group.pf_ancc_d.to_numpy(float)))
        result.iloc[pos] = np.column_stack([
            upf_path, np.full(len(pos), upf_level), np.full(len(pos), upf_level - base_level),
            np.full(len(pos), upf_level - pf_level), np.full(len(pos), mode_std),
            np.full(len(pos), mode_range), np.full(len(pos), entropy),
            np.full(len(pos), mode_probs[0] if len(mode_probs) else 1.0),
            np.full(len(pos), top2_gap), np.full(len(pos), near_tie),
        ]).astype(np.float32)
        print(f"[UPF family-level] {index}/{frame.well.nunique()} {well} rows={len(pos)}", flush=True)
    print(f"[UPF family-level] total={time.time()-start:.2f}s", flush=True)
    return result
    """


def _rebase_upf(template: pd.DataFrame, frame: pd.DataFrame, base_pred: np.ndarray) -> pd.DataFrame:
    out = template.copy()
    for _, group in frame.groupby(frame.well.astype(str), sort=False):
        pos = group.index.to_numpy(np.int64)
        out.iloc[pos, UPF_FEATURES.index("upf_level_vs_full249_base")] = (
            out.iloc[pos]["upf_level_d"].to_numpy(np.float32) - np.float32(np.mean(base_pred[pos])))
    return out


def predict_fg2_nupf_geo5(comp_root: Path, base_asset: Path, fg2_asset: Path,
                          ids: np.ndarray, *, warp: np.ndarray | None = None,
                          hmm: np.ndarray | None = None,
                          stride: np.ndarray | None = None,
                          m2: np.ndarray | None = None,
                          model_dir: str = "fg2_nupf_models",
                          model_asset: Path | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    base_features = json.loads((fg2_asset / "base_features.json").read_text())
    expected_fg2 = json.loads((fg2_asset / "fg2_features.json").read_text())
    expected_upf = json.loads((fg2_asset / "upf_features.json").read_text())
    if expected_fg2 != FG2_FEATURES or expected_upf != UPF_FEATURES:
        raise RuntimeError("FG2/UPF schema mismatch")
    use_a2 = any(value is not None for value in (warp, hmm, stride))
    if use_a2 and not all(value is not None for value in (warp, hmm, stride)):
        raise RuntimeError("FG2_NUPF_A2 requires warp, hmm, and stride paths")
    use_m2 = m2 is not None
    if use_m2 and not use_a2:
        raise RuntimeError("M2-enhanced FG2 requires the A2 feature block")
    a2_features = json.loads((base_asset / "a2_features.json").read_text()) if use_a2 else []
    expected_count = (
        len(base_features) + len(expected_fg2) + len(expected_upf) + len(a2_features)
        + (len(M2_FEATURES) if use_m2 else 0)
    )
    expected = 354 if use_m2 else (334 if use_a2 else 285)
    if expected_count != expected:
        raise RuntimeError(f"combined feature count mismatch: {expected_count}")
    manifest = json.loads((base_asset / "manifest.json").read_text())
    feature_env = manifest.get("public_train19_feature_env", {})
    out = np.zeros(len(ids), dtype=np.float64)
    base_paths = []
    upf_template = None
    phys_cache = None; phys_added = None
    static_cache = {}; static_stats = {"hits": 0, "misses": 0, "verified": 0}
    csv_cache = base_deploy.TestCsvCache(comp_root / "test")
    meta_cache = {}; frame_stats = {"meta_hits": 0, "meta_misses": 0}
    threads = max(1, int(os.environ.get("ROGII_LGB_PRED_THREADS", "4")))
    chunk_rows = max(1, int(os.environ.get("ROGII_FG2_PRED_CHUNK_ROWS", "250000")))
    for fold in range(5):
        fold_start = time.time()
        train_wells = json.loads((base_asset / "folds" / f"train_wells_fold{fold}.json").read_text())
        pseudo = base_deploy._make_fold_root(comp_root, train_wells, fold)
        source = base_deploy._import_source(base_asset / "public_xgb_train19_source.py", pseudo, feature_env, fold)
        si, dfield = base_deploy._load_fold_imputers(source, base_asset, fold, train_wells)
        base_deploy._install_fold_invariant_frame_cache(source, fold, csv_cache, meta_cache, frame_stats)
        base_deploy._install_static_kernel_cache(source, fold, static_cache, static_stats)
        original_phys = source.add_phys_feats
        if phys_cache is None:
            def capture(base_df, data_dir, df=None, is_train=False):
                nonlocal phys_cache, phys_added
                proxy = source.pd; source.pd = pd
                try: result = original_phys(base_df, data_dir, df, is_train)
                finally: source.pd = proxy
                phys_added = [c for c in result.columns if c not in base_df.columns]
                phys_cache = result[["id"] + phys_added].copy()
                return result
            source.add_phys_feats = capture
        else:
            def reuse(base_df, data_dir, df=None, is_train=False):
                merged = base_df.merge(phys_cache, on="id", how="left", sort=False, validate="one_to_one")
                if merged[phys_added].isna().to_numpy().all(axis=1).any():
                    raise RuntimeError("phys cache coverage failure")
                return merged
            source.add_phys_feats = reuse
        frame = source._build_full(pseudo / "test", False, si, dfield, time.time(), f"fg2_fold{fold}")
        frame_ids = frame.id.astype(str).to_numpy()
        pos = pd.Series(np.arange(len(frame)), index=frame_ids).reindex(ids.astype(str)).to_numpy(np.int64)
        frame = frame.iloc[pos].reset_index(drop=True)
        x_base = frame[base_features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        base_model = lgb.Booster(model_file=str(base_asset / "full249_models" / f"model_fold{fold}.txt"))
        base_path = np.asarray(base_model.predict(x_base, num_threads=threads), dtype=np.float32)
        base_paths.append(base_path)
        if upf_template is None:
            upf_template = _family_aggregate_upf(frame, comp_root, base_path)
            upf_side = upf_template
        else:
            upf_side = _rebase_upf(upf_template, frame, base_path)
        fg2_side = build_fg2_sidecar(comp_root, fg2_asset, fold, ids, csv_cache)
        blocks = [x_base.to_numpy(np.float32), fg2_side, upf_side.to_numpy(np.float32)]
        if use_a2:
            a2_side, names = base_deploy.build_a2_sidecar(
                comp_root / "test", ids, base_path, warp, hmm, stride, csv_cache
            )
            if names != a2_features:
                raise RuntimeError(f"fold{fold}: generated A2 schema mismatch")
            blocks.append(a2_side)
            if use_m2:
                blocks.append(build_m2_block(a2_side, a2_features, upf_side, m2))
        model_root = fg2_asset if model_asset is None else model_asset
        model = lgb.Booster(model_file=str(model_root / model_dir / f"model_fold{fold}.txt"))
        pred = np.empty(len(ids), dtype=np.float64)
        n_chunks = (len(ids) + chunk_rows - 1) // chunk_rows
        for start in range(0, len(ids), chunk_rows):
            stop = min(start + chunk_rows, len(ids))
            matrix = np.column_stack([block[start:stop] for block in blocks])
            if matrix.shape != (stop - start, expected_count):
                raise RuntimeError(f"fold{fold}: combined matrix shape {matrix.shape}")
            pred[start:stop] = np.asarray(
                model.predict(matrix, num_threads=threads), dtype=np.float64
            )
            del matrix
        if not np.isfinite(pred).all():
            raise RuntimeError(f"fold{fold}: non-finite {model_dir}")
        out += pred / 5.0
        label = "FG2_NUPF_A2" if use_a2 else "FG2_NUPF"
        print(f"[{label}] fold={fold} chunks={n_chunks} mean={pred.mean():.6f} "
              f"elapsed={time.time()-fold_start:.2f}s", flush=True)
        del frame, x_base, blocks, fg2_side, upf_side, source
        if use_a2:
            del a2_side
        shutil.rmtree(pseudo, ignore_errors=True)
    return out.astype(np.float32), base_paths


def predict_fg2_nupf_a2_geo5(comp_root: Path, base_asset: Path, fg2_asset: Path,
                              ids: np.ndarray, warp: np.ndarray, hmm: np.ndarray,
                              stride: np.ndarray,
                              model_asset: Path | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    return predict_fg2_nupf_geo5(
        comp_root, base_asset, fg2_asset, ids,
        warp=warp, hmm=hmm, stride=stride,
        model_dir="fg2_nupf_a2_models",
        model_asset=model_asset,
    )


def predict_fg2_nupf_a2_m2_geo5(comp_root: Path, base_asset: Path, fg2_asset: Path,
                                 ids: np.ndarray, warp: np.ndarray, hmm: np.ndarray,
                                 stride: np.ndarray, m2: np.ndarray,
                                 model_asset: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    return predict_fg2_nupf_geo5(
        comp_root, base_asset, fg2_asset, ids,
        warp=warp, hmm=hmm, stride=stride, m2=m2,
        model_dir="fg2_nupf_a2_m2_models",
        model_asset=model_asset,
    )
