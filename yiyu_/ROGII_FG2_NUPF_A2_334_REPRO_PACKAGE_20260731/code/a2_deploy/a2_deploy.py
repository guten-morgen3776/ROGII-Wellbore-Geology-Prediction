from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd


WINDOWS = (101, 301, 801)
ARM_NAMES = ("full249", "warp", "hmm", "stride")


class TestCsvCache:
    """Cache immutable test CSV frames across all five fold-specific builds."""

    def __init__(self, test_dir: Path):
        self.test_dir = test_dir.resolve()
        self.frames: dict[Path, pd.DataFrame] = {}
        self.hits = 0
        self.misses = 0

    def read_csv(self, path, *args, **kwargs):
        resolved = Path(path).resolve()
        if resolved.parent != self.test_dir or args:
            return pd.read_csv(path, *args, **kwargs)
        unsupported = set(kwargs) - {"usecols"}
        if unsupported:
            return pd.read_csv(path, *args, **kwargs)
        if resolved not in self.frames:
            self.frames[resolved] = pd.read_csv(resolved)
            self.misses += 1
        else:
            self.hits += 1
        frame = self.frames[resolved]
        usecols = kwargs.get("usecols")
        if usecols is None:
            return frame.copy(deep=True)
        if callable(usecols):
            columns = [column for column in frame.columns if usecols(column)]
        else:
            requested = set(usecols)
            columns = [column for column in frame.columns if column in requested]
            missing = requested - set(columns)
            if missing:
                raise ValueError(f"Usecols do not match columns: {sorted(missing)}")
        if not columns:
            return pd.DataFrame()
        return frame.loc[:, columns].copy(deep=True)


class _PandasProxy:
    def __init__(self, csv_cache: TestCsvCache):
        self._csv_cache = csv_cache

    def read_csv(self, path, *args, **kwargs):
        return self._csv_cache.read_csv(path, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(pd, name)


def finite_fill(values: np.ndarray, fallback: float) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=np.float64))
        .interpolate(limit_direction="both")
        .bfill()
        .ffill()
        .fillna(fallback)
        .to_numpy(np.float64)
    )


def gradient(values: np.ndarray, md: np.ndarray) -> np.ndarray:
    if len(values) < 2:
        return np.zeros_like(values, dtype=np.float64)
    md_safe = np.asarray(md, dtype=np.float64).copy()
    for i in range(1, len(md_safe)):
        if md_safe[i] <= md_safe[i - 1]:
            md_safe[i] = md_safe[i - 1] + 1e-3
    return np.gradient(np.asarray(values, dtype=np.float64), md_safe, edge_order=1)


def rolling(values: np.ndarray, window: int, op: str = "mean") -> np.ndarray:
    r = pd.Series(np.asarray(values, dtype=np.float64)).rolling(
        window, center=True, min_periods=1
    )
    if op == "mean":
        return r.mean().to_numpy(np.float64)
    if op == "std":
        return r.std(ddof=0).fillna(0.0).to_numpy(np.float64)
    if op == "max":
        return r.max().to_numpy(np.float64)
    raise ValueError(op)


def build_a2_sidecar(
    test_dir: Path,
    ids: np.ndarray,
    full249: np.ndarray,
    warp: np.ndarray,
    hmm: np.ndarray,
    stride: np.ndarray,
    csv_cache: TestCsvCache | None = None,
) -> tuple[np.ndarray, list[str]]:
    paths_all = {
        "full249": np.asarray(full249, dtype=np.float64),
        "warp": np.asarray(warp, dtype=np.float64),
        "hmm": np.asarray(hmm, dtype=np.float64),
        "stride": np.asarray(stride, dtype=np.float64),
    }
    lookup = {str(v): i for i, v in enumerate(ids.astype(str))}
    aligned: np.ndarray | None = None
    filled = np.zeros(len(ids), dtype=bool)
    expected_names: list[str] | None = None

    for hpath in sorted(test_dir.glob("*__horizontal_well.csv")):
        well = hpath.name.split("__")[0]
        reader = csv_cache.read_csv if csv_cache is not None else pd.read_csv
        hw = reader(hpath, usecols=["MD", "Z", "TVT_input"])
        hidden_idx = np.flatnonzero(hw["TVT_input"].isna().to_numpy())
        row_ids = np.asarray([f"{well}_{int(i)}" for i in hidden_idx])
        pos = np.asarray([lookup[str(v)] for v in row_ids], dtype=np.int64)
        md = finite_fill(pd.to_numeric(hw["MD"], errors="coerce").to_numpy(), 0.0)[hidden_idx]
        z = finite_fill(pd.to_numeric(hw["Z"], errors="coerce").to_numpy(), 0.0)[hidden_idx]
        paths = np.column_stack([paths_all[name][pos] for name in ARM_NAMES])
        whs = paths[:, 1:]
        whs_median = np.median(whs, axis=1)
        cols: list[tuple[str, np.ndarray]] = [
            ("path_full249_d", paths[:, 0]),
            ("path_warp_d", paths[:, 1]),
            ("path_hmm_d", paths[:, 2]),
            ("path_stride_d", paths[:, 3]),
            ("path_warp_minus_full249", paths[:, 1] - paths[:, 0]),
            ("path_hmm_minus_full249", paths[:, 2] - paths[:, 0]),
            ("path_stride_minus_full249", paths[:, 3] - paths[:, 0]),
            ("path_abs_warp_minus_full249", np.abs(paths[:, 1] - paths[:, 0])),
            ("path_abs_hmm_minus_full249", np.abs(paths[:, 2] - paths[:, 0])),
            ("path_abs_stride_minus_full249", np.abs(paths[:, 3] - paths[:, 0])),
            ("cons_whs_mean", whs.mean(axis=1)),
            ("cons_whs_median", whs_median),
            ("cons_whs_std", whs.std(axis=1)),
            ("cons_whs_range", whs.max(axis=1) - whs.min(axis=1)),
            ("cons_all_mean", paths.mean(axis=1)),
            ("cons_all_median", np.median(paths, axis=1)),
            ("cons_all_std", paths.std(axis=1)),
            ("cons_all_range", paths.max(axis=1) - paths.min(axis=1)),
            ("cons_whs_minus_full249", whs_median - paths[:, 0]),
            ("cons_all_minus_full249", np.median(paths, axis=1) - paths[:, 0]),
            ("cons_warp_minus_hmm", paths[:, 1] - paths[:, 2]),
            ("cons_warp_minus_stride", paths[:, 1] - paths[:, 3]),
            ("cons_hmm_minus_stride", paths[:, 2] - paths[:, 3]),
            ("cons_sign_positive_count", (paths > 0).sum(axis=1)),
            ("cons_sign_agree", (np.abs(np.sign(paths).sum(axis=1)) == 4).astype(float)),
        ]
        drilled = -gradient(z, md)
        for j, arm in enumerate(ARM_NAMES):
            rate = gradient(paths[:, j], md)
            u_rate = rate - drilled
            cols.extend(
                [
                    (f"phys_{arm}_rate", rate),
                    (f"phys_{arm}_u_rate", u_rate),
                    (f"phys_{arm}_u_rough", np.abs(gradient(u_rate, md) * 120.0)),
                ]
            )
        disagreement = paths.std(axis=1)
        for window in WINDOWS:
            cols.extend(
                [
                    (f"win_disagree_mean{window}", rolling(disagreement, window)),
                    (f"win_disagree_max{window}", rolling(disagreement, window, "max")),
                    (
                        f"win_whs_minus_full249_mean{window}",
                        rolling(whs_median - paths[:, 0], window),
                    ),
                    (
                        f"win_whs_minus_full249_std{window}",
                        rolling(whs_median - paths[:, 0], window, "std"),
                    ),
                ]
            )
        names = [name for name, _ in cols]
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise RuntimeError(f"A2 feature schema changed on {well}")
        matrix = np.column_stack([v for _, v in cols]).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise RuntimeError(f"non-finite A2 sidecar for {well}")
        if aligned is None:
            aligned = np.empty((len(ids), len(names)), dtype=np.float32)
        if filled[pos].any():
            raise RuntimeError(f"duplicate A2 sidecar IDs for {well}")
        aligned[pos] = matrix
        filled[pos] = True

    if expected_names is None or aligned is None:
        raise RuntimeError("no A2 sidecar rows were generated")
    if not filled.all():
        missing = ids[~filled][:10].astype(str).tolist()
        raise RuntimeError(
            f"A2 sidecar ID coverage failure: missing={int((~filled).sum())} "
            f"examples={missing}"
        )
    return aligned, expected_names


def _import_source(source: Path, data_root: Path, feature_env: dict, fold: int):
    os.environ["MODE"] = "infer"
    os.environ["DATA_DIR"] = str(data_root)
    numba_cache = Path("/tmp/numba_a2_deploy")
    if fold == 0:
        shutil.rmtree(numba_cache, ignore_errors=True)
    numba_cache.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(numba_cache)
    for key, value in feature_env.items():
        os.environ[str(key)] = str(value)
    name = "public_xgb_train19_source"
    if str(source.parent) not in sys.path:
        sys.path.insert(0, str(source.parent))
    sys.modules.pop(name, None)
    importlib.invalidate_caches()
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_fold_root(comp_root: Path, train_wells: list[str], fold: int) -> Path:
    root = Path("/tmp") / f"full249_a2_fold{fold}"
    if root.exists():
        shutil.rmtree(root)
    (root / "train").mkdir(parents=True)
    (root / "test").mkdir(parents=True)
    for well in train_wells:
        for suffix in ("__horizontal_well.csv", "__typewell.csv"):
            (root / "train" / f"{well}{suffix}").symlink_to(
                comp_root / "train" / f"{well}{suffix}"
            )
    for src in (comp_root / "test").glob("*.csv"):
        (root / "test" / src.name).symlink_to(src)
    (root / "sample_submission.csv").symlink_to(comp_root / "sample_submission.csv")
    return root


def _load_fold_imputers(
    source, asset_root: Path, fold: int, train_wells: list[str]
):
    path = asset_root / "imputers" / f"imputers_fold{fold}.joblib"
    if not path.exists():
        print(f"[A2 imputer] fold={fold} cache missing; rebuilding", flush=True)
        return source._build_imputers(time.time())
    t0 = time.time()
    payload = joblib.load(path)
    if int(payload["fold"]) != fold:
        raise RuntimeError(f"fold{fold}: serialized imputer fold mismatch")
    if sorted(map(str, payload["train_wells"])) != sorted(map(str, train_wells)):
        raise RuntimeError(f"fold{fold}: serialized imputer train-well mismatch")
    source.FI = payload["FI"]
    source.DI = payload["DI"]
    print(
        f"[A2 imputer] fold={fold} loaded in {time.time() - t0:.2f}s",
        flush=True,
    )
    return payload["SI"], payload["DFIELD"]


def _clone_static(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, tuple):
        return tuple(_clone_static(v) for v in value)
    if isinstance(value, list):
        return [_clone_static(v) for v in value]
    return value


def _assert_static_equal(name: str, cached, actual) -> None:
    if isinstance(cached, np.ndarray):
        if not isinstance(actual, np.ndarray) or cached.shape != actual.shape:
            raise RuntimeError(f"A2 static cache {name}: array shape/type mismatch")
        if not np.array_equal(cached, actual, equal_nan=True):
            diff = float(np.nanmax(np.abs(cached.astype(float) - actual.astype(float))))
            raise RuntimeError(f"A2 static cache {name}: max_abs={diff}")
        return
    if isinstance(cached, (tuple, list)):
        if not isinstance(actual, type(cached)) or len(cached) != len(actual):
            raise RuntimeError(f"A2 static cache {name}: sequence shape/type mismatch")
        for i, (left, right) in enumerate(zip(cached, actual)):
            _assert_static_equal(f"{name}[{i}]", left, right)
        return
    if cached != actual:
        raise RuntimeError(f"A2 static cache {name}: scalar mismatch")


def _install_static_kernel_cache(source, fold: int, cache: dict, stats: dict) -> None:
    """Memoize deterministic test-only kernels while preserving fold-specific FI/DI."""
    active_well = {"id": None}
    original_build_well = source.build_well

    def build_well_with_context(hw_path, is_train):
        active_well["id"] = Path(hw_path).stem.replace("__horizontal_well", "")
        try:
            return original_build_well(hw_path, is_train)
        finally:
            active_well["id"] = None

    source.build_well = build_well_with_context
    verify = os.environ.get("A2_VERIFY_STATIC_CACHE", "0") == "1" and fold == 1

    def install(name, key_tail):
        original = getattr(source, name)

        def cached_call(*args, **kwargs):
            well = active_well["id"]
            if well is None:
                return original(*args, **kwargs)
            key = (name, well, key_tail(args, kwargs))
            if key not in cache:
                value = original(*args, **kwargs)
                cache[key] = _clone_static(value)
                stats["misses"] = stats.get("misses", 0) + 1
                return value
            stats["hits"] = stats.get("hits", 0) + 1
            if verify:
                actual = original(*args, **kwargs)
                _assert_static_equal(f"{name}:{well}", cache[key], actual)
                stats["verified"] = stats.get("verified", 0) + 1
            return _clone_static(cache[key])

        setattr(source, name, cached_call)

    install("run_pf_ancc", lambda args, kwargs: repr((args[3:], sorted(kwargs.items()))))
    install("run_pf_z", lambda args, kwargs: repr((args[3:], sorted(kwargs.items()))))
    install("beam_search", lambda args, kwargs: repr((args[4:], sorted(kwargs.items()))))
    install("multi_scale_ncc", lambda args, kwargs: repr((args[3:], sorted(kwargs.items()))))
    install("_pmf_fwd_delta", lambda args, kwargs: repr((args[4:], sorted(kwargs.items()))))


def _install_fold_invariant_frame_cache(
    source, fold: int, csv_cache: TestCsvCache, meta_cache: dict, stats: dict
) -> None:
    source.pd = _PandasProxy(csv_cache)
    original_meta = source.build_feats_meta

    def cached_meta(hw_path):
        well = Path(hw_path).stem.replace("__horizontal_well", "")
        if well not in meta_cache:
            value = original_meta(hw_path)
            meta_cache[well] = None if value is None else value.copy(deep=True)
            stats["meta_misses"] = stats.get("meta_misses", 0) + 1
            return value
        stats["meta_hits"] = stats.get("meta_hits", 0) + 1
        value = meta_cache[well]
        return None if value is None else value.copy(deep=True)

    source.build_feats_meta = cached_meta
    if fold == 0:
        print("[A2 frame-cache] test CSV and invariant meta cache enabled", flush=True)


def predict_a2_geo5(
    comp_root: Path,
    asset_root: Path,
    ids: np.ndarray,
    warp: np.ndarray,
    hmm: np.ndarray,
    stride: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    total_start = time.perf_counter()
    base_features = json.loads((asset_root / "feature_columns.json").read_text())
    all_features = json.loads((asset_root / "features.json").read_text())
    a2_features = json.loads((asset_root / "a2_features.json").read_text())
    if all_features != base_features + a2_features:
        raise RuntimeError("A2 feature schema asset mismatch")
    manifest = json.loads((asset_root / "manifest.json").read_text())
    feature_env = manifest.get("public_train19_feature_env", {})
    out = np.zeros(len(ids), dtype=np.float64)
    fold_paths: list[np.ndarray] = []
    phys_cache: pd.DataFrame | None = None
    phys_added: list[str] | None = None
    static_cache: dict = {}
    static_stats: dict = {"hits": 0, "misses": 0, "verified": 0}
    csv_cache = TestCsvCache(comp_root / "test")
    meta_cache: dict = {}
    frame_cache_stats: dict = {"meta_hits": 0, "meta_misses": 0}
    lgb_threads = max(1, int(os.environ.get("ROGII_LGB_PRED_THREADS", "4")))
    a2_chunk_rows = max(1, int(os.environ.get("ROGII_A2_PRED_CHUNK_ROWS", "250000")))

    for fold in range(5):
        fold_start = time.perf_counter()
        stage_start = fold_start
        train_wells = json.loads(
            (asset_root / "folds" / f"train_wells_fold{fold}.json").read_text()
        )
        pseudo = _make_fold_root(comp_root, train_wells, fold)
        source = _import_source(
            asset_root / "public_xgb_train19_source.py", pseudo, feature_env, fold
        )
        setup_seconds = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        t0 = time.time()
        si, dfield = _load_fold_imputers(source, asset_root, fold, train_wells)
        imputer_seconds = time.perf_counter() - stage_start
        before_csv_hits = csv_cache.hits
        before_csv_misses = csv_cache.misses
        before_meta_hits = frame_cache_stats["meta_hits"]
        before_meta_misses = frame_cache_stats["meta_misses"]
        _install_fold_invariant_frame_cache(
            source, fold, csv_cache, meta_cache, frame_cache_stats
        )
        before_static = static_stats.copy()
        _install_static_kernel_cache(source, fold, static_cache, static_stats)
        original_add_phys = source.add_phys_feats
        if phys_cache is None:
            def capture_phys(base_df, data_dir, df=None, is_train=False):
                nonlocal phys_cache, phys_added
                cached_pd = source.pd
                source.pd = pd
                try:
                    # Do not serialize the resident CSV cache into joblib workers.
                    result = original_add_phys(base_df, data_dir, df, is_train)
                finally:
                    source.pd = cached_pd
                phys_added = [c for c in result.columns if c not in base_df.columns]
                phys_cache = result[["id"] + phys_added].copy()
                if not phys_cache["id"].is_unique:
                    raise RuntimeError("A2 phys cache has duplicate IDs")
                print(
                    f"[A2 phys-cache] captured rows={len(phys_cache)} "
                    f"columns={len(phys_added)}",
                    flush=True,
                )
                return result

            source.add_phys_feats = capture_phys
        else:
            def reuse_phys(base_df, data_dir, df=None, is_train=False):
                assert phys_cache is not None and phys_added is not None
                merged = base_df.merge(
                    phys_cache, on="id", how="left", sort=False, validate="one_to_one"
                )
                if merged[phys_added].isna().to_numpy().all(axis=1).any():
                    raise RuntimeError("A2 phys cache ID coverage failure")
                if os.environ.get("A2_VERIFY_PHYS_CACHE", "0") == "1" and fold == 1:
                    actual = original_add_phys(base_df.copy(), data_dir, df, is_train)
                    left = merged[phys_added].to_numpy(np.float64)
                    right = actual[phys_added].to_numpy(np.float64)
                    if not np.array_equal(np.isnan(left), np.isnan(right)):
                        raise RuntimeError("A2 phys cache NaN-pattern mismatch")
                    max_abs = float(np.nanmax(np.abs(left - right)))
                    print(f"[A2 phys-cache] fold1 verification max_abs={max_abs:.3e}", flush=True)
                    if max_abs > 1e-6:
                        raise RuntimeError(
                            f"A2 phys/modeconf is not fold-invariant: max_abs={max_abs}"
                        )
                print(f"[A2 phys-cache] fold={fold} reused by ID", flush=True)
                return merged

            source.add_phys_feats = reuse_phys
        stage_start = time.perf_counter()
        frame = source._build_full(pseudo / "test", False, si, dfield, t0, f"a2_fold{fold}")
        frame_seconds = time.perf_counter() - stage_start
        print(
            f"[A2 static-cache] fold={fold} "
            f"hits={static_stats['hits'] - before_static['hits']} "
            f"misses={static_stats['misses'] - before_static['misses']} "
            f"verified={static_stats['verified'] - before_static['verified']} "
            f"entries={len(static_cache)}",
            flush=True,
        )
        print(
            f"[A2 frame-cache] fold={fold} "
            f"csv_hits={csv_cache.hits - before_csv_hits} "
            f"csv_misses={csv_cache.misses - before_csv_misses} "
            f"meta_hits={frame_cache_stats['meta_hits'] - before_meta_hits} "
            f"meta_misses={frame_cache_stats['meta_misses'] - before_meta_misses} "
            f"resident_csv={len(csv_cache.frames)}",
            flush=True,
        )
        stage_start = time.perf_counter()
        frame_ids = frame["id"].astype(str).to_numpy()
        if set(frame_ids) != set(ids.astype(str)):
            raise RuntimeError(f"fold{fold}: test ID set mismatch")
        pos = pd.Series(np.arange(len(frame), dtype=np.int64), index=frame_ids).reindex(
            ids.astype(str)
        ).to_numpy(np.int64)
        frame = frame.iloc[pos].reset_index(drop=True)
        align_seconds = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        x_base = frame[base_features].replace([np.inf, -np.inf], np.nan).astype(np.float32)
        base_matrix_seconds = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        base_model = lgb.Booster(
            model_file=str(asset_root / "full249_models" / f"model_fold{fold}.txt")
        )
        base_path = np.asarray(
            base_model.predict(x_base, num_threads=lgb_threads), dtype=np.float32
        )
        base_predict_seconds = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        sidecar, names = build_a2_sidecar(
            comp_root / "test", ids, base_path, warp, hmm, stride, csv_cache
        )
        sidecar_seconds = time.perf_counter() - stage_start
        if names != a2_features:
            raise RuntimeError(f"fold{fold}: generated A2 names do not match model schema")
        model = lgb.Booster(
            model_file=str(asset_root / "a2_models" / f"model_fold{fold}.txt")
        )
        pred = np.empty(len(x_base), dtype=np.float64)
        stack_seconds = 0.0
        a2_predict_seconds = 0.0
        n_chunks = (len(x_base) + a2_chunk_rows - 1) // a2_chunk_rows
        for start in range(0, len(x_base), a2_chunk_rows):
            stop = min(start + a2_chunk_rows, len(x_base))
            stage_start = time.perf_counter()
            x_chunk = np.column_stack(
                [x_base.iloc[start:stop].to_numpy(np.float32), sidecar[start:stop]]
            )
            stack_seconds += time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            pred[start:stop] = np.asarray(
                model.predict(x_chunk, num_threads=lgb_threads), dtype=np.float64
            )
            a2_predict_seconds += time.perf_counter() - stage_start
            del x_chunk
        if not np.isfinite(pred).all():
            raise RuntimeError(f"fold{fold}: non-finite A2 prediction")
        out += pred / 5.0
        fold_paths.append(base_path)
        stage_start = time.perf_counter()
        del frame, x_base, sidecar, source
        shutil.rmtree(pseudo, ignore_errors=True)
        cleanup_seconds = time.perf_counter() - stage_start
        fold_seconds = time.perf_counter() - fold_start
        print(
            f"[timing][A2 fold={fold}] setup={setup_seconds:.3f}s "
            f"imputer={imputer_seconds:.3f}s frame={frame_seconds:.3f}s "
            f"align={align_seconds:.3f}s",
            flush=True,
        )
        print(
            f"[timing][A2 fold={fold}] base_matrix={base_matrix_seconds:.3f}s "
            f"base_predict={base_predict_seconds:.3f}s sidecar={sidecar_seconds:.3f}s",
            flush=True,
        )
        print(
            f"[timing][A2 fold={fold}] stack={stack_seconds:.3f}s "
            f"a2_predict={a2_predict_seconds:.3f}s cleanup={cleanup_seconds:.3f}s "
            f"chunks={n_chunks} total={fold_seconds:.3f}s",
            flush=True,
        )
        print(
            f"[A2] fold={fold} rows={len(pred)} mean={pred.mean():.6f} "
            f"elapsed={fold_seconds:.1f}s",
            flush=True,
        )
    print(
        f"[timing][A2 total] predict_a2_geo5={time.perf_counter() - total_start:.3f}s",
        flush=True,
    )
    print(
        f"[A2 frame-cache total] csv_hits={csv_cache.hits} "
        f"csv_misses={csv_cache.misses} resident_csv={len(csv_cache.frames)} "
        f"meta_hits={frame_cache_stats['meta_hits']} "
        f"meta_misses={frame_cache_stats['meta_misses']} "
        f"lgb_threads={lgb_threads} a2_chunk_rows={a2_chunk_rows}",
        flush=True,
    )
    return out.astype(np.float32), fold_paths
