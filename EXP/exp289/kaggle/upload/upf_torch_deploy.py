"""Exact online implementation of the four cached-UPF source families."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import cv_runner
import pf_torch_motion_prior_exact as motion
from cv_runner import Well, WellStore
from upf_online_legacy import _cluster_modes


FAMILIES = (
    ("struct_hybrid_revert", 16, 120, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs055_revert", 32, 300, "pf_scale_3", 1.0 / 6.0),
    ("struct_hybrid_softobs060_rate075_revert", 16, 120, "pf_scale_8", 1.0 / 3.0),
    ("struct_hybrid_softobs060_rate075_starttight_revert", 16, 120, "pf_scale_8", 1.0 / 3.0),
)


class TestStore:
    def __init__(self, comp_root: Path):
        self.comp_root = Path(comp_root)
        self.wells: dict[str, Well] = {}
        self.typewells: dict[str, pd.DataFrame] = {}
        self._load()

    def _load(self) -> None:
        for path in sorted((self.comp_root / "test").glob("*__horizontal_well.csv")):
            well = path.name.split("__", 1)[0]
            df = pd.read_csv(path)
            ti = df["TVT_input"].to_numpy(float)
            missing = np.flatnonzero(~np.isfinite(ti))
            if not len(missing) or int(missing[0]) <= 0:
                continue
            ps = int(missing[0])
            self.wells[well] = Well(
                well_id=well,
                md=df["MD"].to_numpy(float),
                x=df["X"].to_numpy(np.float32),
                y=df["Y"].to_numpy(np.float32),
                z=df["Z"].to_numpy(np.float32),
                gr=df["GR"].to_numpy(np.float32),
                tvt=np.where(np.isfinite(ti), ti, 0.0),
                tvt_input=ti,
                ps_idx=ps,
                last_known=float(ti[ps - 1]),
            )

    def ids(self) -> list[str]:
        return sorted(self.wells)

    def load_typewell(self, well_id: str) -> pd.DataFrame:
        if well_id not in self.typewells:
            self.typewells[well_id] = pd.read_csv(
                self.comp_root / "test" / f"{well_id}__typewell.csv"
            )
        return self.typewells[well_id]


def _load_prepacked_struct_cloud(path: Path) -> None:
    """Restore the exact train-derived cloud arrays and rebuild deterministic KDTrees."""
    payload = np.load(path, allow_pickle=False)
    cloud = {}
    for index, form in enumerate(motion.FORMATION_COLS):
        prefix = f"form_{index}"
        xy = payload[f"{prefix}_xy"].astype(np.float64, copy=False)
        surface = payload[f"{prefix}_s"].astype(np.float64, copy=False)
        wells = payload[f"{prefix}_well"].astype(str, copy=False)
        if len(xy) != len(surface) or len(surface) != len(wells):
            raise RuntimeError(f"prepacked UPF cloud length mismatch for {form}")
        cloud[form] = {
            "xy": xy,
            "s": surface,
            "well": wells,
            "tree": cKDTree(xy),
        }
    motion._STRUCT_CLOUD = cloud


def _family_paths(test_store: TestStore) -> tuple[list[Well], list[np.ndarray]]:
    wells = [test_store.wells[wid] for wid in test_store.ids()]
    by_family: list[np.ndarray] = []
    for variant, seeds, particles, column, _prior in FAMILIES:
        packs = [motion.pack_well(w, test_store, variant) for w in wells]
        if any(pack is None for pack in packs):
            raise RuntimeError(f"{variant}: failed to pack one or more test wells")
        packed = [pack for pack in packs if pack is not None]
        outputs = motion.pf_by_scale_for_wells(packed, seeds, particles, chunk=32)
        rows = []
        for well, family in zip(wells, outputs):
            rows.append(
                (
                    family[column][well.ps_idx:].astype(np.float64)
                    - float(well.last_known)
                ).astype(np.float32)
            )
        by_family.append(np.concatenate(rows).astype(np.float32))
        print(
            f"[UPF Torch] {variant} seeds={seeds} particles={particles} "
            f"rows={sum(map(len, rows))} device={motion.DEV}",
            flush=True,
        )
    return wells, by_family


def build_upf_sidecar(
    frame: pd.DataFrame,
    comp_root: Path,
    base_pred: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    if len(feature_names) != 10:
        raise RuntimeError(f"unexpected UPF schema: {feature_names}")
    cv_runner.DATA_ROOT = Path(comp_root)
    motion._STRUCT_CLOUD = None
    struct_asset = Path(__file__).with_name("upf_struct_cloud.npz")
    struct_start = time.time()
    if struct_asset.exists():
        _load_prepacked_struct_cloud(struct_asset)
        print(
            f"[UPF Torch] loaded prepacked struct cloud {struct_asset} "
            f"elapsed={time.time()-struct_start:.2f}s",
            flush=True,
        )
    else:
        motion._init_struct_cloud(WellStore(Path(comp_root)))
        print(
            f"[UPF Torch] rebuilt struct cloud online elapsed={time.time()-struct_start:.2f}s",
            flush=True,
        )
    test_store = TestStore(Path(comp_root))
    wells, family_rows = _family_paths(test_store)
    source = np.vstack(family_rows).astype(np.float64)
    priors = np.asarray([family[4] for family in FAMILIES], dtype=np.float64)
    priors /= priors.sum()
    expected_ids = []
    for well in wells:
        expected_ids.extend(f"{well.well_id}_{row}" for row in range(well.ps_idx, len(well.md)))
    source_pos = pd.Series(np.arange(len(expected_ids)), index=np.asarray(expected_ids, dtype=str))
    take = source_pos.reindex(frame.id.astype(str)).to_numpy()
    if np.isnan(take).any():
        raise RuntimeError("UPF Torch ID coverage failure")
    source = source[:, take.astype(np.int64)]
    result = pd.DataFrame(np.zeros((len(frame), 10), np.float32), columns=feature_names)
    result["upf_path_d"] = (priors @ source).astype(np.float32)
    for _well, group in frame.groupby(frame.well.astype(str), sort=False):
        pos = group.index.to_numpy(np.int64)
        paths = source[:, pos]
        levels = paths.mean(axis=1)
        upf_level = float(priors @ levels)
        mode_levels, mode_probs = _cluster_modes(levels, priors, 6.0)
        order = np.argsort(mode_probs)[::-1]
        mode_levels, mode_probs = mode_levels[order], mode_probs[order]
        if len(mode_probs) > 1:
            top2_gap = float(abs(mode_levels[0] - mode_levels[1]))
            near_tie = float(
                10.0 <= top2_gap <= 25.0
                and mode_probs[1] >= 0.60 * mode_probs[0]
                and mode_probs[1] >= 0.20
            )
        else:
            top2_gap, near_tie = 0.0, 0.0
        mode_std = float(np.sqrt(np.sum(mode_probs * (mode_levels - upf_level) ** 2)))
        entropy = 0.0 if len(mode_probs) <= 1 else float(
            -np.sum(mode_probs * np.log(np.maximum(mode_probs, 1e-12))) / np.log(len(mode_probs))
        )
        csum = np.cumsum(mode_probs)
        keep = (mode_probs > 0.03) | (csum <= 0.95)
        if len(keep):
            keep[0] = True
        kept = mode_levels[keep] if np.any(keep) else mode_levels[:1]
        mode_range = float(np.max(kept) - np.min(kept)) if len(kept) else 0.0
        base_level = float(np.mean(base_pred[pos]))
        pf_level = float(np.mean(group.pf_ancc_d.to_numpy(float)))
        values = np.asarray(
            [upf_level, upf_level - base_level, upf_level - pf_level, mode_std,
             mode_range, entropy, mode_probs[0] if len(mode_probs) else 1.0,
             top2_gap, near_tie],
            dtype=np.float32,
        )
        result.iloc[pos, 1:] = values[None, :]
    if not np.isfinite(result.to_numpy()).all():
        raise RuntimeError("UPF Torch produced non-finite features")
    return result.astype(np.float32)
