from __future__ import annotations

import importlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd


SURFACES = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
PHYSICAL_WEIGHTS = np.array(
    [
        0.5378565924196297,
        0.5624767547400648,
        0.5110147314856408,
        0.5249668329493450,
        0.5465283767062038,
    ],
    dtype=np.float64,
)
U_WEIGHTS = np.array(
    [
        0.5044748926002661,
        0.4967081153944394,
        0.5301676017534556,
        0.4858367830625348,
        0.5153032820126162,
    ],
    dtype=np.float64,
)


def _design(x: np.ndarray, y: np.ndarray, x0: float, y0: float) -> np.ndarray:
    dx = (np.asarray(x, dtype=np.float64) - x0) / 10000.0
    dy = (np.asarray(y, dtype=np.float64) - y0) / 10000.0
    return np.column_stack([np.ones_like(dx), dx, dy, dx * dx, dx * dy, dy * dy])


def _ridge(a: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 0.03) -> np.ndarray:
    sw = np.sqrt(np.maximum(w, 1e-12))
    aw = a * sw[:, None]
    yw = y * sw[:, None]
    reg = np.eye(a.shape[1], dtype=np.float64) * ridge
    reg[0, 0] = ridge * 1e-5
    return np.linalg.solve(aw.T @ aw + reg, aw.T @ yw)


def _surface_records(train_dir: Path, samples_per_well: int = 64) -> list[dict]:
    records: list[dict] = []
    for hpath in sorted(train_dir.glob("*__horizontal_well.csv")):
        frame = pd.read_csv(hpath, usecols=lambda c: c in {"X", "Y", *SURFACES})
        x = pd.to_numeric(frame["X"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(frame["Y"], errors="coerce").to_numpy(float)
        idx = np.unique(
            np.linspace(0, len(frame) - 1, min(samples_per_well, len(frame)), dtype=int)
        )
        labels = np.column_stack(
            [pd.to_numeric(frame[c], errors="coerce").to_numpy(float) for c in SURFACES]
        )
        records.append(
            {
                "center": np.array([np.nanmean(x), np.nanmean(y)]),
                "sample_x": x[idx],
                "sample_y": y[idx],
                "sample_labels": labels[idx],
            }
        )
    return records


def _load_surface_records(index_path: Path) -> list[dict]:
    with np.load(index_path) as pack:
        if pack["surfaces"].astype(str).tolist() != SURFACES:
            raise RuntimeError("STRIDE surface index schema mismatch")
        centers = pack["centers"].astype(np.float64)
        offsets = pack["offsets"].astype(np.int64)
        sample_x = pack["sample_x"].astype(np.float64)
        sample_y = pack["sample_y"].astype(np.float64)
        labels = pack["sample_labels"].astype(np.float64)
    records = []
    for i, center in enumerate(centers):
        sl = slice(int(offsets[i]), int(offsets[i + 1]))
        records.append(
            {
                "center": center,
                "sample_x": sample_x[sl],
                "sample_y": sample_y[sl],
                "sample_labels": labels[sl],
            }
        )
    return records


def _predict_test_surfaces(
    comp_root: Path, index_path: Path | None = None
) -> dict[str, dict[str, np.ndarray]]:
    if index_path is not None and index_path.exists():
        records = _load_surface_records(index_path)
        print(f"[STRIDE surface] loaded train index: {index_path}", flush=True)
    else:
        records = _surface_records(comp_root / "train")
        print("[STRIDE surface] train index missing; scanned train CSVs", flush=True)
    centers = np.stack([r["center"] for r in records])
    output: dict[str, dict[str, np.ndarray]] = {}
    for hpath in sorted((comp_root / "test").glob("*__horizontal_well.csv")):
        well = hpath.name.split("__")[0]
        frame = pd.read_csv(hpath, usecols=["X", "Y"])
        x = pd.to_numeric(frame["X"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(frame["Y"], errors="coerce").to_numpy(float)
        center = np.array([np.nanmean(x), np.nanmean(y)])
        dist = np.sqrt(np.sum((centers - center) ** 2, axis=1))
        nearest = np.argsort(dist)[: min(96, len(records))]
        sx = np.concatenate([records[j]["sample_x"] for j in nearest])
        sy = np.concatenate([records[j]["sample_y"] for j in nearest])
        sl = np.concatenate([records[j]["sample_labels"] for j in nearest], axis=0)
        weights = np.concatenate(
            [
                np.full(len(records[j]["sample_x"]), 1.0 / (5000.0 + dist[j]))
                for j in nearest
            ]
        )
        a_train = _design(sx, sy, *center)
        a_test = _design(x, y, *center)
        values: dict[str, np.ndarray] = {}
        for ci, col in enumerate(SURFACES):
            good = np.isfinite(sl[:, ci]) & np.isfinite(sx) & np.isfinite(sy)
            if int(good.sum()) < a_train.shape[1] + 4:
                pred = np.full(len(x), float(np.nanmedian(sl[:, ci])))
            else:
                beta = _ridge(a_train[good], sl[good, ci : ci + 1], weights[good])
                pred = a_test @ beta[:, 0]
            values[col] = pred.astype(np.float64)
        output[well] = values
        print(f"[STRIDE surface] {well}: neighbors={len(nearest)}", flush=True)
    return output


def _beam_args() -> SimpleNamespace:
    return SimpleNamespace(
        split="test",
        h_grid="70,110,160,230,330,500",
        min_first_h=0.0,
        rate_min=-0.2,
        rate_max=0.2,
        rate_step=0.01,
        beam_width=128,
        max_steps=100,
        like_stride=12,
        tw_step=0.25,
        gr_window=3,
        tw_gr_window=3,
        gr_sigma=22.0,
        len_median=230.0,
        len_sigma=0.66,
        len_weight=0.8,
        persist_weight=3.0,
        rate_sigma=0.04,
        trend_tail=300,
        init_rate_clamp=0.04,
        post_temp=8.0,
        tvt_bin=2.0,
        pos_bin=48,
        rate_bin=0.01,
        adapt_k=0.0,
        zero_pull=0.0,
        offset_cal=True,
        avg_cauchy=False,
        use_drilled_u=True,
        first_rate_weight=1.05,
        first_rate_sigma=0.04,
    )


def _physical_matrix(
    comp_root: Path,
    u_by_well: dict[str, np.ndarray],
    surfaces: dict[str, dict[str, np.ndarray]],
):
    phys = importlib.import_module("stride_physical_lgb_geo5")
    names = [
        "stride", "stride_abs", "stride_rate", "candidate_tvt_abs", "candidate_u",
        "candidate_u_vs_heel", "md_abs", "md_delta", "md_frac", "md_log", "x_abs",
        "y_abs", "z_abs", "x_delta", "y_delta", "horizontal_delta", "azimuth_sin",
        "azimuth_cos", "z_delta", "z_rate", "local_z_rate", "local_x_rate",
        "local_y_rate", "gr", "gr_m21", "gr_m101", "gr_s21", "gr_s101", "gr_grad",
        "tw_expected_gr", "gr_minus_tw", "abs_gr_minus_tw", "tw_gr_grad", "tw_pos",
        "tw_room_lo", "tw_room_hi", "known_gr_mean", "known_gr_std", "known_cal_sigma",
        "known_tvt_rate", "candidate_vs_z", "known_u_mean", "known_u_std", "known_u_rate",
    ]
    for col in SURFACES:
        names.extend(
            [f"{col}_surface", f"z_minus_{col}", f"candidate_u_minus_{col}",
             f"{col}_rate", f"{col}_surface_uncertainty"]
        )
    for upper, lower in zip(SURFACES[:-1], SURFACES[1:]):
        names.append(f"gap_{upper}_{lower}")

    blocks: list[np.ndarray] = []
    ids: list[str] = []
    slices: dict[str, slice] = {}
    cursor = 0
    for hpath in sorted((comp_root / "test").glob("*__horizontal_well.csv")):
        well = hpath.name.split("__")[0]
        hw = pd.read_csv(hpath)
        tw = pd.read_csv(comp_root / "test" / f"{well}__typewell.csv")
        known = hw["TVT_input"].notna().to_numpy()
        hidden = ~known
        n = int(hidden.sum())
        stride = np.asarray(u_by_well[well], dtype=np.float64)
        if len(stride) != n:
            raise RuntimeError(f"{well}: U-beam length mismatch")
        md = phys.fill(pd.to_numeric(hw["MD"], errors="coerce").to_numpy(), 0.0)
        z = phys.fill(pd.to_numeric(hw["Z"], errors="coerce").to_numpy(), 0.0)
        x = phys.fill(pd.to_numeric(hw["X"], errors="coerce").to_numpy(), 0.0)
        y = phys.fill(pd.to_numeric(hw["Y"], errors="coerce").to_numpy(), 0.0)
        gr = phys.fill(pd.to_numeric(hw["GR"], errors="coerce").to_numpy(), 85.0)
        tvt_in = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(float)
        last_tvt, last_md, last_z = float(tvt_in[known][-1]), float(md[known][-1]), float(z[known][-1])
        last_x, last_y = float(x[known][-1]), float(y[known][-1])
        hmd = md[hidden]
        md_delta = np.maximum(hmd - last_md, 1e-3)
        md_frac = md_delta / max(float(md_delta[-1]), 1.0)
        hx, hy = x[hidden] - last_x, y[hidden] - last_y
        horizontal = np.sqrt(hx * hx + hy * hy)
        horizontal_safe = np.maximum(horizontal, 1e-6)
        tw_tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(float)
        tw_gr = phys.fill(pd.to_numeric(tw["GR"], errors="coerce").to_numpy(), 85.0)
        order = np.argsort(tw_tvt)
        tw_tvt, tw_gr = tw_tvt[order], tw_gr[order]
        tw_tvt, uniq = np.unique(tw_tvt, return_index=True)
        tw_gr = tw_gr[uniq]
        expected_known = np.interp(tvt_in[known], tw_tvt, tw_gr)
        offset = float(np.nanmedian(gr[known] - expected_known))
        tw_cal = tw_gr + offset
        cal_resid = gr[known] - np.interp(tvt_in[known], tw_tvt, tw_cal)
        cal_sigma = float(np.clip(np.nanstd(cal_resid), 8.0, 55.0))
        cand_tvt = last_tvt + stride
        cand_u = cand_tvt + z[hidden]
        known_u = tvt_in[known] + z[known]
        tw_expected = np.interp(cand_tvt, tw_tvt, tw_cal)
        tw_grad = np.interp(cand_tvt, tw_tvt, phys.safe_gradient(tw_cal, tw_tvt))
        hgr = gr[hidden]
        kmd, ktvt = md[known], tvt_in[known]
        tail = kmd >= kmd[-1] - 300.0
        if int(tail.sum()) >= 8:
            known_tvt_rate = float(np.polyfit(kmd[tail], ktvt[tail], 1)[0])
            known_u_rate = float(np.polyfit(kmd[tail], known_u[tail], 1)[0])
        else:
            known_tvt_rate = known_u_rate = 0.0
        tw_span = max(float(tw_tvt[-1] - tw_tvt[0]), 1.0)
        parts = [
            stride, np.abs(stride), phys.safe_gradient(stride, hmd), cand_tvt, cand_u,
            cand_u - float(known_u[-1]), hmd, md_delta, md_frac, np.log1p(md_delta),
            x[hidden], y[hidden], z[hidden], hx, hy, horizontal, hy / horizontal_safe,
            hx / horizontal_safe, -(z[hidden] - last_z), -(z[hidden] - last_z) / md_delta,
            -phys.safe_gradient(z, md)[hidden], phys.safe_gradient(x, md)[hidden],
            phys.safe_gradient(y, md)[hidden], hgr, phys.roll_mean(gr, 21)[hidden],
            phys.roll_mean(gr, 101)[hidden], phys.roll_std(gr, 21)[hidden],
            phys.roll_std(gr, 101)[hidden], phys.safe_gradient(gr, md)[hidden], tw_expected,
            hgr - tw_expected, np.abs(hgr - tw_expected), tw_grad,
            (cand_tvt - tw_tvt[0]) / tw_span, cand_tvt - tw_tvt[0], tw_tvt[-1] - cand_tvt,
            np.full(n, float(np.mean(gr[known]))), np.full(n, float(np.std(gr[known]))),
            np.full(n, cal_sigma), np.full(n, known_tvt_rate), stride + (z[hidden] - last_z),
            np.full(n, float(np.mean(known_u))), np.full(n, float(np.std(known_u))),
            np.full(n, known_u_rate),
        ]
        surface_hidden: dict[str, np.ndarray] = {}
        for col in SURFACES:
            values = surfaces[well][col][hidden]
            surface_hidden[col] = values
            parts.extend(
                [values, z[hidden] - values, cand_u - values,
                 phys.safe_gradient(values, hmd), np.zeros(n)]
            )
        for upper, lower in zip(SURFACES[:-1], SURFACES[1:]):
            parts.append(surface_hidden[upper] - surface_hidden[lower])
        matrix = np.column_stack(parts).astype(np.float32)
        if matrix.shape[1] != len(names) or not np.isfinite(matrix).all():
            raise RuntimeError(f"{well}: bad physical matrix {matrix.shape}")
        blocks.append(matrix)
        hidden_idx = np.flatnonzero(hidden)
        ids.extend([f"{well}_{int(i)}" for i in hidden_idx])
        slices[well] = slice(cursor, cursor + n)
        cursor += n
    return np.vstack(blocks), names, np.asarray(ids), slices


def _robust_project(raw: np.ndarray, comp_root: Path, slices: dict[str, slice]) -> np.ndarray:
    out = np.empty_like(raw, dtype=np.float64)
    for well, sl in slices.items():
        hw = pd.read_csv(comp_root / "test" / f"{well}__horizontal_well.csv", usecols=["Z", "TVT_input"])
        known = hw["TVT_input"].notna().to_numpy()
        hidden = ~known
        z = pd.to_numeric(hw["Z"], errors="coerce").interpolate(limit_direction="both").to_numpy(float)
        dz = z[hidden] - float(z[known][-1])
        n = sl.stop - sl.start
        s = np.linspace(1.0 / n, 1.0, n)
        u = raw[sl] + dz
        coeff = np.polyfit(s, u, 4)
        for _ in range(4):
            resid = u - np.polyval(coeff, s)
            scale = np.median(np.abs(resid)) * 1.4826 + 1e-6
            weight = 1.0 / (1.0 + (resid / (2.0 * scale)) ** 2)
            coeff = np.polyfit(s, u, 4, w=weight)
        projected = np.polyval(coeff, s) - dz
        out[sl] = 0.3 * raw[sl] + 0.7 * projected
    return out


def predict_stride(comp_root: Path, asset_root: Path, target_ids: np.ndarray) -> np.ndarray:
    if str(asset_root) not in sys.path:
        sys.path.insert(0, str(asset_root))
    beam = importlib.import_module("stride_backbone_beam_v4")
    beam.DATA_ROOT = comp_root
    args = _beam_args()
    hpaths = sorted((comp_root / "test").glob("*__horizontal_well.csv"))
    workers = max(
        1,
        min(
            len(hpaths),
            int(os.environ.get("ROGII_STRIDE_WELL_WORKERS", "4")),
        ),
    )

    def decode(hpath: Path):
        well = hpath.name.split("__")[0]
        result = beam.decode_one(well, args)
        if result.ok:
            values = result.post_pred.astype(np.float64)
        else:
            hw = pd.read_csv(hpath, usecols=["TVT_input"])
            values = np.zeros(int(hw["TVT_input"].isna().sum()), dtype=np.float64)
        return well, values, bool(result.ok)

    decode_start = time.perf_counter()
    if workers == 1 or len(hpaths) <= 1:
        decoded = [decode(hpath) for hpath in hpaths]
    else:
        # Compile the Numba beam once before concurrent nogil calls.
        first = decode(hpaths[0])
        with ThreadPoolExecutor(max_workers=workers) as executor:
            rest = list(executor.map(decode, hpaths[1:]))
        decoded = [first] + rest
    u_by_well: dict[str, np.ndarray] = {}
    for well, values, ok in decoded:
        u_by_well[well] = values
        print(f"[STRIDE U] {well}: ok={ok} rows={len(u_by_well[well])}", flush=True)
    print(
        f"[timing][STRIDE] u_beam={time.perf_counter() - decode_start:.3f}s "
        f"workers={workers}",
        flush=True,
    )
    surfaces = _predict_test_surfaces(comp_root, asset_root / "stride_surface_index.npz")
    matrix, names, ids, slices = _physical_matrix(comp_root, u_by_well, surfaces)
    u = np.concatenate([u_by_well[w] for w in sorted(u_by_well)])
    physical = np.zeros(len(matrix), dtype=np.float64)
    lgb_threads = max(1, int(os.environ.get("ROGII_LGB_PRED_THREADS", "4")))
    model_start = time.perf_counter()
    for fold in range(5):
        model = lgb.Booster(model_file=str(asset_root / "stride_models" / f"fold{fold}.txt"))
        if model.feature_name() != names:
            raise RuntimeError(f"STRIDE physical feature schema mismatch fold{fold}")
        physical += u + np.asarray(
            model.predict(matrix, num_threads=lgb_threads), dtype=np.float64
        ) / 5.0
        if fold < 4:
            physical -= u
    print(
        f"[timing][STRIDE] physical_lgb={time.perf_counter() - model_start:.3f}s "
        f"threads={lgb_threads}",
        flush=True,
    )
    # Algebra above computes u + mean(residual) without a second large buffer.
    raw = float(PHYSICAL_WEIGHTS.mean()) * physical + float(U_WEIGHTS.mean()) * u
    projected = _robust_project(raw, comp_root, slices)
    lookup = pd.Series(projected, index=ids.astype(str))
    out = lookup.reindex(target_ids.astype(str)).to_numpy(np.float64)
    if np.isnan(out).any() or not np.isfinite(out).all():
        raise RuntimeError("STRIDE target ID alignment failed")
    print(
        f"[STRIDE] rows={len(out)} mean={out.mean():.6f} std={out.std():.6f} "
        f"wp={PHYSICAL_WEIGHTS.mean():.9f} wu={U_WEIGHTS.mean():.9f}",
        flush=True,
    )
    return out.astype(np.float32)
