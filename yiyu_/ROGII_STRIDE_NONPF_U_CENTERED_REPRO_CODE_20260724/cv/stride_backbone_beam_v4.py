#!/usr/bin/env python3
"""STRIDE §1.1 pure backbone V3: continuous-(TVT) beam over (h_len, rate).

No offset lattice (avoids fake persistence from quantization).
Actions = (h_len, rate); ΔTVT = rate * h_len.
Ingredients only: lognormal length prior, rate persistence, Cauchy GR,
typewell affine reference, whole-sequence beam + cost-weighted consensus.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numba import njit

ROOT = Path(
    os.environ.get("ROGII_ROOT", Path(__file__).resolve().parents[1])
)
DATA_ROOT = Path(
    os.environ.get(
        "ROGII_DATA_ROOT",
        ROOT / "datasets/rogii-wellbore-geology-prediction",
    )
)
DEFAULT_OUT = ROOT / "cv/artifacts/stride_backbone_beam_v4"
INF = 1.0e20


@njit(cache=True, nogil=True)
def _interp1(grid, v, vmin, step):
    i = int((v - vmin) / step)
    if i < 0:
        return grid[0]
    n = len(grid) - 1
    if i >= n:
        return grid[n]
    t = (v - vmin) / step - i
    return grid[i] * (1.0 - t) + grid[i + 1] * t


@njit(cache=True, nogil=True)
def _cauchy_seg(
    start_md,
    start_tvt,
    start_z,
    rate,
    sample_md,
    sample_z,
    sample_gr,
    i0,
    i1,
    tw_gr,
    tw_vmin,
    tw_step,
    gr_sigma,
    avg,
    use_drilled_u,
):
    sig = gr_sigma if gr_sigma > 1e-6 else 1e-6
    acc = 0.0
    n = 0
    for i in range(i0, i1):
        md = sample_md[i]
        tvt = start_tvt + rate * (md - start_md)
        if use_drilled_u:
            # rate is dU/dMD, U = TVT + Z.  Subtracting the actually drilled
            # dZ path centers TVT motion on the well trajectory without using
            # any hidden TVT.
            tvt = tvt - (sample_z[i] - start_z)
        eg = _interp1(tw_gr, tvt, tw_vmin, tw_step)
        r = (sample_gr[i] - eg) / sig
        acc += math.log1p(r * r)
        n += 1
    if n == 0:
        return 0.0
    if avg:
        return acc / n
    return acc


@njit(cache=True, nogil=True)
def _lognormal_len(h, median, sigma):
    h = h if h > 1e-6 else 1e-6
    med = median if median > 1e-6 else 1e-6
    sig = sigma if sigma > 1e-6 else 1e-6
    z = (math.log(h) - math.log(med)) / sig
    return 0.5 * z * z + math.log(h)


@njit(cache=True, nogil=True)
def _searchsorted_right(arr, v):
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] <= v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _beam_decode(
    hidden_md,
    hidden_z,
    sample_md,
    sample_z,
    sample_gr,
    tw_gr,
    tw_vmin,
    tw_step,
    last_md,
    last_tvt,
    last_z,
    h_grid,
    rate_grid,
    init_rates,
    beam_width,
    max_steps,
    len_median,
    len_sigma,
    len_weight,
    persist_weight,
    rate_sigma,
    gr_sigma,
    avg_cauchy,
    min_first_h,
    tvt_bin,
    pos_bin,
    rate_bin,
    adapt_k,
    zero_pull,
    use_drilled_u,
    heel_rate,
    first_rate_weight,
    first_rate_sigma,
):
    n = len(hidden_md)
    bw = beam_width
    pos = np.empty(bw, np.int32)
    tvt = np.empty(bw, np.float64)
    rate = np.empty(bw, np.float64)
    cost = np.empty(bw, np.float64)
    max_seg = max_steps + 2
    path_len = np.zeros(bw, np.int32)
    path_pos = np.full((bw, max_seg), -1, np.int32)
    path_tvt = np.zeros((bw, max_seg), np.float64)

    n_beam = 0
    for ir in range(len(init_rates)):
        if n_beam >= bw:
            break
        pos[n_beam] = -1
        tvt[n_beam] = last_tvt
        rate[n_beam] = init_rates[ir]
        cost[n_beam] = 0.0
        path_len[n_beam] = 0
        n_beam += 1
    if n_beam == 0:
        pos[0] = -1
        tvt[0] = last_tvt
        rate[0] = 0.0
        cost[0] = 0.0
        path_len[0] = 0
        n_beam = 1

    max_cand = bw * len(h_grid) * len(rate_grid) + bw
    c_pos = np.empty(max_cand, np.int32)
    c_tvt = np.empty(max_cand, np.float64)
    c_rate = np.empty(max_cand, np.float64)
    c_cost = np.empty(max_cand, np.float64)
    c_parent = np.empty(max_cand, np.int32)

    for step in range(max_steps):
        done = True
        for b in range(n_beam):
            if pos[b] < n - 1:
                done = False
                break
        if done:
            break

        nc = 0
        for b in range(n_beam):
            if pos[b] >= n - 1:
                if nc < max_cand:
                    c_pos[nc] = pos[b]
                    c_tvt[nc] = tvt[b]
                    c_rate[nc] = rate[b]
                    c_cost[nc] = cost[b]
                    c_parent[nc] = b
                    nc += 1
                continue

            start_pos = pos[b]
            start_md = last_md if start_pos < 0 else hidden_md[start_pos]
            start_tvt = tvt[b]
            start_z = last_z if start_pos < 0 else hidden_z[start_pos]
            prev_rate = rate[b]
            is_first = start_pos < 0

            for hi in range(len(h_grid)):
                h_len = h_grid[hi]
                if is_first and h_len + 1e-9 < min_first_h:
                    continue
                target_md = start_md + h_len
                # end_pos = rightmost with md <= target
                left = start_pos + 1
                if left < 0:
                    left = 0
                if left > n - 1:
                    left = n - 1
                lo = left
                hi2 = n
                while lo < hi2:
                    mid = (lo + hi2) // 2
                    if hidden_md[mid] <= target_md:
                        lo = mid + 1
                    else:
                        hi2 = mid
                end_pos = lo - 1
                if end_pos <= start_pos:
                    end_pos = start_pos + 1
                if end_pos > n - 1:
                    end_pos = n - 1
                end_md = hidden_md[end_pos]
                actual_h = end_md - start_md
                if actual_h < 1.0:
                    actual_h = 1.0
                len_cost = len_weight * _lognormal_len(actual_h, len_median, len_sigma)

                # sample index range in (start_md, end_md]
                i0 = _searchsorted_right(sample_md, start_md)
                i1 = _searchsorted_right(sample_md, end_md)

                # score all rates first for adaptive persist
                n_r = len(rate_grid)
                gr_costs = np.empty(n_r, np.float64)
                best_gr = 1.0e300
                second_gr = 1.0e300
                for ri in range(n_r):
                    rr = rate_grid[ri]
                    end_tvt = start_tvt + rr * actual_h
                    if use_drilled_u:
                        end_tvt = end_tvt - (hidden_z[end_pos] - start_z)
                    tw_vmax = tw_vmin + tw_step * (len(tw_gr) - 1)
                    if end_tvt < tw_vmin or end_tvt > tw_vmax:
                        gr_costs[ri] = INF
                        continue
                    gr_costs[ri] = _cauchy_seg(
                        start_md,
                        start_tvt,
                        start_z,
                        rr,
                        sample_md,
                        sample_z,
                        sample_gr,
                        i0,
                        i1,
                        tw_gr,
                        tw_vmin,
                        tw_step,
                        gr_sigma,
                        avg_cauchy,
                        use_drilled_u,
                    )
                    if gr_costs[ri] < best_gr:
                        second_gr = best_gr
                        best_gr = gr_costs[ri]
                    elif gr_costs[ri] < second_gr:
                        second_gr = gr_costs[ri]
                margin = second_gr - best_gr
                if margin < 0.0:
                    margin = 0.0
                # large GR margin -> weaker persist (allow turn)
                pw = persist_weight / (1.0 + adapt_k * margin)
                # first step: even weaker persist toward 0 already via init seeds
                if is_first:
                    pw = pw * 0.35
                # growing soft pull to flat later in the well
                zp = zero_pull * (1.0 + 0.15 * float(step))

                for ri in range(n_r):
                    rr = rate_grid[ri]
                    end_tvt = start_tvt + rr * actual_h
                    if use_drilled_u:
                        end_tvt = end_tvt - (hidden_z[end_pos] - start_z)
                    gr_cost = gr_costs[ri]
                    if gr_cost >= INF * 0.5:
                        continue
                    if is_first and first_rate_weight > 0.0:
                        # The writeup has an explicit p(h_len_1, deltaTVT_1).
                        # Without this term, the bank of initial-rate seeds
                        # lets almost any first action evade persistence.
                        fs = (
                            first_rate_sigma
                            if first_rate_sigma > 1e-6
                            else 1e-6
                        )
                        dr = (rr - heel_rate) / fs
                        persist = first_rate_weight * math.log1p(dr * dr)
                    else:
                        dr = (rr - prev_rate) / (
                            rate_sigma if rate_sigma > 1e-6 else 1e-6
                        )
                        persist = pw * math.log1p(dr * dr)
                    zpull = zp * math.log1p((rr / (rate_sigma if rate_sigma > 1e-6 else 1e-6)) ** 2)
                    total = cost[b] + gr_cost + persist + len_cost + zpull
                    if nc < max_cand:
                        c_pos[nc] = end_pos
                        c_tvt[nc] = end_tvt
                        c_rate[nc] = rr
                        c_cost[nc] = total
                        c_parent[nc] = b
                        nc += 1

        if nc == 0:
            break

        order = np.argsort(c_cost[:nc])
        selected = np.empty(bw, np.int32)
        nsel = 0
        seen_p = np.empty(bw * 4, np.int32)
        seen_t = np.empty(bw * 4, np.int32)
        seen_r = np.empty(bw * 4, np.int32)
        nseen = 0
        for oi in range(nc):
            ix = order[oi]
            key_p = c_pos[ix] // pos_bin
            key_t = int(math.floor(c_tvt[ix] / tvt_bin + 0.5))
            key_r = int(math.floor(c_rate[ix] / rate_bin + 0.5))
            dup = False
            for s in range(nseen):
                if seen_p[s] == key_p and seen_t[s] == key_t and seen_r[s] == key_r:
                    dup = True
                    break
            if dup:
                continue
            if nseen < len(seen_p):
                seen_p[nseen] = key_p
                seen_t[nseen] = key_t
                seen_r[nseen] = key_r
                nseen += 1
            selected[nsel] = ix
            nsel += 1
            if nsel >= bw:
                break
        if nsel < bw:
            have = np.zeros(nc, np.uint8)
            for i in range(nsel):
                have[selected[i]] = 1
            for oi in range(nc):
                ix = order[oi]
                if have[ix] == 0:
                    selected[nsel] = ix
                    nsel += 1
                    if nsel >= bw:
                        break

        new_pos = np.empty(bw, np.int32)
        new_tvt = np.empty(bw, np.float64)
        new_rate = np.empty(bw, np.float64)
        new_cost = np.empty(bw, np.float64)
        new_path_len = np.zeros(bw, np.int32)
        new_path_pos = np.full((bw, max_seg), -1, np.int32)
        new_path_tvt = np.zeros((bw, max_seg), np.float64)
        for i in range(nsel):
            ix = selected[i]
            parent = c_parent[ix]
            new_pos[i] = c_pos[ix]
            new_tvt[i] = c_tvt[ix]
            new_rate[i] = c_rate[ix]
            new_cost[i] = c_cost[ix]
            plen = path_len[parent]
            for k in range(plen):
                new_path_pos[i, k] = path_pos[parent, k]
                new_path_tvt[i, k] = path_tvt[parent, k]
            if plen < max_seg:
                new_path_pos[i, plen] = c_pos[ix]
                new_path_tvt[i, plen] = c_tvt[ix]
                new_path_len[i] = plen + 1
            else:
                new_path_len[i] = plen
        pos = new_pos
        tvt = new_tvt
        rate = new_rate
        cost = new_cost
        path_len = new_path_len
        path_pos = new_path_pos
        path_tvt = new_path_tvt
        n_beam = nsel

    order = np.argsort(cost[:n_beam])
    top_k = n_beam
    out_cost = np.empty(top_k, np.float64)
    out_path_len = np.empty(top_k, np.int32)
    out_path_pos = np.full((top_k, max_seg), -1, np.int32)
    out_path_tvt = np.zeros((top_k, max_seg), np.float64)
    for i in range(top_k):
        b = order[i]
        out_cost[i] = cost[b]
        out_path_len[i] = path_len[b]
        for k in range(path_len[b]):
            out_path_pos[i, k] = path_pos[b, k]
            out_path_tvt[i, k] = path_tvt[b, k]
    return out_cost, out_path_len, out_path_pos, out_path_tvt


def fill_series(x, fallback=0.0):
    s = pd.Series(np.asarray(x, dtype=np.float64))
    return s.interpolate(limit_direction="both").bfill().ffill().fillna(float(fallback)).to_numpy(np.float64)


def moving_mean_edge(x, w):
    arr = np.asarray(x, dtype=np.float64)
    k = int(w)
    if k <= 1 or len(arr) == 0:
        return arr.copy()
    if k % 2 == 0:
        k += 1
    k = min(k, len(arr) if len(arr) % 2 == 1 else max(1, len(arr) - 1))
    if k <= 1:
        return arr.copy()
    pad = k // 2
    return np.convolve(np.pad(arr, (pad, pad), mode="edge"), np.ones(k) / k, mode="valid")


def prep_typewell(tw, gr_window):
    tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float64)
    gr = fill_series(pd.to_numeric(tw["GR"], errors="coerce"), 85.0)
    m = np.isfinite(tvt) & np.isfinite(gr)
    tvt, gr = tvt[m], gr[m]
    if len(tvt) < 2:
        return np.array([0.0, 1.0]), np.array([85.0, 85.0])
    order = np.argsort(tvt)
    tvt, gr = tvt[order], gr[order]
    uniq, idx = np.unique(tvt, return_index=True)
    gr = gr[idx]
    if int(gr_window) > 1:
        gr = moving_mean_edge(gr, int(gr_window))
    return uniq.astype(np.float64), gr.astype(np.float64)


def tw_grid(tw_tvt, tw_gr, step=0.25):
    vmin = float(tw_tvt[0])
    vmax = float(tw_tvt[-1])
    grid = np.arange(vmin, vmax + 0.5 * step, step, dtype=np.float64)
    return np.interp(grid, tw_tvt, tw_gr).astype(np.float64), vmin, float(step)


def fit_affine(known_tvt, known_gr, tw_tvt, tw_gr):
    m = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if int(m.sum()) < 16:
        return 1.0, 0.0, 30.0
    x = np.interp(known_tvt[m], tw_tvt, tw_gr)
    y = known_gr[m]
    v = np.isfinite(x) & np.isfinite(y)
    x, y = x[v], y[v]
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        b = float(np.nanmedian(y - x)) if len(x) else 0.0
        resid = y - (x + b) if len(x) else np.array([30.0])
        return 1.0, b, float(np.clip(np.nanstd(resid), 8.0, 55.0))
    a, b = np.polyfit(x, y, 1)
    for _ in range(2):
        resid = y - (a * x + b)
        med = float(np.nanmedian(resid))
        mad = float(np.nanmedian(np.abs(resid - med))) + 1e-6
        keep = np.abs(resid - med) < 4.0 * 1.4826 * mad
        if int(keep.sum()) < 16:
            break
        x, y = x[keep], y[keep]
        a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    return float(np.clip(a, 0.35, 2.5)), float(b), float(np.clip(np.nanstd(resid), 8.0, 55.0))


def estimate_init_rate(md, tvt, tail, clamp):
    md = np.asarray(md, dtype=np.float64)
    tvt = np.asarray(tvt, dtype=np.float64)
    m = np.isfinite(md) & np.isfinite(tvt)
    md, tvt = md[m], tvt[m]
    if len(md) < 8:
        return 0.0
    n = min(int(tail), len(md))
    md, tvt = md[-n:], tvt[-n:]
    x = md - md[0]
    if float(np.nanmax(x)) <= 1e-6:
        return 0.0
    try:
        slope = float(np.polyfit(x, tvt, 1)[0])
    except Exception:
        slope = 0.0
    return float(np.clip(slope, -abs(float(clamp)), abs(float(clamp))))


def diagnose(wells, truth, pred):
    work = pd.DataFrame({"well": wells.astype(str), "truth": truth, "pred": pred})
    mean = work.groupby("well", sort=False)[["truth", "pred"]].transform("mean")
    t0 = work["truth"].to_numpy(np.float64) - mean["truth"].to_numpy(np.float64)
    p0 = work["pred"].to_numpy(np.float64) - mean["pred"].to_numpy(np.float64)
    return {
        "rmse": float(np.sqrt(np.mean((work["truth"] - work["pred"]) ** 2))),
        "level_resid": float(np.sqrt(np.mean((mean["truth"] - mean["pred"]) ** 2))),
        "swing_resid": float(np.sqrt(np.mean((t0 - p0) ** 2))),
        "n_rows": int(len(work)),
        "n_wells": int(work["well"].nunique()),
    }


def interp_path(hidden_md, last_md, last_tvt, ends_p, ends_t):
    xs = [float(last_md)]
    ys = [float(last_tvt)]
    for p, t in zip(ends_p, ends_t):
        if int(p) < 0:
            continue
        xs.append(float(hidden_md[int(p)]))
        ys.append(float(t))
    if len(xs) == 1:
        return np.full(len(hidden_md), last_tvt, np.float64)
    return np.interp(hidden_md, np.asarray(xs), np.asarray(ys))


@dataclass
class WellResult:
    well: str
    ok: bool
    reason: str
    n_hidden: int
    truth: np.ndarray
    map_pred: np.ndarray
    post_pred: np.ndarray
    cost: float
    init_rate: float


def decode_one(well, args):
    hpath = DATA_ROOT / args.split / f"{well}__horizontal_well.csv"
    twpath = DATA_ROOT / args.split / f"{well}__typewell.csv"
    z = np.zeros(0, np.float32)
    if not hpath.exists() or not twpath.exists():
        return WellResult(well, False, "missing", 0, z, z, z, np.nan, np.nan)
    hw = pd.read_csv(hpath)
    tw = pd.read_csv(twpath)
    known = hw["TVT_input"].notna().to_numpy()
    hidden = ~known
    if int(hidden.sum()) < 8 or int(known.sum()) < 16:
        return WellResult(well, False, "short", int(hidden.sum()), z, z, z, np.nan, np.nan)

    md = pd.to_numeric(hw["MD"], errors="coerce").to_numpy(np.float64)
    z_path = fill_series(pd.to_numeric(hw["Z"], errors="coerce"), 0.0)
    gr = fill_series(pd.to_numeric(hw["GR"], errors="coerce"), 85.0)
    if args.gr_window > 1:
        gr = moving_mean_edge(gr, args.gr_window)
    known_tvt = pd.to_numeric(hw["TVT_input"], errors="coerce").to_numpy(np.float64)[known]
    known_md = md[known]
    known_z = z_path[known]
    known_gr = gr[known]
    hidden_md = md[hidden]
    hidden_z = z_path[hidden]
    hidden_gr = gr[hidden]
    tw_tvt, tw_gr = prep_typewell(tw, args.tw_gr_window)
    a, b, sigma = fit_affine(known_tvt, known_gr, tw_tvt, tw_gr)
    if bool(getattr(args, "offset_cal", False)):
        x = np.interp(known_tvt, tw_tvt, tw_gr)
        b = float(np.nanmedian(known_gr - x))
        a = 1.0
        sigma = float(np.clip(np.nanstd(known_gr - (x + b)), 8.0, 55.0))
    tw_gr_cal = a * tw_gr + b
    tw_g, tw_vmin, tw_step = tw_grid(tw_tvt, tw_gr_cal, step=float(args.tw_step))
    last_md = float(known_md[-1])
    last_tvt = float(known_tvt[-1])
    last_z = float(known_z[-1])
    trend_target = (
        known_tvt + known_z if bool(args.use_drilled_u) else known_tvt
    )
    init_rate = estimate_init_rate(
        known_md, trend_target, args.trend_tail, args.init_rate_clamp
    )

    h_grid = np.asarray([float(x) for x in str(args.h_grid).split(",") if x.strip()], dtype=np.float64)
    rate_grid = np.arange(args.rate_min, args.rate_max + 0.5 * args.rate_step, args.rate_step, dtype=np.float64)
    seeds = [0.0]
    for d in (-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03, 0.04, -0.04):
        seeds.append(float(np.clip(d, args.rate_min, args.rate_max)))
    if abs(init_rate) > 1e-6:
        seeds.append(float(np.clip(0.5 * init_rate, args.rate_min, args.rate_max)))
    init_rates = np.unique(np.asarray(seeds, dtype=np.float64))

    stride = max(1, int(args.like_stride))
    idx = np.unique(np.concatenate([np.arange(0, len(hidden_md), stride), [len(hidden_md) - 1]]))
    sample_md = hidden_md[idx]
    sample_z = hidden_z[idx]
    sample_gr = hidden_gr[idx]
    gr_sigma = float(args.gr_sigma) if args.gr_sigma > 0 else float(sigma)

    costs, path_len, path_pos, path_tvt = _beam_decode(
        hidden_md.astype(np.float64),
        hidden_z.astype(np.float64),
        sample_md.astype(np.float64),
        sample_z.astype(np.float64),
        sample_gr.astype(np.float64),
        tw_g,
        float(tw_vmin),
        float(tw_step),
        float(last_md),
        float(last_tvt),
        float(last_z),
        h_grid,
        rate_grid,
        init_rates,
        int(args.beam_width),
        int(args.max_steps),
        float(args.len_median),
        float(args.len_sigma),
        float(args.len_weight),
        float(args.persist_weight),
        float(args.rate_sigma),
        float(gr_sigma),
        bool(args.avg_cauchy),
        float(args.min_first_h),
        float(args.tvt_bin),
        int(args.pos_bin),
        float(args.rate_bin),
        float(args.adapt_k),
        float(args.zero_pull),
        bool(args.use_drilled_u),
        float(init_rate),
        float(args.first_rate_weight),
        float(args.first_rate_sigma),
    )

    paths = []
    for i in range(len(costs)):
        plen = int(path_len[i])
        paths.append(interp_path(hidden_md, last_md, last_tvt, path_pos[i, :plen], path_tvt[i, :plen]))
    paths_arr = np.vstack(paths)
    map_abs = paths_arr[0]
    zc = -(costs - costs.min()) / max(float(args.post_temp), 1e-6)
    zc = zc - zc.max()
    w = np.exp(zc)
    w = w / max(w.sum(), 1e-12)
    post_abs = (w[:, None] * paths_arr).sum(0)

    if "TVT" in hw.columns:
        truth_abs = pd.to_numeric(hw.loc[hidden, "TVT"], errors="coerce").to_numpy(np.float64)
        truth = (truth_abs - last_tvt).astype(np.float32)
    else:
        truth = np.full(len(hidden_md), np.nan, np.float32)

    return WellResult(
        well=well,
        ok=True,
        reason="ok",
        n_hidden=len(hidden_md),
        truth=truth,
        map_pred=(map_abs - last_tvt).astype(np.float32),
        post_pred=(post_abs - last_tvt).astype(np.float32),
        cost=float(costs[0]),
        init_rate=float(init_rate),
    )


def flatten(results, key):
    wells, truth, pred = [], [], []
    for r in results:
        if not r.ok or len(r.truth) == 0 or not np.isfinite(r.truth).any():
            continue
        p = r.map_pred if key == "map" else r.post_pred
        wells.append(np.full(len(r.truth), r.well, dtype=object))
        truth.append(r.truth.astype(np.float64))
        pred.append(p.astype(np.float64))
    if not wells:
        return np.array([]), np.array([]), np.array([])
    return np.concatenate(wells), np.concatenate(truth), np.concatenate(pred)


def run(args):
    out = Path(args.out_dir) / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))
    wells = sorted(p.name.split("__")[0] for p in (DATA_ROOT / args.split).glob("*__horizontal_well.csv"))
    if args.max_wells > 0:
        wells = wells[: args.max_wells]
    print(f"BEAM V3 wells={len(wells)} jobs={args.n_jobs} out={out}", flush=True)
    print("config:", json.dumps(vars(args), sort_keys=True, default=str), flush=True)
    _ = decode_one(wells[0], args)
    t0 = time.time()
    if args.n_jobs == 1:
        results = [decode_one(w, args) for w in wells]
    else:
        results = Parallel(n_jobs=args.n_jobs, backend=args.backend, verbose=args.joblib_verbose)(
            delayed(decode_one)(w, args) for w in wells
        )
    print(f"decoded {len(results)} in {time.time() - t0:.1f}s", flush=True)

    rows = []
    caches = {}
    for key in ["map", "post"]:
        w, y, p = flatten(results, key)
        if len(w) == 0:
            continue
        d = diagnose(w, y, p)
        rows.append({"name": key, **d})
        caches[key] = (w, y, p)
        print(f"{key}: rmse={d['rmse']:.4f} level={d['level_resid']:.4f} swing={d['swing_resid']:.4f}", flush=True)
    if "map" in caches and "post" in caches:
        mw, my, mp = caches["map"]
        _, _, pp = caches["post"]
        for a in [0.05, 0.1, 0.15, 0.25, 0.35]:
            blend = (1 - a) * pp + a * mp
            d = diagnose(mw, my, blend)
            name = f"blend_a{a:g}"
            rows.append({"name": name, **d})
            caches[name] = (mw, my, blend)
            print(f"{name}: rmse={d['rmse']:.4f} level={d['level_resid']:.4f} swing={d['swing_resid']:.4f}", flush=True)

    summary = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    summary.to_csv(out / "summary.csv", index=False)
    best = summary.iloc[0]
    best_key = str(best["name"])
    w, y, p = caches[best_key]
    np.savez_compressed(out / "oof_best.npz", wells=w, truth=y, pred=p, key=best_key)
    print(f"BEST {best_key} pooled_rmse={best['rmse']:.4f} -> {out}", flush=True)
    print(summary.to_string(index=False), flush=True)
    return float(best["rmse"]), out


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--tag", default="beam")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--backend", default="threading")
    ap.add_argument("--joblib-verbose", type=int, default=0)
    ap.add_argument("--h-grid", default="320,480,640,800,960")
    ap.add_argument("--min-first-h", type=float, default=640.0)
    ap.add_argument("--rate-min", type=float, default=-0.05)
    ap.add_argument("--rate-max", type=float, default=0.05)
    ap.add_argument("--rate-step", type=float, default=0.005)
    ap.add_argument("--beam-width", type=int, default=96)
    ap.add_argument("--max-steps", type=int, default=48)
    ap.add_argument("--like-stride", type=int, default=12)
    ap.add_argument("--tw-step", type=float, default=0.25)
    ap.add_argument("--gr-window", type=int, default=5)
    ap.add_argument("--tw-gr-window", type=int, default=5)
    ap.add_argument("--gr-sigma", type=float, default=22.0)
    ap.add_argument("--len-median", type=float, default=640.0)
    ap.add_argument("--len-sigma", type=float, default=0.55)
    ap.add_argument("--len-weight", type=float, default=0.8)
    ap.add_argument("--persist-weight", type=float, default=3.0)
    ap.add_argument("--rate-sigma", type=float, default=0.012)
    ap.add_argument("--trend-tail", type=int, default=300)
    ap.add_argument("--init-rate-clamp", type=float, default=0.04)
    ap.add_argument("--post-temp", type=float, default=18.0)
    ap.add_argument("--tvt-bin", type=float, default=2.0)
    ap.add_argument("--pos-bin", type=int, default=48)
    ap.add_argument("--rate-bin", type=float, default=0.005)
    ap.add_argument("--adapt-k", type=float, default=8.0, help="GR margin -> weaker persist")
    ap.add_argument("--zero-pull", type=float, default=0.4, help="soft pull rates to 0, grows with step")
    ap.add_argument("--offset-cal", action="store_true", default=True)
    ap.add_argument("--no-offset-cal", action="store_false", dest="offset_cal")
    ap.add_argument("--avg-cauchy", action="store_true", default=True)
    ap.add_argument("--no-avg-cauchy", action="store_false", dest="avg_cauchy")
    ap.add_argument(
        "--use-drilled-u",
        action="store_true",
        help=(
            "decode actions as dU/dMD for U=TVT+Z, so the actual Z trajectory "
            "centers TVT motion and persistence"
        ),
    )
    ap.add_argument(
        "--first-rate-weight",
        type=float,
        default=0.0,
        help="explicit Cauchy prior weight for the first action rate",
    )
    ap.add_argument(
        "--first-rate-sigma",
        type=float,
        default=0.04,
        help="Cauchy scale of first action rate around the visible heel U-rate",
    )
    return ap


if __name__ == "__main__":
    run(build_argparser().parse_args())
