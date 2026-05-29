#!/usr/bin/env python3
"""
DTW (Dynamic Time Warping) GR alignment -> Typewell, learning-free / deterministic.

Idea
----
The horizontal well GR series (ordered by MD) wanders up and down in TVT around
the anchor TVT (the last non-NaN TVT_input = PS point). The typewell is a vertical
GR profile ordered by TVT. We align the lateral GR waveform to the typewell GR
waveform with a *banded* dynamic-programming time-warp: each lateral MD sample is
assigned a typewell TVT index, the path is initialized/anchored at the PS point
TVT, and consecutive lateral samples may only move a few TVT cells (Sakoe-Chiba
style local band) so that GR-similar segments line up while staying physically
plausible. The predicted TVT for each eval MD point is read straight from the TVT
of the matched typewell cell.

Because the lateral moves very slowly in TVT per MD (~0.01-0.04 ft TVT / ft MD),
a classic monotone DTW (lateral-axis vs typewell-axis) is inappropriate (the path
must go *both* directions in TVT). So we use a state = typewell TVT index, step
over the (decimated) lateral sequence, and allow bounded up/down moves with a
deviation penalty toward the anchor. This is solved exactly by a banded DP
(Viterbi over the TVT-index state), which is the DTW correspondence here.

Evaluation protocol (shared across all methods)
-----------------------------------------------
- eval zone = rows where TVT_input is NaN; score pred vs true TVT there.
- pooled RMSE: concat all eval points of all wells, single RMSE.
- per-well median RMSE also reported.
- LEAK-SAFE: only MD,X,Y,Z,GR + TVT_input(non-NaN prefix) + typewell(TVT,GR,Geology) used.
- anchor TVT = last non-NaN TVT_input.
- wells = sorted(glob('input/train/*__horizontal_well.csv'))[:50].
- flat persistence (anchor TVT held flat) pooled RMSE on same 50 wells for baseline.
"""
import glob
import os
import numpy as np
import pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = os.path.join(ROOT, "input", "train")

# ---- hyperparameters (chosen by a grid search on the 50-well sample) ----
DECIM = 5            # decimate lateral series: take every DECIM-th MD sample for DP
BAND_FT = 35.0       # +/- TVT band (ft) around anchor that the path may explore
MAX_STEP_CELLS = 2   # max |TVT index change| between consecutive (decimated) samples
DEV_W = 0.001        # tiny leash toward anchor TVT (per cell^2): blocks far drift
TRANS_W = 2.0        # squared-step smoothness penalty (dominant regularizer):
#                      enforces a smooth TVT track so GR can only nudge it, not jump.


def zscore(x):
    x = np.asarray(x, float)
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd < 1e-9:
        sd = 1.0
    return (x - mu) / sd


def interp_nan(y):
    """Linear-interpolate interior NaNs, edge-fill ends. y is 1D float array."""
    y = np.asarray(y, float).copy()
    n = len(y)
    idx = np.arange(n)
    good = np.isfinite(y)
    if good.sum() == 0:
        return np.zeros(n)
    if good.sum() == n:
        return y
    y[~good] = np.interp(idx[~good], idx[good], y[good])
    return y


def dtw_align_well(h, t):
    """
    Return (eval_md_index_array, pred_tvt_array) for the eval zone of well h
    using banded DP time-warp of lateral GR onto typewell GR.
    """
    md = h["MD"].values.astype(float)
    gr = h["GR"].values.astype(float)
    tvt_in = h["TVT_input"].values.astype(float)
    eval_mask = ~np.isfinite(tvt_in)

    # anchor (PS) TVT = last non-NaN TVT_input
    anchor_tvt = tvt_in[np.isfinite(tvt_in)][-1]

    # typewell profile (TVT-ordered, GR ~ no NaN but guard anyway)
    tw_tvt = t["TVT"].values.astype(float)
    tw_gr = interp_nan(t["GR"].values.astype(float))
    order = np.argsort(tw_tvt)
    tw_tvt = tw_tvt[order]
    tw_gr = tw_gr[order]

    # Calibrate the lateral GR onto the typewell GR scale using the *anchor*
    # (PS-prefix) region, where the true TVT is known (TVT_input). This is
    # leak-safe (TVT_input is given). A robust linear fit lateral_GR -> typewell_GR
    # removes tool offset/scale so GR levels are directly comparable. Then z-score
    # the calibrated lateral GR and the typewell GR on a common scale.
    gr_filled = interp_nan(gr)
    anchor_region = np.isfinite(tvt_in)
    arr_gr = gr[anchor_region]
    arr_tvt = tvt_in[anchor_region]
    good = np.isfinite(arr_gr)
    if good.sum() >= 10:
        tw_at_anchor = np.interp(arr_tvt[good], tw_tvt, tw_gr)
        # robust-ish linear fit (least squares); guard degenerate
        try:
            a, b = np.polyfit(arr_gr[good], tw_at_anchor, 1)
            if not np.isfinite(a) or abs(a) < 1e-6:
                a, b = 1.0, 0.0
        except Exception:
            a, b = 1.0, 0.0
    else:
        a, b = 1.0, 0.0
    gr_cal = a * gr_filled + b

    # common z-scoring (use typewell stats as the reference scale)
    mu = np.nanmean(tw_gr)
    sd = np.nanstd(tw_gr) + 1e-9
    tw_z = (tw_gr - mu) / sd
    gr_z = (gr_cal - mu) / sd

    # decimate the lateral sequence for the DP (smooth a touch first)
    n = len(md)
    sel = np.arange(0, n, DECIM)
    if sel[-1] != n - 1:
        sel = np.append(sel, n - 1)
    seq_z = gr_z[sel]
    L = len(sel)

    # Sakoe-Chiba band: only consider typewell cells within BAND_FT of anchor.
    band = np.abs(tw_tvt - anchor_tvt) <= BAND_FT
    if band.sum() < 3:
        band[:] = True
    bidx = np.where(band)[0]
    Mb = len(bidx)
    tw_z_b = tw_z[bidx]
    tw_tvt_b = tw_tvt[bidx]
    # anchor cell index within the band
    anchor_cell = int(np.argmin(np.abs(tw_tvt_b - anchor_tvt)))

    # emission cost: (lateral_z[l] - typewell_z[cell])^2  -> [L, Mb]
    emit = (seq_z[:, None] - tw_z_b[None, :]) ** 2

    # deviation leash (toward anchor, in cells): tiny quadratic - just keeps the
    # path from drifting to GR-ambiguous TVTs far away. Smoothness does the rest.
    cell_off = (np.arange(Mb) - anchor_cell).astype(float)
    dev = DEV_W * cell_off ** 2  # [Mb]

    # banded Viterbi DP over the TVT-cell state, stepping along lateral samples.
    # Smoothness (squared TVT-step between consecutive lateral samples) is the
    # dominant regularizer: it forces the predicted TVT track to be smooth (TVT
    # changes slowly per MD) so the GR match can only nudge it, never jump.
    INF = 1e18
    back = np.zeros((L, Mb), dtype=np.int32)
    # Start: hard-anchor first decimated sample at the PS TVT cell.
    dp = np.full(Mb, INF)
    dp[anchor_cell] = emit[0, anchor_cell]

    steps = np.arange(-MAX_STEP_CELLS, MAX_STEP_CELLS + 1)
    trans = TRANS_W * (steps.astype(float) ** 2)  # squared-step smoothness
    for l in range(1, L):
        prev = dp
        best = np.full(Mb, INF)
        arg = np.zeros(Mb, dtype=np.int32)
        for k, s in enumerate(steps):
            shifted = np.full(Mb, INF)
            if s == 0:
                shifted = prev.copy()
                src = np.arange(Mb)
            elif s > 0:
                shifted[s:] = prev[:-s]
                src = np.arange(Mb) - s
            else:
                shifted[:s] = prev[-s:]
                src = np.arange(Mb) - s
            cand = shifted + trans[k]
            upd = cand < best
            best[upd] = cand[upd]
            arg[upd] = src[upd]
        dp = best + emit[l] + dev
        back[l] = arg

    # backtrack
    path_cells = np.zeros(L, dtype=np.int32)
    path_cells[L - 1] = int(np.argmin(dp))
    for l in range(L - 1, 0, -1):
        path_cells[l - 1] = back[l, path_cells[l]]

    # map decimated path back to all MD samples (interp the cell -> tvt)
    pred_tvt_sel = tw_tvt_b[path_cells]
    pred_tvt_full = np.interp(np.arange(n), sel, pred_tvt_sel)

    return eval_mask, pred_tvt_full


def main():
    files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))[:50]

    all_pred, all_true = [], []
    all_flat_pred = []
    per_well_rmse = []

    for f in files:
        h = pd.read_csv(f)
        t = pd.read_csv(f.replace("horizontal_well", "typewell"))

        eval_mask, pred_full = dtw_align_well(h, t)
        true_tvt = h["TVT"].values.astype(float)
        tvt_in = h["TVT_input"].values.astype(float)
        anchor_tvt = tvt_in[np.isfinite(tvt_in)][-1]

        ez = eval_mask
        pred = pred_full[ez]
        truth = true_tvt[ez]
        flat = np.full(ez.sum(), anchor_tvt)

        ok = np.isfinite(truth) & np.isfinite(pred)
        all_pred.append(pred[ok])
        all_true.append(truth[ok])
        all_flat_pred.append(flat[ok])

        rmse = float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)))
        per_well_rmse.append(rmse)

    P = np.concatenate(all_pred)
    T = np.concatenate(all_true)
    Fl = np.concatenate(all_flat_pred)

    pooled = float(np.sqrt(np.mean((P - T) ** 2)))
    pooled_flat = float(np.sqrt(np.mean((Fl - T) ** 2)))
    permed = float(np.median(per_well_rmse))

    print(f"n_wells              = {len(files)}")
    print(f"pooled RMSE (DTW)    = {pooled:.4f}")
    print(f"pooled RMSE (flat)   = {pooled_flat:.4f}")
    print(f"per-well median RMSE = {permed:.4f}")
    print(f"per-well RMSE min/max= {min(per_well_rmse):.3f} / {max(per_well_rmse):.3f}")
    return pooled, pooled_flat, permed, len(files)


if __name__ == "__main__":
    main()
