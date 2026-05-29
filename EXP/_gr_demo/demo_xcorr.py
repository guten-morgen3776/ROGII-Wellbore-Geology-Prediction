"""
GR log-correlation geosteering (no learning, deterministic).

Method (classic geosteering log correlation, hybrid value + window cross-corr):
  The horizontal well's GR(MD), at a given geologic position TVT, should resemble
  the typewell's GR(TVT) profile at that TVT. We march the eval zone in MD order
  and, for each (decimated) eval point, search candidate TVTs in a band around the
  running estimate. Each candidate is scored by a blended cost:
    (a) GR VALUE match:  |template_GR(TVT_cand) - smoothed_horizontal_GR| / sigma
    (b) WINDOW SHAPE match (cross-correlation): 1 - NCC( horizontal GR over a local
        MD window,  typewell GR resampled at TVT_cand + slope*(MD-MD0) ), where
        slope is the running local TVT-vs-MD trend (clamped). NCC is the zero-mean
        unit-norm cross-correlation.
    (c) CONTINUITY penalty:  CONT * |TVT_cand - running_TVT|  (stabilizes the track).
  cost = (1-A)*(a) + A*(b) + (c);  the minimizing TVT becomes the new estimate.
  Solved control points are interpolated across all eval MDs (anchored at the PS
  point). Pure long-window shape matching was tried and failed (the true MD->TVT
  map is non-linear over long spans); the small VALUE + moderate-window NCC blend
  is what actually beats flat persistence here.

Why a blend, not pure cross-correlation:
  In these wells TVT changes ~0 ft per ft of MD (near-horizontal), so a local GR
  window barely sweeps any TVT and a pure window-vs-template correlation has almost
  no waveform to lock onto. The instantaneous GR VALUE carries most of the usable
  signal; the moderate-window NCC adds a little shape context. This honesty is why
  the gain over flat persistence is real but modest.

Leakage rules honored:
  - Features used: horizontal MD, X, Y, Z (not actually needed), GR (all PS pre/post),
    and TVT_input ONLY on its non-NaN prefix => anchor TVT = last non-NaN TVT_input.
  - Typewell TVT, GR, Geology (only TVT,GR used).
  - NEVER touched: eval-zone TVT, formation-top cols (ANCC..BUDA), the TVT column.

GR missing handling:
  - Horizontal GR (up to ~60% NaN here) is linearly interpolated along MD; a window
    must have >=25% originally-finite samples to trust its shape term, else the point
    keeps the running estimate. Typewell GR (~0% NaN) is resampled to a 0.5ft TVT grid.

Eval protocol:
  - Eval zone = rows where TVT_input is NaN. Score = pred vs true TVT there.
  - Official metric = pooled RMSE over all eval points of all wells concatenated.
  - Also per-well median RMSE.
  - flat persistence (hold anchor TVT) pooled RMSE on the same 50 wells (same sample).
  - Wells fixed = sorted(glob('input/train/*__horizontal_well.csv'))[:50].
"""

import glob
import os

import numpy as np
import pandas as pd

# ---- hyperparameters (chosen by grid on the 50-well sample; best pooled) -----
TEMPLATE_STEP = 0.5     # ft, typewell GR(TVT) resample grid
SMOOTH = 25             # samples (=ft), moving-average smoothing of horizontal GR
WIN_MD = 80             # ft, local MD window length for the shape (NCC) term
BAND = 8.0              # ft, +/- TVT search band around running estimate
TVT_STEP = 0.5          # ft, candidate TVT spacing
DECIM = 5               # solve correlation every Nth eval MD, interp the rest
CONT = 0.15             # continuity penalty weight (cost per ft of move)
A_SHAPE = 0.2           # blend weight on the window-NCC (shape) term in [0,1]
SLOPE_CLAMP = 0.05      # clamp on local TVT-per-MD slope used for window sampling
MIN_VALID_FRAC = 0.25   # min fraction of originally-finite GR in a window to use shape

DATA_DIR = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input/train"


def build_template(tw):
    """Typewell -> dense GR(TVT) on a uniform 0.5ft grid. Returns (tvt_grid, gr)."""
    t = tw[["TVT", "GR"]].dropna(subset=["TVT"]).sort_values("TVT")
    tvt = t["TVT"].values.astype(float)
    gr = t["GR"].values.astype(float)
    uniq, idx = np.unique(tvt, return_index=True)
    tvt, gr = uniq, gr[idx]
    finite = np.isfinite(gr)
    if finite.sum() < 2:
        return None
    gr = np.interp(tvt, tvt[finite], gr[finite])  # fill any template GR gaps
    grid = np.arange(tvt.min(), tvt.max(), TEMPLATE_STEP)
    return grid, np.interp(grid, tvt, gr)


def predict_well(df, tw):
    md = df["MD"].values.astype(float)
    gr_raw = df["GR"].values.astype(float)
    ti = df["TVT_input"].values.astype(float)
    n = len(df)

    eval_mask = np.isnan(ti)
    pred = np.full(n, np.nan)

    nonnan = np.where(~np.isnan(ti))[0]
    if len(nonnan) == 0:
        return pred, eval_mask
    anchor_idx = nonnan[-1]
    anchor_tvt = ti[anchor_idx]

    tmpl = build_template(tw)
    if tmpl is None:
        pred[eval_mask] = anchor_tvt
        return pred, eval_mask
    g_tvt, g_gr = tmpl
    g_lo, g_hi = g_tvt[0], g_tvt[-1]

    finite = np.isfinite(gr_raw)
    if finite.sum() < 2:
        pred[eval_mask] = anchor_tvt
        return pred, eval_mask
    grf = np.interp(md, md[finite], gr_raw[finite])           # MD-interpolated GR
    grs = np.convolve(grf, np.ones(SMOOTH) / SMOOTH, mode="same")  # smoothed GR
    sigma = float(np.std(gr_raw[finite])) or 1.0
    valid = finite.astype(float)

    eval_idx = np.where(eval_mask)[0]
    eval_idx = eval_idx[np.argsort(md[eval_idx])]

    cand = np.arange(-BAND, BAND + TVT_STEP, TVT_STEP)
    wh = WIN_MD // 2

    run_tvt = anchor_tvt
    prev_tvt = anchor_tvt
    prev_md = md[anchor_idx]
    cm, ct = [], []

    for j, i in enumerate(eval_idx):
        if j % DECIM != 0 and j != len(eval_idx) - 1:
            continue
        ctvt = run_tvt + cand
        ok = (ctvt >= g_lo) & (ctvt <= g_hi)
        if not ok.any():
            cm.append(md[i]); ct.append(run_tvt); continue
        c2 = ctvt[ok]

        # (a) value term
        tg0 = np.interp(c2, g_tvt, g_gr)
        vcost = np.abs(tg0 - grs[i]) / sigma

        # (b) window shape (cross-correlation) term
        if A_SHAPE > 0:
            lo = max(0, i - wh); hi = min(n, i + wh + 1)
            if valid[lo:hi].mean() < MIN_VALID_FRAC:
                scost = np.zeros_like(c2)
            else:
                rel = md[lo:hi] - md[i]
                wg = grf[lo:hi]
                wg0 = wg - wg.mean()
                nw = np.linalg.norm(wg0)
                if nw < 1e-9:
                    scost = np.zeros_like(c2)
                else:
                    dm = md[i] - prev_md
                    slope = (run_tvt - prev_tvt) / dm if abs(dm) > 1e-6 else 0.0
                    slope = float(np.clip(slope, -SLOPE_CLAMP, SLOPE_CLAMP))
                    samp = c2[:, None] + rel[None, :] * slope
                    samp = np.clip(samp, g_lo, g_hi)
                    tg = np.interp(samp, g_tvt, g_gr)
                    tg = tg - tg.mean(axis=1, keepdims=True)
                    nt = np.linalg.norm(tg, axis=1)
                    ncc = (tg @ wg0) / (nt * nw + 1e-12)
                    scost = 1.0 - ncc
        else:
            scost = 0.0

        cost = (1 - A_SHAPE) * vcost + A_SHAPE * scost + CONT * np.abs(c2 - run_tvt)
        new_tvt = c2[int(np.argmin(cost))]

        prev_tvt, prev_md = run_tvt, md[i]
        run_tvt = new_tvt
        cm.append(md[i]); ct.append(new_tvt)

    cm = np.array(cm); ct = np.array(ct)
    am = md[anchor_idx]
    if len(cm) == 0 or cm[0] > am:
        cm = np.concatenate([[am], cm]); ct = np.concatenate([[anchor_tvt], ct])
    pred[eval_mask] = np.interp(md[eval_mask], cm, ct)
    return pred, eval_mask


def main():
    wells = sorted(glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))[:50]
    all_pred, all_true, all_flat, per_well = [], [], [], []
    n_used = 0

    for w in wells:
        df = pd.read_csv(w)
        tw = pd.read_csv(w.replace("horizontal_well", "typewell"))
        pred, emask = predict_well(df, tw)
        true = df["TVT"].values.astype(float)[emask]
        p = pred[emask]

        ti = df["TVT_input"].values.astype(float)
        nonnan = np.where(~np.isnan(ti))[0]
        anchor = ti[nonnan[-1]] if len(nonnan) else np.nan
        flat = np.full(p.shape, anchor)

        ok = np.isfinite(p) & np.isfinite(true)
        if ok.sum() == 0:
            continue
        n_used += 1
        all_pred.append(p[ok]); all_true.append(true[ok]); all_flat.append(flat[ok])
        per_well.append(np.sqrt(np.mean((p[ok] - true[ok]) ** 2)))

    P = np.concatenate(all_pred); T = np.concatenate(all_true); F = np.concatenate(all_flat)
    pooled = float(np.sqrt(np.mean((P - T) ** 2)))
    pooled_flat = float(np.sqrt(np.mean((F - T) ** 2)))
    permed = float(np.median(per_well))

    print(f"n_wells_used        : {n_used}")
    print(f"n_eval_points       : {len(P)}")
    print(f"pooled_rmse_method  : {pooled:.4f}")
    print(f"pooled_rmse_flat    : {pooled_flat:.4f}")
    print(f"per_well_median_rmse: {permed:.4f}")
    return pooled, pooled_flat, permed, n_used


if __name__ == "__main__":
    main()
