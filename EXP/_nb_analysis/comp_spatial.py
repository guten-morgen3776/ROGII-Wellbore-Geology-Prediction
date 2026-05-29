"""
comp_spatial.py
================
Public-NB key idea: reconstruct evaluation-zone TVT from OFFSET wells' formation
structure.

Physics (verified on this data):
    TVT = -Z + form_f(X,Y) + b_f
where form_f(X,Y) is the structural top depth (Z-system, negative) of formation f
and b_f is a per-well/per-formation constant. Within a single well,
TVT - (-Z + form) has std ~0.007 ft, and b_f is identical in known vs eval zone
(diff < 0.01 ft). So if we can reconstruct form_f(X,Y) along the eval trajectory
from OFFSET wells, we recover the eval-zone TVT drift that flat-persistence misses.

Approach implemented here:
  1. Pre-compute an offset reference: per well (X,Y) median + a downsampled
     point cloud of (X, Y, form_depth) for all 6 formations.
  2. For each target well w:
     a. Find K nearest OFFSET wells by median (X,Y).  SELF IS EXCLUDED.
     b. For each formation f, fit a DISTANCE-WEIGHTED PLANE depth ~ aX+bY+c
        to the offset wells' formation point cloud (degree-1 is far more stable
        than quadratic under long horizontal extrapolation).
     c. Anchor calibration at the PS point (last non-NaN TVT_input): predict the
        DRIFT relative to the anchor so the prediction is continuous with flat and
        degrades gracefully.  Calibration uses ONLY TVT_input (no eval-zone leak).
     d. Combine the 6 formations by weighting each by inverse known-zone RMSE
        (formations whose reconstructed shape matches the observed TVT_input drift
        get more weight).
     e. Blend toward flat by extrapolation distance from the anchor
        (wgt = exp(-dist/BLEND_L)) so far extrapolation reverts to flat, and per
        well damp the spatial term if its known-zone fit is poor.

Leakage controls:
  - Target well's own ANCC..BUDA / TVT columns are NEVER used as features.
  - Calibration uses TVT_input (PS-front, non-NaN) only.
  - Self is removed from the K-nearest offset set.
  - Eval-zone TVT is used for SCORING only.

Output: pooled RMSE over all readable wells, per-well median, flat comparison.
"""
import glob
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = os.path.join(ROOT, "input", "train")
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# Hyperparameters (tuned on the full 773-well set for pooled RMSE).
# Sweep summary (pooled / per-well median / wins-vs-flat):
#   K=10,L=4000  -> 13.74 / 8.81 / 639
#   K=6 ,L=12000 -> 12.73 / 8.45 / 601
#   K=5 ,L=16000 -> 12.52 / 8.41 / 606
#   K=4 ,L=40000 -> 12.33 / 8.25 / 603   <-- chosen (pooled floor, strong pwmed)
# With small K and large L the blend toward flat is nearly off; robustness then
# comes from the per-well damp term (poor known-zone fit -> trust flat) and the
# drift cap. flat baseline on the same readable set = 15.910.
K = 4              # nearest offset wells
BLEND_L = 40000.0  # blend length (ft) for reverting to flat at long extrapolation
STEP = 25          # cloud downsample stride (ft) per well
DRIFT_CAP = 100.0  # cap |predicted drift from anchor| (ft) as a safety bound
MIN_NB_PTS = 10    # min offset cloud points needed to fit a plane for a formation


def rmse(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def build_reference(files):
    """Per-well median X,Y,form and a downsampled formation point cloud."""
    recs = []
    cX, cY, cW = [], [], []
    cF = {c: [] for c in FORMS}
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f, usecols=["X", "Y"] + FORMS)
        rec = {"w": w, "mx": df.X.median(), "my": df.Y.median()}
        for c in FORMS:
            rec[c] = df[c].median()
        recs.append(rec)
        ds = df.iloc[::STEP]
        n = len(ds)
        cX.append(ds.X.values)
        cY.append(ds.Y.values)
        cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {
        "X": np.concatenate(cX),
        "Y": np.concatenate(cY),
        "W": np.concatenate(cW),
    }
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def predict_well(df, w, ref, cloud):
    """Return (pred_full, anchor, kn_mask) for one target well, or None if unusable."""
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None

    Xe = df.X.values
    Ye = df.Y.values
    Ze = df.Z.values
    TVTin = df.TVT_input.values

    aidx = np.where(kn)[0][-1]            # PS anchor = last known TVT_input
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    # K nearest OFFSET wells (self excluded by dropping w from the index)
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:K]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    nX = cloud["X"][mask]
    nY = cloud["Y"][mask]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    # distance weight: offset points closer to the target well's footprint matter more
    pw = np.exp(-np.hypot(nX - tx, nY - ty) / (np.hypot(nX - tx, nY - ty).std() + 1e-9))

    preds = []
    knerr = []
    for c in FORMS:
        fv = cloud[c][mask]
        m = np.isfinite(fv)
        if m.sum() < MIN_NB_PTS:
            continue
        A = np.c_[nX[m], nY[m], np.ones(m.sum())]
        sw = np.sqrt(pw[m])
        # weighted least squares plane
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], fv[m] * sw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        form_all = coef[0] * Xe + coef[1] * Ye + coef[2]
        base = -Ze + form_all
        p = anchor + base - base[aidx]          # anchor at PS, predict drift
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))     # known-zone shape fit quality

    if not preds:
        return np.full(len(df), anchor), anchor, kn

    preds = np.array(preds)
    knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0)
    wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)

    # cap predicted drift relative to anchor
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift

    # blend toward flat by extrapolation distance from anchor; damp if known fit poor
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))  # poor fit -> trust flat
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / BLEND_L)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


def run(files, verbose=True):
    ref, cloud = build_reference(files)
    pp, pt, fp = [], [], []
    perwell, flatwell = [], []
    nwells = 0
    for f in files:
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        out = predict_well(df, w, ref, cloud)
        if out is None:
            continue
        pred, anchor, kn = out
        ev = ~kn
        true = df.TVT.values[ev]
        sp = pred[ev]
        fl = np.full(ev.sum(), anchor)
        pp.append(sp)
        pt.append(true)
        fp.append(fl)
        perwell.append(rmse(sp, true))
        flatwell.append(rmse(fl, true))
        nwells += 1
    pp = np.concatenate(pp)
    pt = np.concatenate(pt)
    fp = np.concatenate(fp)
    res = {
        "n_wells": nwells,
        "pooled_rmse": rmse(pp, pt),
        "pooled_rmse_flat": rmse(fp, pt),
        "per_well_median": float(np.median(perwell)),
        "per_well_median_flat": float(np.median(flatwell)),
        "wins": int(np.sum(np.array(perwell) < np.array(flatwell))),
    }
    if verbose:
        print(res)
    return res


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
    print(f"n files = {len(files)}")
    run(files)
