"""
INDEPENDENT reproduction of the shared-shape + PLANAR-isochore variant.

Does NOT import exp025_shared_shape. Imports exp021_offset_uk only for the
validated machinery: build_reference, fit_global_variograms, krige_uk, rmse,
predict_well (for the A baseline), and the module constants/_cap_idx.

Two predictors are computed over all 773 train wells:
  A = exp021's own predict_well (baseline)
  C = shared-shape + planar-isochore (written from scratch here)

Harness self-checks:
  flat-persistence pooled == 15.9099
  baseline_A pooled == 10.8638
"""
from __future__ import annotations

import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
EXP021 = os.path.join(HERE, "..", "exp021")
sys.path.insert(0, EXP021)

import exp021_offset_uk as E  # noqa: E402

FORMS = E.FORMS
K = E.K
BLEND_L = E.BLEND_L
DRIFT_CAP = E.DRIFT_CAP
MIN_NB_PTS = E.MIN_NB_PTS
rmse = E.rmse
krige_uk = E.krige_uk


def shared_variogram(vgm):
    """Shared variogram = mean of the 6 per-form variogram params.

    All 6 forms use the 'exp' model in partA_variogram.json, so the shared
    model is 'exp' and c0/c/a are the per-form means.
    """
    models = [vgm[c]["model"] for c in FORMS]
    # majority / all should be the same model; take the most common
    model = max(set(models), key=models.count)
    c0 = float(np.mean([vgm[c]["c0"] for c in FORMS]))
    c = float(np.mean([vgm[c]["c"] for c in FORMS]))
    a = float(np.mean([vgm[c]["a"] for c in FORMS]))
    return {"model": model, "c0": c0, "c": c, "a": a}


def planar_fit_eval(Xn, Yn, tn, Xt, Yt):
    """Least-squares plane a*X+b*Y+c fit on (Xn,Yn,tn), evaluated at (Xt,Yt).

    Centering on the neighbor mean (matches krige_uk's centering convention and
    keeps the normal equations well-conditioned at real-world coords ~3e6).
    """
    cx, cy = Xn.mean(), Yn.mean()
    A = np.c_[np.ones(len(Xn)), Xn - cx, Yn - cy]
    coef, *_ = np.linalg.lstsq(A, tn, rcond=None)
    At = np.c_[np.ones(len(Xt)), Xt - cx, Yt - cy]
    return At @ coef


def predict_well_C(df, w, ref, cloud, vgm, vshared, k=K, blend_l=BLEND_L):
    """Shared-shape + planar-isochore. Mirrors exp021.predict_well exactly
    except for how the 6 candidate form surfaces are built."""
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values

    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]
    ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    # --- shared surface S = per-point nanmean over the 6 forms at neighbor pts ---
    formvals = np.column_stack([cloud[c][sel] for c in FORMS])  # (Nsel, 6)
    S = np.nanmean(formvals, axis=1)                            # (Nsel,)
    mS = np.isfinite(S)
    if mS.sum() < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn
    # krige the shared surface once
    S_traj = krige_uk(nX[mS], nY[mS], S[mS], Xe, Ye, vshared)   # (len(df),)

    preds, knerr = [], []
    for ci, c in enumerate(FORMS):
        fv = cloud[c][sel]
        m = np.isfinite(fv) & np.isfinite(S)
        if m.sum() < MIN_NB_PTS:
            continue
        # isochore t_f = form_f - S over neighbor points, planar trend -> trajectory
        t_f = fv[m] - S[m]
        t_traj = planar_fit_eval(nX[m], nY[m], t_f, Xe, Ye)
        form_all = S_traj + t_traj
        base = -Ze + form_all
        p = anchor + base - base[aidx]
        preds.append(p)
        knerr.append(rmse(p[kn], TVTin[kn]))

    if not preds:
        return np.full(len(df), anchor), anchor, kn
    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)

    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP)
    pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / blend_l)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


def main(limit=None, procs=0):
    files = sorted(glob.glob(os.path.join(E.INPUT, "train", "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    print(f"[setup] building reference from {len(files)} wells ...", flush=True)
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=True)
    vshared = shared_variogram(vgm)
    print(f"[setup] shared variogram = {vshared}", flush=True)

    def work(f):
        w = os.path.basename(f).split("__")[0]
        df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
        true = df.TVT.values
        # A baseline (exp021 predict_well)
        outA = E.predict_well(df, w, ref, cloud, vgm)
        # C variant
        outC = predict_well_C(df, w, ref, cloud, vgm, vshared)
        if outA is None or outC is None:
            return None
        predA, anchor, kn = outA
        predC, anchorC, knC = outC
        ev = ~kn
        return (predA[ev].copy(), predC[ev].copy(), true[ev].copy(),
                np.full(int(ev.sum()), anchor))

    if procs and procs > 1:
        from multiprocessing import Pool
        with Pool(procs, initializer=_init,
                  initargs=(ref, cloud, vgm, vshared)) as pool:
            results = [r for r in pool.imap_unordered(_pwork, files, chunksize=4) if r]
    else:
        results = [r for r in (work(f) for f in files) if r]

    PA = np.concatenate([r[0] for r in results])
    PC = np.concatenate([r[1] for r in results])
    PT = np.concatenate([r[2] for r in results])
    PF = np.concatenate([r[3] for r in results])

    flat = rmse(PF, PT)
    poolA = rmse(PA, PT)
    poolC = rmse(PC, PT)
    print(f"[result] n_wells={len(results)} eval_points={PT.size}", flush=True)
    print(f"[result] flat_checksum        = {flat:.4f}", flush=True)
    print(f"[result] baseline_A_pooled    = {poolA:.6f}", flush=True)
    print(f"[result] shared_planar_pooled = {poolC:.6f}", flush=True)
    print(f"[result] delta (C - A)        = {poolC - poolA:+.6f}", flush=True)


# multiprocessing worker using module globals
_REF = _CLOUD = _VGM = _VSHARED = None


def _init(ref_, cloud_, vgm_, vshared_):
    global _REF, _CLOUD, _VGM, _VSHARED
    _REF, _CLOUD, _VGM, _VSHARED = ref_, cloud_, vgm_, vshared_


def _pwork(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    true = df.TVT.values
    outA = E.predict_well(df, w, _REF, _CLOUD, _VGM)
    outC = predict_well_C(df, w, _REF, _CLOUD, _VGM, _VSHARED)
    if outA is None or outC is None:
        return None
    predA, anchor, kn = outA
    predC, anchorC, knC = outC
    ev = ~kn
    return (predA[ev].copy(), predC[ev].copy(), true[ev].copy(),
            np.full(int(ev.sum()), anchor))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--procs", type=int, default=0)
    args = ap.parse_args()
    main(limit=args.limit, procs=args.procs)
