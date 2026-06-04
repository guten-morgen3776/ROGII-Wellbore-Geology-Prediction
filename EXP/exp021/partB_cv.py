"""
exp021 — Part B: A/B CV of kriging vs exp004's IDW plane.

We keep exp004's ENTIRE machinery byte-for-byte (PS anchor, per-formation knerr
weighting, drift cap, flat blend, damp) and swap ONLY how the per-formation surface
form_f(X,Y) is estimated along the target trajectory:

  M0  plane  : exp004's IDW-weighted LS 1st-order plane            (baseline)
  M1  OK     : Ordinary Kriging, raw-field variogram, no trend
  M2  UK     : Universal Kriging, residual variogram + 1st-order trend
  M3  UKa    : UK + geometric anisotropy (Part A directional params)
  M4  OKa    : OK + geometric anisotropy

All variants use the SAME capped cloud so the only difference is the estimator
(clean A/B). Variogram models come from partA_variogram.json (global per formation).
Honest CV = full 773 wells, pooled RMSE (== official aggregation; matches exp001 flat
15.9099 as the harness checksum).
"""
from __future__ import annotations
import argparse, glob, json, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geostat

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "input"
HERE = Path(__file__).resolve().parent
FORMS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# exp004 hyperparameters (unchanged)
K = 3
BLEND_L = 40000.0
STEP = 25
DRIFT_CAP = 100.0
MIN_NB_PTS = 10
N_CAP = 200          # cap cloud points (fair A/B + kriging tractability)

VGM = json.loads((HERE / "partA_variogram.json").read_text())


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def build_reference(files):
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
        cX.append(ds.X.values); cY.append(ds.Y.values); cW.append(np.array([w] * n))
        for c in FORMS:
            cF[c].append(ds[c].values)
    ref = pd.DataFrame(recs).set_index("w")
    cloud = {"X": np.concatenate(cX), "Y": np.concatenate(cY), "W": np.concatenate(cW)}
    for c in FORMS:
        cloud[c] = np.concatenate(cF[c])
    return ref, cloud


def _cap(idx_arr):
    """deterministic even stride down to <= N_CAP points."""
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    stride = int(np.ceil(n / N_CAP))
    return idx_arr[::stride]


def estimate_surface(c, nX, nY, fv, Xe, Ye, tx, ty, model):
    """Return form_f(Xe,Ye) for one formation, or None if unusable."""
    m = np.isfinite(fv)
    if m.sum() < MIN_NB_PTS:
        return None
    nXm, nYm, fvm = nX[m], nY[m], fv[m]

    if model == "plane":   # exp004 IDW-weighted LS plane (identical formula)
        r = np.hypot(nXm - tx, nYm - ty)
        pw = np.exp(-r / (r.std() + 1e-9))
        A = np.c_[nXm, nYm, np.ones(len(nXm))]
        sw = np.sqrt(pw)
        try:
            coef, *_ = np.linalg.lstsq(A * sw[:, None], fvm * sw, rcond=None)
        except np.linalg.LinAlgError:
            return None
        return coef[0] * Xe + coef[1] * Ye + coef[2]

    # kriging variants
    if model in ("OK", "OKa"):
        vgm = VGM["forms"][c]["raw_fit"]; kind = "OK"
    else:
        vgm = VGM["forms"][c]["resid_fit"]; kind = "UK"
    aniso = None
    if model in ("UKa", "OKa"):
        an = VGM["anisotropy"].get(c)
        if an:
            aniso = (an["angle_major_deg"], an["ratio"])
    return geostat.krige(nXm, nYm, fvm, Xe, Ye, vgm, kind=kind, aniso=aniso)


def predict_well(df, w, ref, cloud, model, k=K, blend_l=BLEND_L):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]
    anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]

    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    if _MINDIST > 0:                       # dedup-robustness: drop near-clone wells
        keepm = d >= _MINDIST
        oth = oth[keepm]; d = d[keepm]
    nbw = set(oth.index.values[np.argsort(d)[:k]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap(np.where(mask)[0])           # cap cloud (shared by all variants)
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel]
        form_all = estimate_surface(c, nX, nY, fv, Xe, Ye, tx, ty, model)
        if form_all is None:
            continue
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


# ---- worker (module-level for multiprocessing) ----
_REF = None; _CLOUD = None; _MODEL = None; _MINDIST = 0.0


def _init(ref, cloud, model, mindist):
    global _REF, _CLOUD, _MODEL, _MINDIST
    _REF, _CLOUD, _MODEL, _MINDIST = ref, cloud, model, mindist


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict_well(df, w, _REF, _CLOUD, _MODEL)
    if out is None:
        return None
    pred, anchor, kn = out
    ev = ~kn
    true = df.TVT.values[ev]
    return (w, pred[ev], true, np.full(ev.sum(), anchor))


def run_cv(model, limit=None, procs=9, mindist=0.0):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if limit:
        files = files[:limit]
    ref, cloud = build_reference(files)
    rows = []
    with Pool(procs, initializer=_init, initargs=(ref, cloud, model, mindist)) as pool:
        for r in pool.imap_unordered(_work, files, chunksize=4):
            if r is not None:
                rows.append(r)
    rows.sort(key=lambda x: x[0])
    wids = [r[0] for r in rows]
    pp = np.concatenate([r[1] for r in rows])
    pt = np.concatenate([r[2] for r in rows])
    fp = np.concatenate([r[3] for r in rows])
    perwell = np.array([rmse(r[1], r[2]) for r in rows])
    flatwell = np.array([rmse(r[3], r[2]) for r in rows])
    res = {
        "model": model, "n_wells": len(rows), "eval_points": int(pt.size),
        "pooled_rmse": rmse(pp, pt), "pooled_rmse_flat": rmse(fp, pt),
        "per_well_median": float(np.median(perwell)),
        "wins_vs_flat": int(np.sum(perwell < flatwell)),
    }
    # save per-well preds for paired comparison vs M0
    tag = model if mindist == 0 else f"{model}_md{int(mindist)}"
    np.savez(HERE / f"cv_{tag}.npz", wids=np.array(wids),
             perwell=perwell, pred=pp, true=pt, flat=fp,
             lens=np.array([len(r[1]) for r in rows]))
    res["mindist"] = mindist
    print(f"[{tag}] wells={res['n_wells']} pts={res['eval_points']} "
          f"pooled={res['pooled_rmse']:.4f} (flat={res['pooled_rmse_flat']:.4f}) "
          f"pwmed={res['per_well_median']:.4f} wins={res['wins_vs_flat']}/{res['n_wells']}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="plane", choices=["plane", "OK", "UK", "UKa", "OKa"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--mindist", type=float, default=0.0,
                    help="drop offset wells within this many ft of target (dedup robustness)")
    a = ap.parse_args()
    import time
    t = time.time()
    run_cv(a.model, limit=a.limit, procs=a.procs, mindist=a.mindist)
    print(f"  ({time.time()-t:.1f}s)")
