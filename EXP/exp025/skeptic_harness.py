"""
SKEPTIC harness — independent reimplementation of A (exp021) and C (shared+isochore)
with an OPTIONAL mindist dedup applied IDENTICALLY to both, and full per-well
squared-error retention for proper pooled bootstrap / concentration analysis.

A and C share EVERYTHING (neighbor selection incl. mindist, cap, PS anchor, knerr
weighting, drift cap, flat blend, damp). The ONLY difference is the surface estimator:
  A: krige each of 6 forms independently with its per-form vgm, knerr-weight.
  C: krige shared S=mean_f(form) once with vgm_shared (mean params), add per-form
     isochore t_f=form-S kriged with vgm_iso (smooth/planar), knerr-weight.

Outputs (npz per (mode, mindist)): wids, per-well sse, per-well n, and the FULL
concatenated pred/true so the parent can recompute pooled error and bootstrap.
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as e

FORMS = e.FORMS
K = e.K; BLEND_L = e.BLEND_L; DRIFT_CAP = e.DRIFT_CAP; MIN_NB_PTS = e.MIN_NB_PTS
INPUT = e.INPUT
krige_uk = e.krige_uk
N_CAP = e.N_CAP


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def make_vgm_shared(vgm):
    c0 = float(np.mean([vgm[c]["c0"] for c in FORMS]))
    c = float(np.mean([vgm[c]["c"] for c in FORMS]))
    a = float(np.mean([vgm[c]["a"] for c in FORMS]))
    return {"model": "exp", "c0": c0, "c": c, "a": a}


def _cap_idx(idx_arr):
    n = len(idx_arr)
    if n <= N_CAP:
        return idx_arr
    return idx_arr[::int(np.ceil(n / N_CAP))]


def _select_neighbors(df, w, ref, cloud, mindist):
    """EXACT exp021 neighbor selection + optional mindist dedup (drop near-clone wells)."""
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    d = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    if mindist > 0:
        keepm = d >= mindist
        oth = oth[keepm]; d = d[keepm]
    nbw = set(oth.index.values[np.argsort(d)[:K]])
    mask = np.fromiter((ww in nbw for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = _cap_idx(np.where(mask)[0])
    return sel


def predict(df, w, ref, cloud, vgm, vgm_shared, mode, vgm_iso, mindist):
    kn = df.TVT_input.notna().values
    ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe = df.X.values; Ye = df.Y.values; Ze = df.Z.values; TVTin = df.TVT_input.values
    aidx = np.where(kn)[0][-1]; anchor = TVTin[aidx]; ax, ay = Xe[aidx], Ye[aidx]

    sel = _select_neighbors(df, w, ref, cloud, mindist)
    nX = cloud["X"][sel]; nY = cloud["Y"][sel]
    if len(nX) < MIN_NB_PTS:
        return np.full(len(df), anchor), anchor, kn

    preds, knerr = [], []
    if mode == "A":
        for c in FORMS:
            fv = cloud[c][sel]
            m = np.isfinite(fv)
            if m.sum() < MIN_NB_PTS:
                continue
            form_all = krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm[c])
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    else:  # C
        Fmat = np.column_stack([cloud[c][sel] for c in FORMS])
        Smean = np.nanmean(Fmat, axis=1)
        mS = np.isfinite(Smean)
        if mS.sum() < MIN_NB_PTS:
            return np.full(len(df), anchor), anchor, kn
        S_all = krige_uk(nX[mS], nY[mS], Smean[mS], Xe, Ye, vgm_shared)
        for c in FORMS:
            fv = cloud[c][sel]
            iso = fv - Smean
            m = np.isfinite(iso) & mS
            if m.sum() < MIN_NB_PTS:
                continue
            iso_all = krige_uk(nX[m], nY[m], iso[m], Xe, Ye, vgm_iso)
            form_all = S_all + iso_all
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            preds.append(p); knerr.append(rmse(p[kn], TVTin[kn]))
    if not preds:
        return np.full(len(df), anchor), anchor, kn

    preds = np.array(preds); knerr = np.array(knerr)
    wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
    pred = (preds * wts[:, None]).sum(0)
    drift = np.clip(pred - anchor, -DRIFT_CAP, DRIFT_CAP); pred = anchor + drift
    best_kn = knerr.min()
    damp = float(np.clip(1.0 - (best_kn - 3.0) / 20.0, 0.2, 1.0))
    dist = np.hypot(Xe - ax, Ye - ay)
    wgt = damp * np.exp(-dist / BLEND_L)
    pred = wgt * pred + (1.0 - wgt) * anchor
    return pred, anchor, kn


_G = {}


def _init(ref, cloud, vgm, vgm_shared, mode, vgm_iso, mindist):
    _G.update(ref=ref, cloud=cloud, vgm=vgm, vgm_shared=vgm_shared, mode=mode,
              vgm_iso=vgm_iso, mindist=mindist)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    out = predict(df, w, _G["ref"], _G["cloud"], _G["vgm"], _G["vgm_shared"],
                  _G["mode"], _G["vgm_iso"], _G["mindist"])
    if out is None:
        return None
    pred, anchor, kn = out
    ev = ~kn
    p = pred[ev]; t = df.TVT.values[ev]
    sse = float(np.sum((p - t) ** 2)); n = int(ev.sum())
    # also: median-distance of selected neighbors for diagnostics
    return w, sse, n, p.astype(np.float32), t.astype(np.float32)


def run(mode, mindist, procs, ref, cloud, vgm, vgm_shared, vgm_iso):
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    from multiprocessing import Pool
    with Pool(procs, initializer=_init,
              initargs=(ref, cloud, vgm, vgm_shared, mode, vgm_iso, mindist)) as pool:
        rows = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    rows.sort(key=lambda x: x[0])
    wids = np.array([r[0] for r in rows])
    sse = np.array([r[1] for r in rows])
    n = np.array([r[2] for r in rows])
    pred = np.concatenate([r[3] for r in rows])
    true = np.concatenate([r[4] for r in rows])
    pooled = float(np.sqrt(sse.sum() / n.sum()))
    return {"wids": wids, "sse": sse, "n": n, "pred": pred, "true": true, "pooled": pooled}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--mindist", type=float, default=0.0)
    ap.add_argument("--iso_a", type=float, default=1e12, help="isochore vgm range; 1e12=planar")
    ap.add_argument("--modes", default="A,C")
    args = ap.parse_args()

    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    ref, cloud, clouds = e.build_reference(files)
    vgm = e.fit_global_variograms(ref, clouds, verbose=False)
    vgm_shared = make_vgm_shared(vgm)
    vgm_iso = {"model": "exp", "c0": 0.0, "c": 1.0, "a": args.iso_a}

    tag_iso = "planar" if args.iso_a > 1e8 else f"a{int(args.iso_a)}"
    for mode in args.modes.split(","):
        r = run(mode, args.mindist, args.procs, ref, cloud, vgm, vgm_shared, vgm_iso)
        out = HERE / f"skep_{mode}_md{int(args.mindist)}_{tag_iso}.npz"
        np.savez(out, wids=r["wids"], sse=r["sse"], n=r["n"],
                 pred=r["pred"], true=r["true"])
        print(f"[{mode} md{int(args.mindist)} iso={tag_iso}] pooled={r['pooled']:.4f} "
              f"wells={len(r['wids'])} pts={int(r['n'].sum())} -> {out.name}")


if __name__ == "__main__":
    main()
