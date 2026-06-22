"""
exp109 補足 — Thin-Plate Spline の平滑化(smoothing)スイープ

「スプライン法はチューニング不足で負けただけでは?」への反証。
TPS の smoothing を 0(厳密内挿)→ 大(平面に縮退)まで振り、**最良 TPS** でも
UK(10.6414)に届かないことを確認する。smoothing は各地層のナゲット c0 の倍率で与える
(mult=0 厳密内挿, mult=1 が exp109 の tps_nug)。

実行: EXP/exp008/.venv/bin/python EXP/exp109/exp109_tps_sweep.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp109_interp_compare as X  # noqa: E402
from scipy.interpolate import RBFInterpolator  # noqa: E402

E = X.E
FORMS, MIN = X.FORMS, X.MIN
ROOT = X.ROOT; INPUT = X.INPUT
MULTS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def tps_surface(Xs, Ys, vs, Xt, Yt, smoothing):
    cx, cy = Xs.mean(), Ys.mean()
    s = max(Xs.std(), Ys.std(), 1.0)
    P = np.c_[(Xs - cx) / s, (Ys - cy) / s]
    Q = np.c_[(Xt - cx) / s, (Yt - cy) / s]
    try:
        r = RBFInterpolator(P, vs, kernel="thin_plate_spline", smoothing=max(smoothing, 0.0))
        return r(Q)
    except Exception:
        return X._plane(P[:, 0], P[:, 1], vs, Q[:, 0], Q[:, 1])


def predict_sweep(df, w, ref, cloud, vgm):
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    TVTin, TVT = df.TVT_input.values, df.TVT.values
    aidx = np.where(kn)[0][-1]; anchor = float(TVTin[aidx]); ax, ay = Xe[aidx], Ye[aidx]
    sel = X.neighbors(df, w, ref, cloud)
    nX, nY = cloud["X"][sel], cloud["Y"][sel]
    n_ev = int(ev.sum()); flat = X.rmse(np.full(n_ev, anchor), TVT[ev])
    rec = {"wid": w, "n": n_ev, "flat": flat}
    if len(nX) < MIN:
        for mlt in MULTS:
            rec[f"final_{mlt}"] = flat
        return rec
    fvs = {c: cloud[c][sel] for c in FORMS}
    for mlt in MULTS:
        preds, knerr = [], []
        for c in FORMS:
            fv = fvs[c]; mf = np.isfinite(fv)
            if mf.sum() < MIN:
                continue
            sm = mlt * max(float(vgm[c].get("c0", 0.0)), 1e-6)
            form_all = tps_surface(nX[mf], nY[mf], fv[mf], Xe, Ye, sm)
            base = -Ze + form_all
            p = anchor + base - base[aidx]
            preds.append(p); knerr.append(X.rmse(p[kn], TVTin[kn]))
        if not preds:
            rec[f"final_{mlt}"] = flat; continue
        preds = np.array(preds); knerr = np.array(knerr)
        wts = 1.0 / (knerr + 1.0); wts /= wts.sum()
        rawuk = (preds * wts[:, None]).sum(0)
        final = X.finalize(rawuk, anchor, knerr, Xe, Ye, ax, ay)
        rec[f"final_{mlt}"] = X.rmse(final[ev], TVT[ev])
    return rec


_G = {}
def _init(ref, cloud, vgm): _G.update(ref=ref, cloud=cloud, vgm=vgm)

def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values
    if (~kn).sum() == 0 or kn.sum() == 0:
        return None
    return predict_sweep(df, w, _G["ref"], _G["cloud"], _G["vgm"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    t0 = time.time()
    ref, cloud, clouds = E.build_reference(files)
    vgm = E.fit_global_variograms(ref, clouds, verbose=False)
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, vgm)) as pool:
        recs = [r for r in pool.imap_unordered(_work, files, chunksize=4) if r]
    well = pd.DataFrame(recs).set_index("wid")
    well.to_pickle(HERE / "exp109_tps_sweep.pkl")
    n = well["n"].values
    flat = float(np.sqrt(np.sum(well["flat"].values ** 2 * n) / n.sum()))
    print(f"[sweep] wells={len(well)}  flat pooled={flat:.4f} (期待 15.9099)")
    print(f"[sweep] TPS smoothing = mult x nugget(c0).  UK 基準=10.6414")
    print(f"{'mult':>8}{'pooled_final':>14}")
    rows = []
    for mlt in MULTS:
        pf = float(np.sqrt(np.sum(well[f"final_{mlt}"].values ** 2 * n) / n.sum()))
        rows.append({"mult": mlt, "pooled_final": pf})
        print(f"{mlt:>8.2f}{pf:>14.4f}")
    pd.DataFrame(rows).to_csv(HERE / "exp109_tps_sweep.csv", index=False)
    best = min(rows, key=lambda r: r["pooled_final"])
    print(f"[sweep] best TPS = {best['pooled_final']:.4f} @ mult={best['mult']}  "
          f"(UK 10.6414, Δ={best['pooled_final']-10.6414:+.4f})")
    print(f"[sweep] elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
