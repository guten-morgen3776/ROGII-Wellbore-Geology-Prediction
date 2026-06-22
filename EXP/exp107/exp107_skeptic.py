"""
exp107 SKEPTIC audit — is the local-variogram NO-GO a fitting artifact or robust?

Hypotheses for unfair local FAIL in exp107_compute.fit_blended / emp_semivariance:
  (H1) range runs to grid cap (~6840ft) because _fit_one a_grid = lags.max()*2 and
       there is NO range cap -> sill/range blown up.
  (H2) emp_semivariance detrends a SINGLE global plane across the WHOLE K_vgm cloud,
       so the regional trend across distant neighbor wells leaks into 'structure'
       (inflated sill + long range), instead of detrending each well track locally.

Cleaner local fit tested here:
  - PER-WELL detrending: remove each neighbor track's own 1st-order plane, aggregate residuals.
  - RANGE CAP a <= 3000ft in the local fit grid (cannot run to 6840).
  - model = exp ONLY, count-weighted (proper weights).
  - pure local (alpha=1), K_vgm=20, full 6-formation knerr-blend, FULL 773.

Compare against global (must reproduce 10.6414) and flat (must be 15.9099).
Also reports a couple of variants to localize the cause.

Run: EXP/exp008/.venv/bin/python EXP/exp107/exp107_skeptic.py --procs 8
"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "exp021"))
import exp021_offset_uk as E  # noqa
ROOT = HERE.parents[1]; INPUT = ROOT / "input"
FORMS, MIN, CAP, L = E.FORMS, E.MIN_NB_PTS, E.DRIFT_CAP, E.BLEND_L
BINS = E.VGM_BINS
K_PRED = 4
K_VGM = 20
RANGE_CAP = 3000.0      # <-- hard local range cap (cannot run to 6840)
MAX_PAIRS = 200_000


def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def _fit_exp_capped(lags, gamma, w, a_cap):
    """exp-only weighted fit with a hard range cap. Returns vgm dict."""
    m = w > 0
    lags, gamma, w = lags[m], gamma[m], w[m].astype(float)
    f = E.MODELS["exp"]
    if len(lags) < 3:
        return {"model": "exp", "c0": 0.0,
                "c": float(np.mean(gamma) if len(gamma) else 1.0),
                "a": float(min(lags.max(), a_cap) if len(lags) else 1000.0)}
    gmax = gamma.max()
    a_grid = np.linspace(max(lags.min() * 0.5, 50.0), a_cap, 40)
    c0_grid = np.linspace(0.0, gmax, 16)
    best = None
    for a in a_grid:
        basis = f(lags, 0.0, 1.0, a)
        for c0 in c0_grid:
            num = np.sum(w * (gamma - c0) * basis)
            den = np.sum(w * basis * basis) + 1e-12
            c = max(0.0, min(num / den, gmax * 1.5))
            err = np.sqrt(np.sum(w * (f(lags, c0, c, a) - gamma) ** 2) / w.sum())
            if best is None or err < best["rmse"]:
                best = {"model": "exp", "c0": float(c0), "c": float(c),
                        "a": float(a), "rmse": float(err)}
    best.pop("rmse", None)
    return best


def emp_semivar_perwell(clouds, vw, c, rng):
    """PER-WELL detrend then aggregate residual pairs WITHIN each well.
    Returns (lag_mean, gamma, cnt) per bin, or None if too few."""
    nb = len(BINS) - 1
    ssum = np.zeros(nb); cnt = np.zeros(nb, int); lsum = np.zeros(nb)
    used = 0
    for n in vw:
        X = clouds[n]["X"]; Y = clouds[n]["Y"]; v = clouds[n][c]
        m = np.isfinite(v)
        X, Y, v = X[m], Y[m], v[m]
        if len(X) < MIN:
            continue
        A = np.c_[X, Y, np.ones(len(X))]
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        r = v - A @ coef
        iu, ju = np.triu_indices(len(X), k=1)
        if len(iu) > MAX_PAIRS:
            p = rng.choice(len(iu), MAX_PAIRS, replace=False); iu, ju = iu[p], ju[p]
        h = np.hypot(X[iu] - X[ju], Y[iu] - Y[ju])
        sv = 0.5 * (r[iu] - r[ju]) ** 2
        idx = np.digitize(h, BINS) - 1
        for b in range(nb):
            mb = idx == b
            cc = int(mb.sum())
            if cc:
                ssum[b] += sv[mb].sum(); cnt[b] += cc; lsum[b] += h[mb].sum()
        used += 1
    if used == 0 or cnt.sum() == 0:
        return None
    lag = np.where(cnt > 0, lsum / np.maximum(cnt, 1), np.nan)
    gam = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    return lag, gam, cnt


def fit_local_clean(lag, gam, cnt, gvgm, alpha=1.0, minpairs=30):
    """Clean local fit: per-well-detrended emp -> alpha-shrink to global curve ->
    exp-only capped weighted fit."""
    nb = len(BINS) - 1
    centers = 0.5 * (BINS[:-1] + BINS[1:])
    lags_use = np.where(cnt > 0, lag, centers)
    f = E.MODELS[gvgm["model"]]
    gglob = f(lags_use, gvgm["c0"], gvgm["c"], gvgm["a"])
    use_local = cnt >= minpairs
    gtarget = np.where(use_local, alpha * np.where(cnt > 0, gam, gglob) + (1 - alpha) * gglob, gglob)
    w = np.where(use_local, cnt.astype(float), 1.0)
    return _fit_exp_capped(lags_use, gtarget, w, RANGE_CAP)


def local_vgm_per_form(names_order, clouds, gvgm_all, kvg, alpha, rng):
    out = {}
    vw = names_order[:kvg]
    for c in FORMS:
        g = gvgm_all[c]
        e = emp_semivar_perwell(clouds, vw, c, rng)
        out[c] = g if e is None else fit_local_clean(e[0], e[1], e[2], g, alpha)
    return out


def predict_final(df, vgm_byform, cloud, sel_cache, anchor, aidx, Xe, Ye, Ze, kn):
    nX = cloud["X"][sel_cache]; nY = cloud["Y"][sel_cache]
    ax, ay = Xe[aidx], Ye[aidx]
    preds, knerr = [], []
    for c in FORMS:
        fv = cloud[c][sel_cache]; m = np.isfinite(fv)
        if m.sum() < MIN:
            continue
        fa = E.krige_uk(nX[m], nY[m], fv[m], Xe, Ye, vgm_byform[c]); base = -Ze + fa
        p = anchor + base - base[aidx]; preds.append(p); knerr.append(rmse(p[kn], df.TVT_input.values[kn]))
    if not preds:
        return None
    preds = np.array(preds); knerr = np.array(knerr); wts = 1 / (knerr + 1); wts /= wts.sum()
    rawuk = (preds * wts[:, None]).sum(0)
    drift = np.clip(rawuk - anchor, -CAP, CAP); pcap = anchor + drift
    damp = float(np.clip(1 - (knerr.min() - 3) / 20, 0.2, 1.0))
    wgt = damp * np.exp(-np.hypot(Xe - ax, Ye - ay) / L)
    return wgt * pcap + (1 - wgt) * anchor


_G = {}
def _init(ref, cloud, clouds, gvgm): _G.update(ref=ref, cloud=cloud, clouds=clouds, gvgm=gvgm)


def _work(f):
    w = os.path.basename(f).split("__")[0]
    df = pd.read_csv(f).dropna(subset=["TVT", "Z", "X", "Y"])
    kn = df.TVT_input.notna().values; ev = ~kn
    if ev.sum() == 0 or kn.sum() == 0:
        return None
    ref, cloud, clouds, gvgm = _G["ref"], _G["cloud"], _G["clouds"], _G["gvgm"]
    rng = np.random.default_rng(abs(hash(w)) % (2**32))
    Xe, Ye, Ze = df.X.values, df.Y.values, df.Z.values
    aidx = np.where(kn)[0][-1]; anchor = float(df.TVT_input.values[aidx])
    tx, ty = df.X.median(), df.Y.median()
    oth = ref.drop(index=w, errors="ignore")
    dd = np.hypot(oth.mx.values - tx, oth.my.values - ty)
    names = oth.index.values[np.argsort(dd)]
    nbw_pred = set(names[:K_PRED].tolist())
    mask = np.fromiter((ww in nbw_pred for ww in cloud["W"]), bool, len(cloud["W"]))
    sel = E._cap_idx(np.where(mask)[0])
    if np.isfinite(cloud[FORMS[0]][sel]).sum() < MIN:
        return None
    TVT = df.TVT.values
    rec = {"wid": w, "n": int(ev.sum()), "flat": rmse(np.full(ev.sum(), anchor), TVT[ev])}

    # global
    fin = predict_final(df, gvgm, cloud, sel, anchor, aidx, Xe, Ye, Ze, kn)
    rec["rmse_global"] = rmse(fin[ev], TVT[ev])
    # clean local pure (alpha=1)
    vbf = local_vgm_per_form(names, clouds, gvgm, K_VGM, 1.0, rng)
    fin = predict_final(df, vbf, cloud, sel, anchor, aidx, Xe, Ye, Ze, kn)
    rec["rmse_localclean_a1"] = rmse(fin[ev], TVT[ev])
    rec["loc_c0"] = vbf["EGFDL"]["c0"]; rec["loc_c"] = vbf["EGFDL"]["c"]; rec["loc_a"] = vbf["EGFDL"]["a"]
    # clean local alpha=0.5 (shrink toward global)
    vbf = local_vgm_per_form(names, clouds, gvgm, K_VGM, 0.5, rng)
    fin = predict_final(df, vbf, cloud, sel, anchor, aidx, Xe, Ye, Ze, kn)
    rec["rmse_localclean_a05"] = rmse(fin[ev], TVT[ev])
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    files = sorted(glob.glob(str(INPUT / "train" / "*__horizontal_well.csv")))
    if a.limit:
        files = files[:a.limit]
    ref, cloud, clouds = E.build_reference(files)
    gvgm = E.fit_global_variograms(ref, clouds, verbose=False)
    g = gvgm["EGFDL"]
    print(f"[global EGFDL] model={g['model']} c0={g['c0']:.1f} c={g['c']:.1f} a={g['a']:.0f}  (RANGE_CAP={RANGE_CAP:.0f})")
    from multiprocessing import Pool
    with Pool(a.procs, initializer=_init, initargs=(ref, cloud, clouds, gvgm)) as pool:
        res = [r for r in pool.imap(_work, files, chunksize=4) if r]
    well = pd.DataFrame(res).set_index("wid")
    well.to_csv(HERE / "exp107_skeptic_well.csv")
    n = well["n"].values
    def pooled(col): return float(np.sqrt(np.sum(well[col].values ** 2 * n) / n.sum()))
    print(f"\n[skeptic] wells={len(well)}  flat pooled={pooled('flat'):.4f} (expect 15.9099)")
    base = pooled("rmse_global")
    print(f"[skeptic] global final = {base:.4f} (expect 10.6414)")
    for col in ["rmse_localclean_a1", "rmse_localclean_a05"]:
        v = pooled(col)
        print(f"[skeptic] {col:22} = {v:.4f}   Δvs_global={v-base:+.4f}  ({'>=global GO' if v <= base else 'WORSE no-go'})")
    print(f"\n[diag] CLEAN local EGFDL params (per-well detrend + range cap {RANGE_CAP:.0f}):")
    for col, gv in [("loc_c0", g['c0']), ("loc_c", g['c']), ("loc_a", g['a'])]:
        s = well[col]
        print(f"   {col:6} median={s.median():7.1f} (global {gv:7.1f})  p10={s.quantile(.1):7.1f} "
              f"p90={s.quantile(.9):7.1f}  frac_at_cap={float((s>RANGE_CAP-1).mean()):.2f}")
    print("[done] exp107_skeptic_well.csv")


if __name__ == "__main__":
    main()
