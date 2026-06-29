"""
exp153 step2: ADD GR-level-registration term on top of exp116 dip formula.

Per well, closed-form single level shift s* that aligns eval-zone horizontal GR to the
typewell GR-vs-TVT profile, evaluated at the DIP-FORMULA's predicted TVT.

  base TVT (dip formula):  T0(MD) = TVT_PS + dip_pred_delta(MD)
  typewell:  gr_tw(tvt)  (interpolant)
  shift s:   match horiz GR(MD) to gr_tw( T0(MD) + s )
  s* = argmin_s  sum_MD ( GR_horiz(MD) - gr_tw(T0(MD)+s) )^2   over a grid of s
  final pred_delta = dip_pred_delta + s*   (level correction)

This is LEAK-FREE: uses horizontal GR (known on eval), typewell GR/TVT (known), and the
dip prediction (leak-free). It does NOT use eval-zone target TVT.

We sweep: grid range of s, GR smoothing, robust loss, and a SHRINK kappa on s* (since GR
is underdetermined for absolute level, exp073/151). Compare to dip-only 12.15.
"""
import os, glob, sys
import numpy as np, pandas as pd

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
sys.path.insert(0, os.path.join(ROOT, "EXP/exp152")); import harness as H
TRAIN = os.path.join(ROOT, "input/train")

D = H.load()
well = D["well"]; target = D["target"]; md_since = D["md_since"]; dz = D["dz"]
bnd = np.where(well[1:] != well[:-1])[0] + 1
seg_start = np.concatenate([[0], bnd]); seg_end = np.concatenate([bnd, [len(well)]])
slices = {well[s]: (s, e) for s, e in zip(seg_start, seg_end)}

dipz = np.load(os.path.join(ROOT, "EXP/exp153/dip_cache.npz"), allow_pickle=True)
cases = list(dipz["cases"]); bd = dipz["bd"]; c0 = float(dipz["c"])
bd_map = {cs: bd[i] for i, cs in enumerate(cases)}

# dip prediction delta in harness space
dip_pred = np.zeros(len(target))
for case in cases:
    s, e = slices[case]
    dip_pred[s:e] = -c0 * (dz[s:e] - bd_map[case] * md_since[s:e])

print("dip-only", H.rmse(dip_pred, target))

# ---- per-well GR arrays (eval-zone horizontal GR + TVT_PS) and typewell GR(TVT) interpolant ----
def load_well(case):
    f = os.path.join(TRAIN, f"{case}__horizontal_well.csv")
    df = pd.read_csv(f)
    md, Z, TVT, TI, GR = df["MD"].values, df["Z"].values, df["TVT"].values, df["TVT_input"].values, df["GR"].values
    known = ~np.isnan(TI); ev = ~known
    ps = np.where(known)[0][-1]
    return dict(grh=GR[ev], tps=TVT[ps], n_ev=int(ev.sum()))

def load_tw(case):
    f = os.path.join(TRAIN, f"{case}__typewell.csv")
    df = pd.read_csv(f)
    tvt = df["TVT"].values; gr = df["GR"].values
    m = ~np.isnan(tvt) & ~np.isnan(gr)
    return tvt[m], gr[m]

# precompute per-well
WG = {}
for case in cases:
    w = load_well(case); tw_t, tw_g = load_tw(case)
    WG[case] = (w, tw_t, tw_g)

def gr_tw_interp(tw_t, tw_g, q):
    # tw_t may be descending; sort ascending
    o = np.argsort(tw_t)
    return np.interp(q, tw_t[o], tw_g[o], left=np.nan, right=np.nan)

def level_shift(case, T0, smax=30.0, ds=0.5):
    """closed-form-ish: grid search s in [-smax,smax] minimizing GR mismatch, return s*, and mismatch curve depth."""
    w, tw_t, tw_g = WG[case]
    grh = w["grh"]
    # eval-zone may have NaN GR (62% missing per memory) -> mask
    ok = ~np.isnan(grh)
    if ok.sum() < 30: return 0.0, 0.0
    grh = grh[ok]; T0v = T0[ok]
    ss = np.arange(-smax, smax + 1e-9, ds)
    best = (np.inf, 0.0); curve = []
    for s in ss:
        gq = gr_tw_interp(tw_t, tw_g, T0v + s)
        m = ~np.isnan(gq)
        if m.sum() < 30: curve.append(np.inf); continue
        # demean both (level-registration = shape match, GR has offset noise exp142)
        a = grh[m] - grh[m].mean(); b = gq[m] - gq[m].mean()
        err = np.mean((a - b) ** 2)
        curve.append(err)
        if err < best[0]: best = (err, s)
    return best[1], best[0]

# evaluate: pred = dip_pred + kappa * s*
results = {}
for smax in [20.0]:
    sstar = {}
    for case in cases:
        s, e = slices[case]
        T0 = WG[case][0]["tps"] + dip_pred[s:e]   # absolute TVT prediction of dip formula
        sv, depth = level_shift(case, T0, smax=smax)
        sstar[case] = sv
    sarr = np.array([sstar[c] for c in cases])
    print(f"smax={smax}: s* dist median {np.median(sarr):.2f} std {np.std(sarr):.2f} frac|s|>10 {np.mean(np.abs(sarr)>10):.2f}")
    for kap in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        pred = dip_pred.copy()
        for case in cases:
            s, e = slices[case]
            pred[s:e] = pred[s:e] + kap * sstar[case]
        r = H.rmse(pred, target)
        print(f"   kap={kap}: {r:.4f}")
