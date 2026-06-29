"""
exp153 v4 — does EGFDL registration add a SMALL CORRECTION on top of persistence?

The reframe improves local posedness (dominance 1.85 vs 1.10) but cross-well GR
fidelity is 12 API => absolute positioning fails. The only honest contribution is a
small correction relative to a good prior.

Build the prior = persistence (delta 0). Compute the windowed-EGFDL GR-match delta.
Then pred = alpha * match_delta + (1-alpha)*0, sweep alpha. Also try GRADIENT method:
local typewell EGFDL slope dGR/dTVT around prior -> delta = (g - g_prior)/slope, clipped.

Also test the GEOSTEER reframe as a LEVEL ANCHOR only: find best constant TVT offset
(per well) that aligns eval GR distribution to typewell EGFDL GR(TVT), applied as a
constant delta (since eval TVT is ~constant). This is the cleanest formula: ONE number
per well = the EGFDL level. Does it beat persistence's implicit level (TVT_PS)?
"""
import pandas as pd, numpy as np, os, sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = f"{ROOT}/input/train"


def load_well(wid):
    return (pd.read_csv(f"{TRAIN}/{wid}__horizontal_well.csv"),
            pd.read_csv(f"{TRAIN}/{wid}__typewell.csv"))


def ps_info(hw):
    known = hw["TVT_input"].notna().values
    ps = np.where(known)[0][-1]
    return ps, float(hw["TVT_input"].iloc[ps]), float(hw["Z"].iloc[ps])


def build_ref(tw):
    ref = tw[tw["Geology"] == "EGFDL"].dropna(subset=["GR", "TVT"])
    if len(ref) < 5:
        return None, None
    t = ref["TVT"].values.astype(float); g = ref["GR"].values.astype(float)
    o = np.argsort(t); return t[o], g[o]


def predict_well(hw, tw, method, W=8.0, alpha=0.3, clip=6.0):
    ps, tvt_ps, z_ps = ps_info(hw)
    ref_tvt, ref_gr = build_ref(tw)
    ez = hw[hw["TVT_input"].isna()]
    n = len(ez)
    if ref_tvt is None:
        return np.zeros(n)
    eg = ez["GR"].values.astype(float)
    pred = np.zeros(n)
    prior = tvt_ps
    for i in range(n):
        g = eg[i]
        if not np.isfinite(g):
            pred[i] = prior - tvt_ps; continue
        sel = np.abs(ref_tvt - prior) <= W
        if sel.sum() < 3:
            pred[i] = prior - tvt_ps; continue
        st, sg = ref_tvt[sel], ref_gr[sel]
        if method == "match":
            tmatch = st[np.argmin(np.abs(sg - g))]
            delta = (tmatch - tvt_ps)
            pred[i] = alpha * delta
        elif method == "gradient":
            # local slope dGR/dTVT
            A = np.vstack([st - prior, np.ones(len(st))]).T
            coef, *_ = np.linalg.lstsq(A, sg, rcond=None)
            slope = coef[0]
            g_prior = np.interp(prior, ref_tvt, ref_gr)
            if abs(slope) < 0.3:
                corr = 0.0
            else:
                corr = (g - g_prior) / slope
            corr = np.clip(corr, -clip, clip)
            pred[i] = (prior - tvt_ps) + alpha * corr
        prior = tvt_ps + pred[i]
    return pred


def constant_level(hw, tw):
    """ONE number per well: register the eval GR *distribution* to typewell EGFDL.
    Find constant offset s minimizing GR mismatch when eval GR is mapped to TVT_PS+s grid.
    Since eval TVT ~ constant, predict delta = s for all eval points.
    Use eval GR vs typewell EGFDL GR(TVT): for candidate constant TVT level L, the eval
    points (which span dz in Z) -> but TVT~const so just compare eval GR median to
    typewell GR at L. Robust: match sorted eval GR profile (by MD) is not aligned to TVT.
    Simplify: pick L (within +-30 of TVT_PS) minimizing |median(eval_gr) - tw_gr(L)| is
    too weak. Instead: the eval points trace the layer; use the KNOWN build to anchor.
    Here we just test: does median-GR level matching give a useful constant delta?"""
    ps, tvt_ps, z_ps = ps_info(hw)
    ref_tvt, ref_gr = build_ref(tw)
    ez = hw[hw["TVT_input"].isna()]
    n = len(ez)
    if ref_tvt is None:
        return np.zeros(n)
    eg = ez["GR"].values.astype(float)
    med = np.nanmedian(eg)
    if not np.isfinite(med):
        return np.zeros(n)
    # candidate levels near TVT_PS
    grid = np.arange(tvt_ps - 25, tvt_ps + 25.5, 1.0)
    gi = np.interp(grid, ref_tvt, ref_gr, left=np.nan, right=np.nan)
    cost = np.abs(gi - med)
    if np.all(~np.isfinite(cost)):
        return np.zeros(n)
    L = grid[np.nanargmin(cost)]
    return np.full(n, L - tvt_ps)


def run(method, **kw):
    D = H.load()
    wids = pd.unique(D["well"]); target = D["target"]; n = len(target)
    pred = np.zeros(n); pos = 0
    for wid in wids:
        hw, tw = load_well(wid)
        n_ez = hw["TVT_input"].isna().sum()
        if method == "const":
            p = constant_level(hw, tw)
        else:
            p = predict_well(hw, tw, method, **kw)
        pred[pos:pos + n_ez] = p; pos += n_ez
    return pred, target, D


if __name__ == "__main__":
    D = H.load(); target = D["target"]; n = len(target)
    print(f"persistence: {H.rmse(np.zeros(n), target):.4f}\n")
    for method, kw in [
        ("match", dict(W=8, alpha=0.15)),
        ("match", dict(W=8, alpha=0.05)),
        ("gradient", dict(W=8, alpha=0.3, clip=4)),
        ("gradient", dict(W=10, alpha=0.5, clip=6)),
        ("gradient", dict(W=6, alpha=0.2, clip=3)),
        ("const", {}),
    ]:
        pred, tgt, _ = run(method, **kw)
        r = H.rmse(pred, tgt)
        # diffuse screen vs persistence
        ds = H.diffuse_screen(pred, np.zeros(n), tgt, D["well"], Ks=(20,))
        print(f"{method:9s} {kw}: CV {r:.4f}  median_perwell_delta {ds['median_perwell_delta']:+.3f}  excl20 {ds['excl20_gain']:+.3f}")
