"""
exp153 — GEOSTEERING SINGLE-FORMATION REFRAME.

Core idea: ~93% of eval points are geosteered to stay in EGFDL. The typewell gives
EGFDL's GR signature as a function of TVT (Geology=='EGFDL' rows). To predict the
TVT of an eval point, REGISTER the eval-zone GR to the typewell EGFDL GR(TVT) curve.

Restricting the GR registration to the EGFDL sub-interval (smaller, better-posed)
should reduce multimodality vs full-column registration.

We measure honest 773 pooled CV in DELTA space (pred TVT - TVT_PS), persistence sanity 15.9099.

This script: builds per-well predictions by GR registration and compares
  - full-column typewell registration
  - EGFDL-restricted typewell registration
against persistence (0) and exp116 (read its per-well dip if needed).
"""
import pandas as pd, numpy as np, os, sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H

ROOT = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction"
TRAIN = f"{ROOT}/input/train"


def load_well(wid):
    hw = pd.read_csv(f"{TRAIN}/{wid}__horizontal_well.csv")
    tw = pd.read_csv(f"{TRAIN}/{wid}__typewell.csv")
    return hw, tw


def ps_info(hw):
    known = hw["TVT_input"].notna().values
    ps = np.where(known)[0][-1]
    return ps, hw["TVT_input"].iloc[ps], hw["Z"].iloc[ps]


def smooth_gr(gr, tvt, sigma_ft=2.0):
    """Gaussian smoothing of GR(tvt) onto regular grid step 0.5ft for matching."""
    m = np.isfinite(gr) & np.isfinite(tvt)
    gr, tvt = gr[m], tvt[m]
    if len(tvt) < 5:
        return None, None
    order = np.argsort(tvt)
    return tvt[order], gr[order]


def register_eval(hw, tw, restrict_egfdl=True, sigma=2.0, prior_w=0.0,
                  tvt_ps=None, dz=None):
    """For each eval point with GR, find typewell TVT minimizing GR mismatch within a
    local window. Returns predicted delta (TVT_pred - TVT_PS) per eval row (NaN where no GR)."""
    ps, tvt_ps, z_ps = ps_info(hw)
    ez = hw[hw["TVT_input"].isna()]
    # typewell reference
    if restrict_egfdl:
        ref = tw[tw["Geology"] == "EGFDL"]
    else:
        ref = tw
    ref = ref.dropna(subset=["GR", "TVT"])
    if len(ref) < 5:
        return None
    ref_tvt = ref["TVT"].values
    ref_gr = ref["GR"].values
    order = np.argsort(ref_tvt)
    ref_tvt, ref_gr = ref_tvt[order], ref_gr[order]

    # eval GR
    eg = ez["GR"].values
    ez_dz = ez["Z"].values - z_ps
    # persistence prior on TVT: TVT_PS (delta 0)
    pred_tvt = np.full(len(ez), np.nan)
    for i in range(len(ez)):
        g = eg[i]
        if not np.isfinite(g):
            continue
        # mismatch = |ref_gr - g| ; nearest-GR match in typewell EGFDL
        d = np.abs(ref_gr - g)
        # optional prior: penalize TVT far from persistence (TVT_PS)
        if prior_w > 0:
            d = d + prior_w * np.abs(ref_tvt - tvt_ps)
        j = np.argmin(d)
        pred_tvt[i] = ref_tvt[j]
    return pred_tvt - tvt_ps, ez.index.values


def main():
    D = H.load()
    wids = pd.unique(D["well"])
    # align: we need to fill a global delta array matching D order.
    # D["well"] gives well per eval point in order; build index mapping.
    target = D["target"]
    well = D["well"]
    n = len(target)

    # Build full-column and egfdl preds (point-by-point nearest GR match)
    pred_full = np.zeros(n)   # default persistence (0)
    pred_eg = np.zeros(n)
    # track per-point eval order: D is in well order, well-internal MD ascending.
    # We'll reconstruct by iterating wells and matching counts.
    # Get eval indices per well from raw csv (TVT_input NaN), in MD order.
    pos = 0
    counts_ok = True
    for wid in wids:
        hw, tw = load_well(wid)
        ez_mask = hw["TVT_input"].isna().values
        n_ez = ez_mask.sum()
        # sanity: matches D count for this well
        n_d = (well == wid).sum()
        if n_ez != n_d:
            print(f"COUNT MISMATCH {wid}: csv {n_ez} vs D {n_d}")
            counts_ok = False
        sl = slice(pos, pos + n_ez)
        # full
        rf = register_eval(hw, tw, restrict_egfdl=False)
        re = register_eval(hw, tw, restrict_egfdl=True)
        if rf is not None:
            dfull, _ = rf
            ok = np.isfinite(dfull)
            arr = np.zeros(n_ez); arr[ok] = dfull[ok]
            pred_full[sl] = arr
        if re is not None:
            deg, _ = re
            ok = np.isfinite(deg)
            arr = np.zeros(n_ez); arr[ok] = deg[ok]
            pred_eg[sl] = arr
        pos += n_ez
    print("counts_ok", counts_ok, "filled", pos, "of", n)

    print("\n=== RESULTS (pooled honest CV, delta space) ===")
    print(f"persistence       : {H.rmse(np.zeros(n), target):.4f}")
    print(f"reg full-column   : {H.rmse(pred_full, target):.4f}")
    print(f"reg EGFDL-restrict: {H.rmse(pred_eg, target):.4f}")
    np.savez(f"{ROOT}/EXP/exp153/preds_naive_reg.npz",
             pred_full=pred_full, pred_eg=pred_eg, target=target, well=well)


if __name__ == "__main__":
    main()
