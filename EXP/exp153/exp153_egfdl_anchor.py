"""
exp153 v7 — EGFDL anchor from KNOWN build (leak-free) as a per-well constant level.

Cleanest possible 'geosteer formula': the eval zone sits in EGFDL at a roughly constant
TVT. Estimate that constant TVT level (delta vs TVT_PS) by registering the KNOWN build-
zone GR (which has true TVT) onto the typewell EGFDL GR(TVT), then predicting the eval
delta as the EGFDL-center implied by the registration. Two clean variants:

 (V1) ANCHOR-SHIFT: find s = best constant TVT shift aligning known build GR to typewell
      GR(TVT). Then eval TVT-level prediction = persistence (already anchored at PS, so
      this is a sanity that s adds nothing) -> here we instead predict the EGFDL midpoint.
 (V2) EGFDL-CENTER: predict eval delta = (typewell EGFDL center TVT, anchored by s) - TVT_PS.
      i.e. assume the bit geosteers to the MIDDLE of EGFDL. Clean, no GR-per-point.

Honest 773 CV, delta space, persistence sanity 15.9099.
This tests whether the FORMATION GEOMETRY (where EGFDL sits) beats persistence's level.
"""
import pandas as pd, numpy as np, sys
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
    return float(hw["TVT_input"].iloc[ps]), float(hw["Z"].iloc[ps])


def egfdl_ref(tw):
    ref = tw[tw["Geology"] == "EGFDL"].dropna(subset=["GR", "TVT"])
    if len(ref) < 5:
        return None, None
    t = ref["TVT"].values.astype(float); g = ref["GR"].values.astype(float)
    o = np.argsort(t); return t[o], g[o]


def anchor_shift(hw, ref_tvt, ref_gr):
    """s minimizing GR mismatch of KNOWN build rows mapped to typewell EGFDL GR(TVT+s)."""
    known = hw[hw["TVT_input"].notna()].dropna(subset=["GR"])
    if len(known) < 10:
        return None
    tk = known["TVT_input"].values.astype(float)
    gk = known["GR"].values.astype(float)
    grid = np.arange(-40, 40.5, 1.0)
    best, bs = 1e18, 0.0
    for s in grid:
        gi = np.interp(tk + s, ref_tvt, ref_gr, left=np.nan, right=np.nan)
        m = np.isfinite(gi)
        if m.sum() < 5:
            continue
        c = np.mean((gk[m] - gi[m]) ** 2)
        if c < best:
            best, bs = c, s
    return bs


def run():
    D = H.load(); wids = pd.unique(D["well"]); target = D["target"]; n = len(target)
    pred_center = np.zeros(n)  # V2 EGFDL center
    pred_shift_diag = []       # how well does anchor shift recover (diagnostic)
    pos = 0
    for wid in wids:
        hw, tw = load_well(wid)
        n_ez = hw["TVT_input"].isna().sum()
        tvt_ps, z_ps = ps_info(hw)
        ref_tvt, ref_gr = egfdl_ref(tw)
        if ref_tvt is None:
            pos += n_ez; continue
        s = anchor_shift(hw, ref_tvt, ref_gr)
        if s is None:
            pos += n_ez; continue
        # aligned typewell EGFDL in well frame: well_TVT = tw_TVT - s
        # (since GR(tw_TVT) ~ GR_known(tw_TVT - s) i.e. known TVT = tw_TVT - s)
        eg_center_tw = 0.5 * (ref_tvt.min() + ref_tvt.max())
        well_center = eg_center_tw - s
        pred_center[pos:pos+n_ez] = well_center - tvt_ps
        # diagnostic: where is true eval level vs predicted center
        ez = hw[hw["TVT_input"].isna()]
        true_mid = np.median(ez["TVT"].values)
        pred_shift_diag.append((true_mid - tvt_ps, well_center - tvt_ps))
        pos += n_ez
    print("persistence:", round(H.rmse(np.zeros(n), target), 4))
    print("EGFDL-center anchored (V2):", round(H.rmse(pred_center, target), 4))
    diag = np.array(pred_shift_diag)
    if len(diag):
        true_d, pred_d = diag[:, 0], diag[:, 1]
        print(f"  per-well true eval delta vs predicted center: corr {np.corrcoef(true_d, pred_d)[0,1]:.3f}")
        print(f"  true delta std {true_d.std():.2f}ft, pred-center delta std {pred_d.std():.2f}ft")
        print(f"  RMS(true - pred_center) {np.sqrt(np.mean((true_d-pred_d)**2)):.2f}ft (vs persist RMS(true) {np.sqrt(np.mean(true_d**2)):.2f}ft)")


if __name__ == "__main__":
    run()
