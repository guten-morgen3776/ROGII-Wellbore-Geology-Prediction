"""
ML regression approach (ML representative, vs. GR template matching).

Idea: learn a function  features -> dTVT (= TVT - anchorTVT)  from many training
wells, then generalise to unseen wells. Cross-well GroupKFold CV: each well is held
out exactly once; predictions are collected only when the well is on the held-out
side -> no leakage. Pooled RMSE over all eval points, plus per-well median RMSE.

Strict no-leak rule:
  - usable inputs: MD,X,Y,Z,GR (all rows, pre- & post-PS), TVT_input (non-NaN prefix
    only), Typewell (TVT,GR,Geology).
  - FORBIDDEN as features/targets: TVT (eval), formation tops ANCC..BUDA, TVT column.
  - anchor TVT (PS point) = last non-NaN TVT_input.
  - eval zone = rows where TVT_input is NaN.

Target: dTVT = TVT - anchor (learn continuity from PS point outward).
Model: LightGBM (GBDT). Fallback: sklearn HistGradientBoosting / GradientBoosting.

Run: python3 demo_ml.py
"""
import glob
import os
import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False
    from sklearn.ensemble import HistGradientBoostingRegressor

TRAIN_DIR = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input/train"
ROLL_WINDOWS = [15, 50, 150]  # ft windows for GR rolling stats

# dTVT turns out to be nearly unpredictable (flat persistence is a very strong
# baseline; linear slope-extrapolation of TVT_input explodes to RMSE ~65). The
# honest optimum is a heavily-shrunk GBDT: predict a small, regularised dTVT and
# scale it toward 0 so the model only nudges away from the anchor where confident.
SHRINK = 0.2  # multiply predicted dTVT by this before adding to anchor
LGB_PARAMS = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=15,
    min_child_samples=3000, subsample=0.7, subsample_freq=1,
    colsample_bytree=0.7, reg_lambda=10.0,
    random_state=42, n_jobs=-1, verbose=-1,
)


# ----------------------------------------------------------------------------
# Feature engineering (per well). Returns a DataFrame with one row per HW sample.
# ----------------------------------------------------------------------------
def build_features(hw_path, tw_path):
    hw = pd.read_csv(hw_path)
    tw = pd.read_csv(tw_path)

    md = hw["MD"].values.astype(float)
    x = hw["X"].values.astype(float)
    y = hw["Y"].values.astype(float)
    z = hw["Z"].values.astype(float)
    gr = hw["GR"].values.astype(float)
    ti = hw["TVT_input"].values.astype(float)
    tvt = hw["TVT"].values.astype(float)  # used ONLY to build the label, never a feature

    ti_notna = ~np.isnan(ti)
    anchor_idx = np.where(ti_notna)[0].max()  # PS point = last non-NaN TVT_input
    anchor_tvt = ti[anchor_idx]
    anchor_md = md[anchor_idx]
    anchor_x, anchor_y, anchor_z = x[anchor_idx], y[anchor_idx], z[anchor_idx]

    n = len(hw)
    feats = {}
    # --- geometry relative to PS point (no leakage; pure trajectory) ---
    feats["d_md"] = md - anchor_md            # along-hole distance from PS point
    feats["d_x"] = x - anchor_x
    feats["d_y"] = y - anchor_y
    feats["d_z"] = z - anchor_z               # vertical drop relative to PS (strong prior)
    feats["d_horiz"] = np.sqrt((x - anchor_x) ** 2 + (y - anchor_y) ** 2)
    # local trajectory slope dZ/dMD (dip proxy) over a small window
    dz = np.gradient(z, md)
    feats["dz_dmd"] = dz
    feats["dz_dmd_s50"] = pd.Series(dz).rolling(50, center=True, min_periods=1).mean().values

    feats["anchor_tvt"] = np.full(n, anchor_tvt)  # constant per well (level reference)
    feats["anchor_z"] = np.full(n, anchor_z)

    # local TVT_input slope just before the PS point (allowed: prefix is non-NaN).
    # carries weak short-range trend info; the GBDT can use it cautiously.
    k = 200
    lo = max(0, anchor_idx - k)
    if anchor_idx - lo >= 2:
        ps_slope = np.polyfit(md[lo:anchor_idx + 1], ti[lo:anchor_idx + 1], 1)[0]
    else:
        ps_slope = 0.0
    feats["ps_slope"] = np.full(n, ps_slope)
    feats["ps_slope_x_dmd"] = ps_slope * (md - anchor_md)  # damped extrapolation hint

    # --- GR features (interpolate missing, then rolling stats) ---
    gr_s = pd.Series(gr)
    feats["gr_isna"] = np.isnan(gr).astype(float)
    # interpolate along MD (1ft step) both directions, ffill/bfill the edges
    gr_filled = gr_s.interpolate(method="linear", limit_direction="both")
    gr_filled = gr_filled.ffill().bfill()
    # if a whole well had no GR at all, fall back to a neutral constant
    gr_filled = gr_filled.fillna(gr_filled.mean()).fillna(0.0)
    feats["gr"] = gr_filled.values
    for w in ROLL_WINDOWS:
        feats[f"gr_mean_{w}"] = gr_filled.rolling(w, center=True, min_periods=1).mean().values
        feats[f"gr_std_{w}"] = gr_filled.rolling(w, center=True, min_periods=1).std().fillna(0).values
    # GR gradient (rate of change) at two scales
    feats["gr_grad_15"] = np.gradient(gr_filled.rolling(15, center=True, min_periods=1).mean().values, md)
    feats["gr_grad_50"] = np.gradient(gr_filled.rolling(50, center=True, min_periods=1).mean().values, md)

    # --- Typewell-derived features ---
    # Typewell is a vertical GR-vs-TVT reference. We can use it as a prior on what TVT
    # the local GR corresponds to (this is exactly the GR-matching signal, exposed to ML).
    tw_tvt = tw["TVT"].values.astype(float)
    tw_gr = tw["GR"].values.astype(float)
    ok = ~np.isnan(tw_tvt) & ~np.isnan(tw_gr)
    tw_tvt = tw_tvt[ok]
    tw_gr = tw_gr[ok]
    order = np.argsort(tw_tvt)
    tw_tvt = tw_tvt[order]
    tw_gr = tw_gr[order]

    # 1) Typewell GR sampled at the anchor TVT (level the well is parked at)
    if len(tw_tvt) > 1:
        tw_gr_at_anchor = np.interp(anchor_tvt, tw_tvt, tw_gr)
    else:
        tw_gr_at_anchor = np.nan
    feats["tw_gr_at_anchor"] = np.full(n, tw_gr_at_anchor)

    # 2) best-match TVT: for each HW sample's GR, find the typewell TVT whose GR is closest,
    #    restricted to a plausible band around anchor (anchor +/- 60ft) to avoid wild jumps.
    band = 60.0
    lo, hi = anchor_tvt - band, anchor_tvt + band
    bmask = (tw_tvt >= lo) & (tw_tvt <= hi)
    if bmask.sum() >= 3:
        band_tvt = tw_tvt[bmask]
        band_gr = tw_gr[bmask]
    else:
        band_tvt = tw_tvt
        band_gr = tw_gr
    grv = feats["gr"]
    # vectorised nearest-GR match
    # |grv[:,None] - band_gr[None,:]| -> argmin ; band may be large but n*band ok per well
    # use smoothed GR (window 15) for matching to reduce noise
    grv_smooth = gr_filled.rolling(15, center=True, min_periods=1).mean().values
    diff = np.abs(grv_smooth[:, None] - band_gr[None, :])
    best = np.argmin(diff, axis=1)
    feats["tw_match_tvt"] = band_tvt[best]
    feats["tw_match_dtvt"] = band_tvt[best] - anchor_tvt  # candidate dTVT from matching
    feats["tw_match_grdiff"] = diff[np.arange(n), best]   # match quality (residual GR)

    df = pd.DataFrame(feats)
    df["__eval__"] = ~ti_notna           # eval mask (TVT_input NaN)
    df["__tvt__"] = tvt                  # truth (for label & scoring only)
    df["__anchor__"] = anchor_tvt
    df["__y__"] = tvt - anchor_tvt       # target dTVT
    return df


def main():
    files = sorted(glob.glob(os.path.join(TRAIN_DIR, "*__horizontal_well.csv")))[:50]
    wells = [os.path.basename(f).replace("__horizontal_well.csv", "") for f in files]

    print(f"Building features for {len(files)} wells ...")
    per_well = {}
    for f, w in zip(files, wells):
        tw_path = os.path.join(TRAIN_DIR, f"{w}__typewell.csv")
        per_well[w] = build_features(f, tw_path)

    feat_cols = [c for c in per_well[wells[0]].columns if not c.startswith("__")]

    # ---- cross-well GroupKFold: 5 folds (40 train / 10 eval each) ----
    n_folds = 5
    rng = np.random.RandomState(42)
    shuffled = list(wells)
    rng.shuffle(shuffled)
    folds = [shuffled[i::n_folds] for i in range(n_folds)]

    pred_by_well = {}
    for fi, val_wells in enumerate(folds):
        train_wells = [w for w in wells if w not in val_wells]
        # TRAIN on ALL rows of training wells (pre- & post-PS) where TVT truth exists.
        # (TVT truth of training wells is allowed; only TEST-well eval TVT is forbidden.)
        # TVT truth of TRAINING wells is allowed; only TEST-well eval TVT is forbidden.
        tr = pd.concat([per_well[w] for w in train_wells], ignore_index=True)
        tr = tr[np.isfinite(tr["__y__"])]
        Xtr = tr[feat_cols]
        ytr = tr["__y__"].values

        if HAVE_LGB:
            model = lgb.LGBMRegressor(**LGB_PARAMS)
            model.fit(Xtr, ytr)
        else:
            model = HistGradientBoostingRegressor(
                max_iter=LGB_PARAMS["n_estimators"],
                learning_rate=LGB_PARAMS["learning_rate"],
                max_leaf_nodes=LGB_PARAMS["num_leaves"],
                min_samples_leaf=LGB_PARAMS["min_child_samples"],
                l2_regularization=LGB_PARAMS["reg_lambda"],
                random_state=42,
            )
            model.fit(Xtr.values, ytr)

        for w in val_wells:
            dfw = per_well[w]
            ev = dfw[dfw["__eval__"]]
            if len(ev) == 0:
                continue
            Xev = ev[feat_cols] if HAVE_LGB else ev[feat_cols].values
            pdtvt = SHRINK * model.predict(Xev)   # shrink dTVT toward 0
            pred_tvt = ev["__anchor__"].values + pdtvt
            pred_by_well[w] = (pred_tvt, ev["__tvt__"].values)
        print(f"  fold {fi+1}/{n_folds} done (val {len(val_wells)} wells)")

    # ---- scoring ----
    all_pred, all_true, pw_rmse = [], [], []
    for w in wells:
        if w not in pred_by_well:
            continue
        p, t = pred_by_well[w]
        all_pred.append(p)
        all_true.append(t)
        pw_rmse.append(np.sqrt(np.mean((p - t) ** 2)))
    ap = np.concatenate(all_pred)
    at = np.concatenate(all_true)
    pooled = float(np.sqrt(np.mean((ap - at) ** 2)))
    permed = float(np.median(pw_rmse))

    # ---- flat persistence baseline (same 50 wells) ----
    fp_pred, fp_true = [], []
    for w in wells:
        dfw = per_well[w]
        ev = dfw[dfw["__eval__"]]
        fp_pred.append(ev["__anchor__"].values)
        fp_true.append(ev["__tvt__"].values)
    fpp = np.concatenate(fp_pred)
    fpt = np.concatenate(fp_true)
    flat_pooled = float(np.sqrt(np.mean((fpp - fpt) ** 2)))

    print("\n==== RESULTS (50 wells, cross-well CV) ====")
    print(f"model:                 {'LightGBM' if HAVE_LGB else 'HistGBR'}")
    print(f"ML pooled RMSE:        {pooled:.4f}")
    print(f"flat pooled RMSE:      {flat_pooled:.4f}")
    print(f"ML per-well median:    {permed:.4f}")
    print(f"n wells scored:        {len(pw_rmse)}")
    print(f"n eval points:         {len(ap)}")
    return pooled, flat_pooled, permed, len(pw_rmse)


if __name__ == "__main__":
    main()
