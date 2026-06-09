"""
Adversarial verification of exp036b claim (1): "sign(slope)·mismatch sign-fix fails (~54.6% wells positive)".
Goal (adversarial): is the FAILURE a parameter artifact of smooth-window-7? Find a setting that WORKS.

We re-derive the local typewell-GR slope at smoothing windows {3,7,15,31,61}, and ALSO try:
  - anchor = uk_abs instead of lin2_abs (changes where on typewell we evaluate the slope)
  - sign source = sign of local cross-correlation between observed-GR window and typewell-GR window
    (instead of sign(typewell slope)).

For each setting we measure, on all 773 wells (full, leak-free):
  - per-well positive-corr rate (% of wells with corr(e, signed_feature) > 0)  -- the 54.6% number
  - median |corr|
  - grouped-5fold linear ridge residual RMSE (e-reduction) vs baseline gr-only (8.49)

Decision:
  robust failure  : ALL settings  pos-rate < ~55%  AND  CV not meaningfully < baseline 8.49
  refute          : SOME setting   pos-rate > 70%  AND  CV <= 8.46
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "input" / "train"
FEAT = ROOT / "EXP" / "exp035" / "exp035_features.npz"
NPZ = HERE / "exp036b_implied.npz"

LIN2_A, LIN2_B = 0.62727, 0.70731
SMOOTH_WS = [3, 7, 15, 31, 61]
CROSS_WS = [15, 31, 61]   # observed-vs-typewell local cross-correlation half-context (in TVT ft, ~grid)


def log(s=""):
    print(s, flush=True)


def smooth(x, w):
    if w <= 1 or len(x) < w:
        return x.copy()
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def safe_corr(a, b):
    if len(a) < 8:
        return np.nan
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-9 or sb < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def pooled(x):
    return float(np.sqrt(np.mean(x ** 2)))


# -------------------------------------------------------------------------
# Build all signed-mismatch variants in one pass over the raw files.
# -------------------------------------------------------------------------
def build():
    d = np.load(FEAT, allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64)
    uk = d["uk_delta"].astype(np.float64)
    target = d["target"].astype(np.float64)
    gr_z = d["gr_z"].astype(np.float64)
    dgr = d["dgr"].astype(np.float64)
    dz = d["dz_dmd"].astype(np.float64)
    well = d["well"].astype(str)
    group = d["group"].astype(int)
    M = len(target)
    lin2 = LIN2_A * sel + LIN2_B * uk
    e = target - lin2

    order = list(dict.fromkeys(well.tolist()))
    bounds = []
    pos = 0
    for wid in order:
        sz = 0
        j = pos
        while j < M and well[j] == wid:
            sz += 1; j += 1
        bounds.append((wid, pos, pos + sz)); pos += sz

    # buffers: for each anchor (lin2/uk) and each smooth window -> signed mismatch
    out = {}
    for anchor in ["lin2", "uk"]:
        for w in SMOOTH_WS:
            out[f"sgn_{anchor}_w{w}"] = np.zeros(M)
    out["mm_raw_lin2"] = np.zeros(M)   # the raw (sign-scrambled) reference, lin2 anchor
    out["mm_raw_uk"] = np.zeros(M)
    for w in CROSS_WS:
        out[f"sgn_cross_w{w}"] = np.zeros(M)   # cross-correlation-sign fix (lin2 anchor)

    for k, (wid, a, b) in enumerate(bounds):
        sz = b - a
        hw = pd.read_csv(TRAIN / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN / f"{wid}__typewell.csv")
        ev = hw["TVT_input"].isna().values
        kn = ~ev
        last_known = float(hw["TVT_input"].values[kn][-1])

        tw_s = tw.sort_values("TVT")
        tw_tvt = tw_s["TVT"].values.astype(float)
        tw_gr_raw = tw_s["GR"].values.astype(float)
        tw_gr_mean = np.nanmean(tw_gr_raw)
        tw_gr = np.where(np.isfinite(tw_gr_raw), tw_gr_raw, tw_gr_mean)

        gr_raw = hw["GR"].values.astype(float)
        gr_interp = (hw["GR"].interpolate(limit_direction="both")
                     .fillna(tw_gr_mean).values.astype(float))
        gk = gr_raw[kn]
        tw_at_k = np.interp(hw["TVT_input"].values[kn], tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(gk - tw_at_k), 10.0, 60.0))

        # anchored absolute TVT predictions
        lin2_abs = last_known + lin2[a:b]
        uk_abs = last_known + uk[a:b]

        exp_gr_lin2 = np.interp(lin2_abs, tw_tvt, tw_gr)
        exp_gr_uk = np.interp(uk_abs, tw_tvt, tw_gr)
        raw_lin2 = gr_interp[ev] - exp_gr_lin2
        raw_uk = gr_interp[ev] - exp_gr_uk
        out["mm_raw_lin2"][a:b] = np.clip(raw_lin2 / gs, -6, 6)
        out["mm_raw_uk"][a:b] = np.clip(raw_uk / gs, -6, 6)

        # slope-sign fix across smoothing windows and anchors
        for w in SMOOTH_WS:
            tw_gr_sm = smooth(tw_gr, w)
            tw_slope = np.gradient(tw_gr_sm, tw_tvt) if len(tw_tvt) > 3 else np.zeros_like(tw_tvt)
            for anchor, abs_, raw_, mmr_key in [
                ("lin2", lin2_abs, raw_lin2, "mm_raw_lin2"),
                ("uk", uk_abs, raw_uk, "mm_raw_uk"),
            ]:
                slope_ev = np.interp(abs_, tw_tvt, tw_slope)
                mmr = np.clip(raw_ / gs, -6, 6)
                out[f"sgn_{anchor}_w{w}"][a:b] = np.sign(slope_ev) * mmr

        # cross-correlation sign fix (lin2 anchor):
        # at each eval point, take observed-GR local window (along MD) and typewell-GR local window
        # (along TVT, centered at lin2_abs). sign = sign(corr(obs_win, tw_win)).
        # If GR truly tracks TVT, obs going up where typewell goes up -> +1; flip aligns mismatch.
        mmr_lin2 = out["mm_raw_lin2"][a:b]
        obs_ev = gr_interp[ev]              # observed GR over eval zone (length sz)
        # precompute eval-zone TVT positions on typewell grid for window slicing
        for w in CROSS_WS:
            half = w
            sgn = np.zeros(sz)
            # observed local context: indices in eval zone
            for i in range(sz):
                # observed window along eval-zone MD (1ft spacing)
                lo_o = max(0, i - half); hi_o = min(sz, i + half + 1)
                ow = obs_ev[lo_o:hi_o]
                # typewell window along TVT centered at lin2_abs[i]
                t0 = lin2_abs[i]
                # sample typewell GR at the SAME relative offsets as the observed window,
                # mapped through the predicted TVT trajectory so both are functions of along-hole position.
                tvt_rel = lin2_abs[lo_o:hi_o]      # predicted TVT at those obs positions
                twg = np.interp(tvt_rel, tw_tvt, tw_gr)
                c = safe_corr(ow - ow.mean(), twg - twg.mean()) if len(ow) >= 8 else np.nan
                sgn[i] = np.sign(c) if np.isfinite(c) and c != 0 else 0.0
            out[f"sgn_cross_w{w}"][a:b] = sgn * mmr_lin2

        if (k + 1) % 150 == 0:
            log(f"  ...built {k+1}/{len(bounds)} wells")

    return dict(e=e, gr_z=gr_z, dgr=dgr, dz=dz, group=group, bounds=bounds, **out)


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------
def per_well_corr_stats(e, x, bounds, minn=50):
    cs = []
    for wid, a, b in bounds:
        if b - a >= minn:
            cs.append(safe_corr(e[a:b], x[a:b]))
    cs = np.array([c for c in cs if np.isfinite(c)])
    pos = float(np.mean(cs > 0))
    medabs = float(np.median(np.abs(cs)))
    medsgn = float(np.median(cs))
    return pos, medabs, medsgn, len(cs)


def grouped_cv(cols, e, grp, M, cap=8.0, alpha=10.0):
    X = np.column_stack(cols).astype(np.float32)
    gkf = GroupKFold(n_splits=5)
    pred = np.zeros(M)
    for tr, te in gkf.split(X, e, grp):
        sc = StandardScaler().fit(X[tr])
        rg = Ridge(alpha=alpha).fit(sc.transform(X[tr]), e[tr])
        pred[te] = np.clip(rg.predict(sc.transform(X[te])), -cap, cap)
    return pooled(e - pred)


def main():
    F = build()
    e = F["e"]; M = len(e); bounds = F["bounds"]; grp = F["group"]
    gz, dgr, dz = F["gr_z"], F["dgr"], F["dz"]
    base_resid = pooled(e)
    log(f"\n=== lin2 residual RMSE (floor) = {base_resid:.4f} ===")

    # baseline gr-only CV (the 8.49 reference)
    base_cv = grouped_cv([gz, dgr, dz], e, grp, M)
    log(f"=== baseline gr-only grouped-5fold CV = {base_cv:.4f} ===\n")

    # raw (sign-scrambled) references
    for key in ["mm_raw_lin2", "mm_raw_uk"]:
        pos, medabs, medsgn, n = per_well_corr_stats(e, F[key], bounds)
        log(f"  RAW {key:14s} : pos-rate {pos:5.1%}  med|corr| {medabs:.3f}  med-signed {medsgn:+.3f}  (n={n})")
    log("")

    log("=== sign(slope)·mismatch across smoothing windows x anchors ===")
    log(f"  {'setting':22s} | {'pos-rate':>8} | {'med|corr|':>9} | {'med-signed':>10} | {'+mm CV':>7} | {'dCV-base':>8}")
    results = {}
    for anchor in ["lin2", "uk"]:
        for w in SMOOTH_WS:
            key = f"sgn_{anchor}_w{w}"
            x = F[key]
            pos, medabs, medsgn, n = per_well_corr_stats(e, x, bounds)
            # CV: add this signed mismatch to gr-only baseline
            cv = grouped_cv([gz, dgr, dz, x], e, grp, M)
            results[key] = (pos, medabs, cv)
            log(f"  {key:22s} | {pos:8.1%} | {medabs:9.3f} | {medsgn:+10.3f} | {cv:7.4f} | {cv-base_cv:+8.4f}")
    log("")

    log("=== cross-correlation-sign fix (anchor=lin2) ===")
    log(f"  {'setting':22s} | {'pos-rate':>8} | {'med|corr|':>9} | {'med-signed':>10} | {'+mm CV':>7} | {'dCV-base':>8}")
    for w in CROSS_WS:
        key = f"sgn_cross_w{w}"
        x = F[key]
        pos, medabs, medsgn, n = per_well_corr_stats(e, x, bounds)
        cv = grouped_cv([gz, dgr, dz, x], e, grp, M)
        results[key] = (pos, medabs, cv)
        log(f"  {key:22s} | {pos:8.1%} | {medabs:9.3f} | {medsgn:+10.3f} | {cv:7.4f} | {cv-base_cv:+8.4f}")
    log("")

    # combined: best signed feature + does stacking ALL windows help (let ridge pick)?
    log("=== adversarial combo: throw ALL signed variants at ridge (let it pick) ===")
    all_cols = [gz, dgr, dz] + [F[f"sgn_lin2_w{w}"] for w in SMOOTH_WS] \
               + [F[f"sgn_uk_w{w}"] for w in SMOOTH_WS] + [F[f"sgn_cross_w{w}"] for w in CROSS_WS]
    cv_all = grouped_cv(all_cols, e, grp, M)
    log(f"  gr + ALL {len(all_cols)-3} signed variants : CV {cv_all:.4f}  (dCV-base {cv_all-base_cv:+.4f})")

    # verdict numbers
    best_pos = max(v[0] for v in results.values())
    best_cv = min(v[2] for v in results.values())
    best_cv_key = min(results, key=lambda k: results[k][2])
    best_pos_key = max(results, key=lambda k: results[k][0])
    log("\n=== SUMMARY ===")
    log(f"  best pos-rate over all settings : {best_pos:.1%}  ({best_pos_key})")
    log(f"  best +mm CV over all settings   : {best_cv:.4f}  ({best_cv_key})  vs base {base_cv:.4f}, floor {base_resid:.4f}")
    log(f"  all-variants ridge CV           : {cv_all:.4f}")
    refute = (best_pos > 0.70) and (min(best_cv, cv_all) <= 8.46)
    log(f"  REFUTE condition (pos>70% & CV<=8.46) : {refute}")


if __name__ == "__main__":
    main()
