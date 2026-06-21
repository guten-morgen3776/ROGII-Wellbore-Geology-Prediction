"""
exp101 PROBE 4 (ADVERSARIAL) — steelman the user's claim that GR<->pos-CHANGE
carries information about the DIP that GR<->TVT-change does not.

LEAD THESIS (to be refuted if possible):
  Because geology is indexed by TVT and Z is KNOWN everywhere,
      dpos = dTVT + dZ   with dZ KNOWN
  so any GR-derived prediction of dpos is just (GR-derived prediction of dTVT)
  shifted by the known dZ. => GR<->pos-change is informationally IDENTICAL to
  GR<->TVT-change. GR-change is BLIND to the dip (when the bit follows the layer,
  dpos=dZ, dTVT=0, GR is constant regardless of how steep the dip is).

ADVERSARIAL TESTS (try hard to break the thesis, FULL 773, EVAL ZONE):
  T1. Per-step chain rule on eval zone: corr(GR'(TVT)*dTVT, dGR) vs
      corr(GR'(TVT)*dpos, dGR). If pos framing is NOT worse => counterexample.
  T2. Cumulative/integrated regime: over eval-zone segments of growing length L,
      does GR (sensitivity-weighted cumulative dGR) predict cumulative dpos better
      than cumulative dTVT, AFTER accounting for known cumulative dZ?
      Equivalent reframing: predict (cumPos - cumZ) = cumTVT. If GR predicts cumPos
      better than cumTVT (beyond the trivial cumZ that GR knows nothing about),
      that's the counterexample.
  T3. The "dip is emergent" claim: does sign(GR-implied dTVT) accumulated over a
      segment recover the pos TREND (slope) better than it recovers the TVT trend?
  T4. Decomposition / regression: GR-derived feature -> predict dpos residual vs dTVT.

Default conclusion: thesis holds unless a concrete reproducible counterexample appears.
"""
import os, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(ROOT, "input", "train")

FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
TW_SMOOTH = 7
TW_STEP = 0.5


def _smooth(x, w):
    if w <= 1:
        return np.asarray(x, float)
    s = pd.Series(np.asarray(x, float))
    return s.rolling(w, center=True, min_periods=1).mean().values


def load_well(sid):
    hp = os.path.join(DATA_DIR, f"{sid}__horizontal_well.csv")
    tp = os.path.join(DATA_DIR, f"{sid}__typewell.csv")
    if not (os.path.exists(hp) and os.path.exists(tp)):
        return None
    h = pd.read_csv(hp)
    t = pd.read_csv(tp)
    if h["GR"].notna().sum() < 300:
        return None
    td = t.dropna(subset=["TVT", "GR"]).drop_duplicates("TVT").sort_values("TVT")
    if len(td) < 30:
        return None
    tvt_t = td["TVT"].values
    gr_t = td["GR"].values
    grid = np.arange(tvt_t.min(), tvt_t.max(), TW_STEP)
    gr_grid = np.interp(grid, tvt_t, gr_t)
    gr_grid_s = _smooth(gr_grid, TW_SMOOTH)
    slope_grid = np.gradient(gr_grid_s, grid)

    md = h["MD"].values.astype(float)
    Z = h["Z"].values.astype(float)
    tvt = h["TVT"].values.astype(float)
    gr_raw = h["GR"].values.astype(float)
    grpresent = np.isfinite(gr_raw)
    gr = pd.Series(gr_raw).interpolate(limit_direction="both").values
    tvt_input = h["TVT_input"].values.astype(float) if "TVT_input" in h.columns else np.full_like(md, np.nan)
    ps_mask = np.isfinite(tvt_input)          # PS / known zone
    pos = tvt + Z                             # structural-datum elevation

    return dict(sid=sid, md=md, Z=Z, tvt=tvt, pos=pos, gr=gr, grpresent=grpresent,
                ps_mask=ps_mask, tw_grid=grid, tw_slope=slope_grid,
                tw_tvt_min=float(grid.min()), tw_tvt_max=float(grid.max()))


def tw_slope_at(well, tvt_query):
    g = well["tw_grid"]
    s = np.interp(tvt_query, g, well["tw_slope"], left=np.nan, right=np.nan)
    out = np.where((tvt_query < well["tw_tvt_min"]) | (tvt_query > well["tw_tvt_max"]), np.nan, s)
    return out


def load_all(nwells=None):
    sids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(DATA_DIR, "*__horizontal_well.csv")))
    if nwells:
        sids = sids[:nwells]
    wells = []
    for i, sid in enumerate(sids):
        w = load_well(sid)
        if w is not None:
            wells.append(w)
        if (i + 1) % 150 == 0:
            print(f"  loaded {i+1}/{len(sids)} ({len(wells)} usable)", flush=True)
    print(f"loaded {len(wells)} usable wells", flush=True)
    return wells


# ---- windowed diffs restricted to EVAL ZONE (both endpoints in eval zone) ----
def windowed_eval(well, W):
    """Window diffs over W ft, both endpoints GR-present AND in eval zone.
    Uses TRUE tvt (known in train) to evaluate; slope evaluated at true tvt_mid.
    Returns dGR(obs), dTVT, dpos, dZ, slope(GR'(TVT)), tvt_mid."""
    md = well["md"]; gr = well["gr"]; tvt = well["tvt"]; pos = well["pos"]; Z = well["Z"]
    pres = well["grpresent"]; eval_zone = ~well["ps_mask"]
    n = len(md)
    if n <= W:
        return None
    dgr = gr[W:] - gr[:-W]
    dtvt = tvt[W:] - tvt[:-W]
    dpos = pos[W:] - pos[:-W]
    dZ = Z[W:] - Z[:-W]
    tvt_mid = 0.5 * (tvt[W:] + tvt[:-W])
    slope = tw_slope_at(well, tvt_mid)
    ok = (pres[W:] & pres[:-W] & eval_zone[W:] & eval_zone[:-W] & np.isfinite(slope))
    if ok.sum() == 0:
        return None
    return dict(dgr=dgr[ok], dtvt=dtvt[ok], dpos=dpos[ok], dZ=dZ[ok],
                slope=slope[ok], tvt_mid=tvt_mid[ok])


def pool_eval(wells, W):
    parts = [windowed_eval(w, W) for w in wells]
    parts = [p for p in parts if p is not None and len(p["dgr"]) > 0]
    keys = ("dgr", "dtvt", "dpos", "dZ", "slope", "tvt_mid")
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def safe_corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ============================================================================
# T1 — per-step chain rule on eval zone: dTVT framing vs dpos framing
# ============================================================================
def test1_perstep(wells, scales=(3, 5, 8, 12, 20, 30, 50)):
    print("\n=== T1: per-step chain rule on EVAL ZONE (dTVT vs dpos as the mover) ===")
    rows = []
    for W in scales:
        P = pool_eval(wells, W)
        slope, dgr = P["slope"], P["dgr"]
        # forward chain rule: predicted dGR = GR'(TVT) * (mover)
        c_tvt = safe_corr(slope * P["dtvt"], dgr)   # correct physics: mover=dTVT
        c_pos = safe_corr(slope * P["dpos"], dgr)   # pos framing: mover=dpos
        c_dZ = safe_corr(slope * P["dZ"], dgr)      # known geometry only
        # also raw (no sensitivity) correlations of dGR with each mover
        r_dgr_dtvt = safe_corr(dgr, P["dtvt"])
        r_dgr_dpos = safe_corr(dgr, P["dpos"])
        r_dgr_dZ = safe_corr(dgr, P["dZ"])
        rows.append(dict(W=W, n=len(dgr),
                         chain_dTVT=c_tvt, chain_dpos=c_pos, chain_dZ=c_dZ,
                         raw_dgr_dtvt=r_dgr_dtvt, raw_dgr_dpos=r_dgr_dpos,
                         raw_dgr_dZ=r_dgr_dZ))
        print(f"  W={W:3d}  n={len(dgr):8d}  chain[dTVT]={c_tvt:+.3f} "
              f"chain[dpos]={c_pos:+.3f} chain[dZ]={c_dZ:+.3f} | "
              f"raw(dGR,dTVT)={r_dgr_dtvt:+.3f} raw(dGR,dpos)={r_dgr_dpos:+.3f} "
              f"raw(dGR,dZ)={r_dgr_dZ:+.3f}", flush=True)
    return pd.DataFrame(rows)


# ============================================================================
# T2 — cumulative / integrated regime over eval-zone segments
#   For each well, take a contiguous eval-zone block. Anchor at its first point.
#   At offset L: cumTVT=tvt(L)-tvt(0), cumPos=pos(L)-pos(0), cumZ=Z(L)-Z(0).
#   GR feature: cumulative sensitivity-weighted dGR =
#       sum_k GR_step_k / slope_k  -> an *estimate* of cumTVT from GR alone
#   (each local GR step / local sensitivity ~= local dTVT; integrate).
#   Question: does GRest_cumTVT correlate with cumPos better than with cumTVT,
#   beyond the trivial cumZ contribution (which GR cannot know)?
# ============================================================================
def gr_integrated_dtvt(well, idx0, idx1, slope_floor):
    """Integrate per-step GR-implied dTVT over [idx0, idx1] (1ft steps).
    local dTVT_est = dGR_step / GR'(TVT). Use true tvt to evaluate slope
    (oracle sensitivity; this is generous to the GR side)."""
    gr = well["gr"]; tvt = well["tvt"]; pres = well["grpresent"]
    # per-step (1ft) signed dGR
    seg = np.arange(idx0, idx1 + 1)
    g = gr[seg]; tv = tvt[seg]; pr = pres[seg]
    dgr_step = np.diff(g)                       # length L
    tv_mid = 0.5 * (tv[1:] + tv[:-1])
    sl = tw_slope_at(well, tv_mid)
    valid = pr[1:] & pr[:-1] & np.isfinite(sl) & (np.abs(sl) > slope_floor)
    dtvt_est = np.zeros_like(dgr_step)
    dtvt_est[valid] = dgr_step[valid] / sl[valid]
    # clip absurd per-step estimates (low sensitivity blow-ups)
    dtvt_est = np.clip(dtvt_est, -5.0, 5.0)
    return np.cumsum(dtvt_est), valid


def test2_cumulative(wells, Ls=(8, 16, 32, 64, 128, 256), slope_floor=0.3):
    print("\n=== T2: cumulative integrated GR estimate vs cumPos / cumTVT ===")
    rows = []
    for L in Ls:
        GR_est, c_tvt, c_pos, c_pos_resid, c_zz = [], [], [], [], []
        for w in wells:
            eval_zone = ~w["ps_mask"]
            idx = np.where(eval_zone)[0]
            if len(idx) < L + 2:
                continue
            # contiguous eval block: take the longest run
            # (eval zone is the tail, generally contiguous)
            i0 = idx[0]
            # ensure contiguity for L steps
            if not np.all(eval_zone[i0:i0 + L + 1]):
                # find first contiguous run >= L+1
                runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
                runs = [r for r in runs if len(r) >= L + 1]
                if not runs:
                    continue
                i0 = runs[0][0]
            i1 = i0 + L
            cum_est, valid = gr_integrated_dtvt(w, i0, i1, slope_floor)
            if valid.sum() < max(4, L // 4):
                continue
            grE = cum_est[-1]
            cumTVT = w["tvt"][i1] - w["tvt"][i0]
            cumPos = w["pos"][i1] - w["pos"][i0]
            cumZ = w["Z"][i1] - w["Z"][i0]
            GR_est.append(grE); c_tvt.append(cumTVT); c_pos.append(cumPos)
            c_pos_resid.append(cumPos - cumZ)   # = cumTVT exactly (sanity)
            c_zz.append(cumZ)
        GR_est = np.array(GR_est); c_tvt = np.array(c_tvt)
        c_pos = np.array(c_pos); c_pos_resid = np.array(c_pos_resid); c_zz = np.array(c_zz)
        r_tvt = safe_corr(GR_est, c_tvt)
        r_pos = safe_corr(GR_est, c_pos)
        r_pos_resid = safe_corr(GR_est, c_pos_resid)
        r_zz = safe_corr(GR_est, c_zz)
        rows.append(dict(L=L, n=len(GR_est), r_GRest_cumTVT=r_tvt,
                         r_GRest_cumPos=r_pos, r_GRest_cumPosResid=r_pos_resid,
                         r_GRest_cumZ=r_zz,
                         std_cumTVT=float(np.std(c_tvt)) if len(c_tvt) else np.nan,
                         std_cumPos=float(np.std(c_pos)) if len(c_pos) else np.nan,
                         std_cumZ=float(np.std(c_zz)) if len(c_zz) else np.nan))
        print(f"  L={L:4d}  n={len(GR_est):4d}  r(GRest,cumTVT)={r_tvt:+.3f}  "
              f"r(GRest,cumPos)={r_pos:+.3f}  r(GRest,cumPos-cumZ)={r_pos_resid:+.3f}  "
              f"r(GRest,cumZ)={r_zz:+.3f} | std cumTVT={np.std(c_tvt):.2f} "
              f"cumPos={np.std(c_pos):.2f} cumZ={np.std(c_zz):.2f}", flush=True)
    return pd.DataFrame(rows)


# ============================================================================
# T3 — "dip emergent": does GR-implied slope of pos beat GR-implied slope of TVT?
#   Per well eval block of length L: fit a line to cum GR-est dTVT vs offset =>
#   that's the GR-derived per-ft drift estimate (a dTVT-rate). Compare it to
#   the TRUE per-ft TVT rate and the TRUE per-ft pos rate.
# ============================================================================
def test2b_decisive(wells, Ls=(32, 64, 128, 256), slope_floor=0.3):
    """DECISIVE adversarial test for the user's steelman.

    The only place pos *appears* to beat TVT is the long-scale cumulative regime,
    BUT cumPos = cumTVT + cumZ and (in eval zone) cumTVT & cumZ are CORRELATED
    (bit steers to follow dip). So r(GRest, cumPos) can exceed r(GRest, cumTVT)
    merely because cumPos carries cumZ which is correlated with the cumTVT the GR
    is actually estimating. To decide whether GR carries INDEPENDENT dip info:

      (A) partial corr of GRest with cumPos controlling for cumTVT
          -> if GR knows anything about the dip BEYOND the layer-step it estimates,
             this is > 0.  Thesis predicts ~0 (GR is blind to dip).
      (B) partial corr of GRest with cumZ controlling for cumTVT
          -> GR's apparent pos-skill must come from cumZ; if GR truly blind to dZ
             given cumTVT, this is ~0.
      (C) Does GRest predict cumZ at all (the pure dip/geometry)? r(GRest,cumZ).
    """
    print("\n=== T2b DECISIVE: is GR's pos-skill independent dip info or cumZ leakage? ===")
    rows = []
    for L in Ls:
        GR_est, cTVT, cPos, cZ = [], [], [], []
        for w in wells:
            eval_zone = ~w["ps_mask"]
            idx = np.where(eval_zone)[0]
            if len(idx) < L + 2:
                continue
            i0 = idx[0]
            if not np.all(eval_zone[i0:i0 + L + 1]):
                runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
                runs = [r for r in runs if len(r) >= L + 1]
                if not runs:
                    continue
                i0 = runs[0][0]
            i1 = i0 + L
            cum_est, valid = gr_integrated_dtvt(w, i0, i1, slope_floor)
            if valid.sum() < max(4, L // 4):
                continue
            GR_est.append(cum_est[-1])
            cTVT.append(w["tvt"][i1] - w["tvt"][i0])
            cPos.append(w["pos"][i1] - w["pos"][i0])
            cZ.append(w["Z"][i1] - w["Z"][i0])
        GR_est = np.array(GR_est); cTVT = np.array(cTVT)
        cPos = np.array(cPos); cZ = np.array(cZ)
        if len(GR_est) < 20:
            continue

        def pcorr(a, b, c):
            # partial corr of a,b controlling for c
            m = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
            a, b, c = a[m], b[m], c[m]
            if len(a) < 20:
                return np.nan
            ra = a - np.polyval(np.polyfit(c, a, 1), c)
            rb = b - np.polyval(np.polyfit(c, b, 1), c)
            if np.std(ra) < 1e-9 or np.std(rb) < 1e-9:
                return np.nan
            return float(np.corrcoef(ra, rb)[0, 1])

        pc_pos_given_tvt = pcorr(GR_est, cPos, cTVT)
        pc_z_given_tvt = pcorr(GR_est, cZ, cTVT)
        r_z = safe_corr(GR_est, cZ)
        r_tvt_z = safe_corr(cTVT, cZ)
        rows.append(dict(L=L, n=len(GR_est),
                         partial_GRest_cumPos_given_cumTVT=pc_pos_given_tvt,
                         partial_GRest_cumZ_given_cumTVT=pc_z_given_tvt,
                         r_GRest_cumZ=r_z, r_cumTVT_cumZ=r_tvt_z))
        print(f"  L={L:4d} n={len(GR_est):4d}  "
              f"partial r(GRest,cumPos | cumTVT)={pc_pos_given_tvt:+.3f}  "
              f"partial r(GRest,cumZ | cumTVT)={pc_z_given_tvt:+.3f}  "
              f"r(GRest,cumZ)={r_z:+.3f}  r(cumTVT,cumZ)={r_tvt_z:+.3f}", flush=True)
    return pd.DataFrame(rows)


def test3_slope(wells, L=128, slope_floor=0.3):
    print(f"\n=== T3: GR-derived per-ft drift (rate) vs true TVT-rate vs pos-rate (L={L}) ===")
    grRate, tvtRate, posRate, zRate = [], [], [], []
    for w in wells:
        eval_zone = ~w["ps_mask"]
        idx = np.where(eval_zone)[0]
        if len(idx) < L + 2:
            continue
        i0 = idx[0]
        if not np.all(eval_zone[i0:i0 + L + 1]):
            runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
            runs = [r for r in runs if len(r) >= L + 1]
            if not runs:
                continue
            i0 = runs[0][0]
        i1 = i0 + L
        cum_est, valid = gr_integrated_dtvt(w, i0, i1, slope_floor)
        if valid.sum() < L // 3:
            continue
        off = np.arange(1, L + 1)
        # GR-derived TVT rate = slope of cumulative est vs offset
        A = np.polyfit(off, cum_est, 1)[0]
        grRate.append(A)
        tvtRate.append((w["tvt"][i1] - w["tvt"][i0]) / L)
        posRate.append((w["pos"][i1] - w["pos"][i0]) / L)
        zRate.append((w["Z"][i1] - w["Z"][i0]) / L)
    grRate = np.array(grRate); tvtRate = np.array(tvtRate)
    posRate = np.array(posRate); zRate = np.array(zRate)
    r_tvt = safe_corr(grRate, tvtRate)
    r_pos = safe_corr(grRate, posRate)
    r_posresid = safe_corr(grRate, posRate - zRate)
    print(f"  n={len(grRate)}  r(GRrate,TVTrate)={r_tvt:+.3f}  "
          f"r(GRrate,POSrate)={r_pos:+.3f}  r(GRrate,POSrate-Zrate)={r_posresid:+.3f}")
    print(f"  std TVTrate={np.std(tvtRate):.4f} POSrate={np.std(posRate):.4f} "
          f"Zrate={np.std(zRate):.4f}  (per ft)")
    return dict(n=len(grRate), r_GRrate_TVTrate=r_tvt, r_GRrate_POSrate=r_pos,
                r_GRrate_POSrate_resid=r_posresid,
                std_TVTrate=float(np.std(tvtRate)), std_POSrate=float(np.std(posRate)),
                std_Zrate=float(np.std(zRate)))


# ============================================================================
# T4 — direct regression: GR feature predicting dpos-resid vs dTVT (identity check)
#   Per-step GR-implied dTVT_est as a single predictor. R2 against dTVT, against
#   dpos, and against (dpos - dZ). The identity dpos-dZ == dTVT means R2 must match.
# ============================================================================
def test4_regression(wells, W=8, slope_floor=0.3):
    print(f"\n=== T4: single GR-feature R2 against dTVT / dpos / (dpos-dZ)  (W={W}) ===")
    P = pool_eval(wells, W)
    slope = P["slope"]
    feat = np.where(np.abs(slope) > slope_floor, P["dgr"] / slope, 0.0)
    feat = np.clip(feat, -8, 8)

    def r2(y):
        m = np.isfinite(feat) & np.isfinite(y)
        x = feat[m]; yy = y[m]
        if len(x) < 50 or np.std(x) < 1e-9 or np.std(yy) < 1e-9:
            return np.nan
        b = np.polyfit(x, yy, 1)
        pred = np.polyval(b, x)
        ss_res = np.sum((yy - pred) ** 2)
        ss_tot = np.sum((yy - yy.mean()) ** 2)
        return 1 - ss_res / ss_tot

    r2_tvt = r2(P["dtvt"])
    r2_pos = r2(P["dpos"])
    r2_posresid = r2(P["dpos"] - P["dZ"])
    # the algebraic identity: dpos - dZ should equal dtvt to numerical precision
    iden_err = float(np.max(np.abs((P["dpos"] - P["dZ"]) - P["dtvt"])))
    print(f"  n={len(feat)}  R2(feat->dTVT)={r2_tvt:+.4f}  R2(feat->dpos)={r2_pos:+.4f}  "
          f"R2(feat->dpos-dZ)={r2_posresid:+.4f}")
    print(f"  identity max|(dpos-dZ)-dTVT| = {iden_err:.3e}  (must be ~0)")
    return dict(n=len(feat), R2_dTVT=r2_tvt, R2_dpos=r2_pos,
                R2_dpos_minus_dZ=r2_posresid, identity_err=iden_err)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None)
    args = ap.parse_args()
    print("=== exp101 PROBE 4 adversarial (GR<->pos-change vs GR<->TVT-change) ===", flush=True)
    wells = load_all(args.nwells)
    if not wells:
        print("no wells"); return

    df1 = test1_perstep(wells)
    df2 = test2_cumulative(wells)
    df2b = test2b_decisive(wells)
    d3 = test3_slope(wells)
    d4 = test4_regression(wells)

    df1.to_csv(os.path.join(HERE, "t1_perstep.csv"), index=False)
    df2.to_csv(os.path.join(HERE, "t2_cumulative.csv"), index=False)
    df2b.to_csv(os.path.join(HERE, "t2b_decisive.csv"), index=False)
    pd.DataFrame([d3]).to_csv(os.path.join(HERE, "t3_slope.csv"), index=False)
    pd.DataFrame([d4]).to_csv(os.path.join(HERE, "t4_regression.csv"), index=False)
    print("\nDONE. csv written to exp101/", flush=True)


if __name__ == "__main__":
    main()
