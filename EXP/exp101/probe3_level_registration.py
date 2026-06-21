"""
exp101 PROBE 3 — GR LEVEL registration of pos (= TVT + Z).

Thesis (lead): GR's information about pos is IDENTICAL (a known reindexing by the
KNOWN Z) to its info about TVT. GR's real contribution is LEVEL REGISTRATION: pin
the segment's constant pos OFFSET to the typewell curve via GR_tw(pos - Z); the dip
is then carried by known Z, not by a GR<->dip differential.

Method (per eval-zone segment of length L ft, treated as constant-pos):
  observed GR_h(MD) along segment, KNOWN Z(MD).
  For a grid of candidate constant pos offsets c:
     predict GR_pred(MD) = GR_tw( c - Z(MD) )
     misfit(c) = mean over segment of (GR_h - GR_pred)^2   (only GR-present rows,
                 only rows whose c-Z(MD) lies inside the typewell TVT support)
  pos_hat = argmin_c misfit(c).
  pos_true = median over segment of (TVT + Z)  (the actual constant-pos value).
  residual = pos_hat - pos_true.

We assume CONSTANT pos over a short segment. Reality: within the eval zone TVT is
nearly constant but Z dips, so pos = TVT+Z is NOT constant in general. To make the
"constant pos" assumption defensible we use SHORT segments and report the within-
segment pos drift so we know how much constant-pos is violated. We ALSO run a
"constant-TVT" variant where the candidate is a constant TVT offset (pos_cand(MD)
= c_tvt + Z(MD)); since geology is indexed by TVT and the eval zone is nearly flat
in TVT, this is the physically correct registration and is the apples-to-apples
comparison to exp073's "GR matches LEVEL to ~1API / 0.5ft" claim.

Reports:
  - residual |pos_hat - pos_true| distribution (median / RMS) for pos-grid registration
  - residual |tvt_hat - tvt_true| for the TVT-grid registration (the honest one)
  - per-segment pos drift (how far constant-pos is violated)
  - the GR misfit floor at the true offset (lateral heterogeneity noise, ~exp073's API)
  - fraction of segments where GR is present / typewell covers the band

Run: python probe3_level_registration.py [--nwells N] [--seglen L]
"""
import os, glob, argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(ROOT, "input", "train")

TW_STEP = 0.5      # typewell resample TVT step [ft]
TW_SMOOTH = 7      # typewell GR smoothing (0.5ft units) ~3.5ft


def _smooth(x, w):
    if w <= 1:
        return np.asarray(x, float)
    s = pd.Series(np.asarray(x, float))
    return s.rolling(w, center=True, min_periods=1).mean().values


def load_well(sid):
    hp = os.path.join(DATA, f"{sid}__horizontal_well.csv")
    tp = os.path.join(DATA, f"{sid}__typewell.csv")
    if not (os.path.exists(hp) and os.path.exists(tp)):
        return None
    h = pd.read_csv(hp)
    t = pd.read_csv(tp)
    if h["GR"].notna().sum() < 300:
        return None
    td = t.dropna(subset=["TVT", "GR"]).drop_duplicates("TVT").sort_values("TVT")
    if len(td) < 30:
        return None
    tvt_t = td["TVT"].values.astype(float)
    gr_t = td["GR"].values.astype(float)
    grid = np.arange(tvt_t.min(), tvt_t.max(), TW_STEP)
    gr_grid = np.interp(grid, tvt_t, gr_t)
    gr_grid_s = _smooth(gr_grid, TW_SMOOTH)

    md = h["MD"].values.astype(float)
    Z = h["Z"].values.astype(float)
    tvt = h["TVT"].values.astype(float)
    gr_raw = h["GR"].values.astype(float)
    grpresent = np.isfinite(gr_raw)
    tvt_input = h["TVT_input"].values.astype(float) if "TVT_input" in h.columns else np.full_like(md, np.nan)
    eval_mask = ~np.isfinite(tvt_input)   # eval zone = TVT_input NaN
    # persistence anchor = last KNOWN TVT before the eval zone (flat-persistence prediction)
    known = np.where(np.isfinite(tvt_input))[0]
    persist_tvt = float(tvt_input[known[-1]]) if len(known) else np.nan
    return dict(sid=sid, md=md, Z=Z, tvt=tvt, gr=gr_raw, grpresent=grpresent,
                eval_mask=eval_mask, persist_tvt=persist_tvt,
                tw_grid=grid, tw_gr=gr_grid_s,
                tw_tvt_min=float(grid.min()), tw_tvt_max=float(grid.max()))


def gr_tw_at(well, tvt_query):
    """typewell GR at given TVT (NaN outside support)."""
    g = well["tw_grid"]; gr = well["tw_gr"]
    out = np.interp(tvt_query, g, gr, left=np.nan, right=np.nan)
    bad = (tvt_query < well["tw_tvt_min"]) | (tvt_query > well["tw_tvt_max"])
    out = np.where(bad, np.nan, out)
    return out


def register_segment(well, idx, mode="pos", half_grid=40.0, step=0.25, prior_win=None,
                     persist_center=False):
    """prior_win: if set, restrict argmin search to +/- prior_win ft of the prior
    center. persist_center=False -> center on TRUE offset (oracle prior: tests GR's
    refinement ceiling given a perfect anchor). persist_center=True -> center on the
    REAL persistence anchor (last known TVT before eval zone): tests what GR ADDS over
    flat persistence. We also record persist_resid = (prior_center - truth) so we can
    see if GR registration beats just sitting at the persistence anchor."""
    """Register one eval-zone segment (row indices idx) to typewell GR.

    mode='pos' : candidate is constant pos offset c; pred = GR_tw(c - Z).
                 truth = median(TVT+Z).
    mode='tvt' : candidate is constant TVT offset c; pred = GR_tw(c) broadcast? No --
                 pred = GR_tw(c) is constant; but GR_h varies, so instead we let the
                 segment ride at constant TVT=c (pos = c + Z) -> pred = GR_tw(c)
                 (same value all rows) -- that throws away shape. Better: the honest
                 'follow the layer' model is constant TVT, but then predicted GR is
                 constant => only matches the MEAN. To keep shape we use the actual
                 small TVT structure? We instead define mode='tvt' as: candidate c is
                 the segment-constant TVT; pred GR is GR_tw(c) (scalar). misfit =
                 mean (GR_h - GR_tw(c))^2. This tests level/mean matching only.
    Returns dict with hat, true, resid, misfit_floor, n_used, drift, support_frac.
    """
    Z = well["Z"][idx]
    gr_h = well["gr"][idx]
    pres = well["grpresent"][idx]
    tvt = well["tvt"][idx]
    pos_true = np.median(tvt + Z)
    tvt_true = np.median(tvt)
    pos_drift = float((tvt + Z).max() - (tvt + Z).min())
    tvt_drift = float(tvt.max() - tvt.min())

    use = pres & np.isfinite(gr_h)
    n_used = int(use.sum())
    if n_used < 8:
        return None

    Zu = Z[use]; gru = gr_h[use]

    hg = prior_win if prior_win is not None else half_grid
    if mode == "pos":
        # persistence anchor for pos = persist_tvt + median Z of the segment
        center = (well["persist_tvt"] + np.median(Z)) if persist_center else pos_true
        if not np.isfinite(center):
            return None
        cands = np.arange(center - hg, center + hg + 1e-9, step)
        best_c = np.nan; best_m = np.inf; floor = np.nan
        for c in cands:
            tvt_q = c - Zu               # geology index along segment
            pred = gr_tw_at(well, tvt_q)
            ok = np.isfinite(pred)
            if ok.sum() < max(6, 0.5 * n_used):
                continue
            m = np.mean((gru[ok] - pred[ok]) ** 2)
            if m < best_m:
                best_m = m; best_c = c
        # misfit floor at the TRUE pos (lateral heterogeneity)
        tvt_q0 = pos_true - Zu
        pred0 = gr_tw_at(well, tvt_q0)
        ok0 = np.isfinite(pred0)
        floor = np.sqrt(np.mean((gru[ok0] - pred0[ok0]) ** 2)) if ok0.sum() >= 6 else np.nan
        support_frac = float(ok0.mean())
        if not np.isfinite(best_c):
            return None
        return dict(hat=best_c, true=pos_true, resid=best_c - pos_true,
                    persist_resid=center - pos_true,
                    misfit_floor=floor, misfit_at_hat=np.sqrt(best_m),
                    n_used=n_used, drift=pos_drift, support_frac=support_frac)

    elif mode == "tvt":
        # candidate = constant TVT; pred = GR_tw(c) scalar (follow-the-layer level match)
        center = well["persist_tvt"] if persist_center else tvt_true
        if not np.isfinite(center):
            return None
        cands = np.arange(center - hg, center + hg + 1e-9, step)
        preds = gr_tw_at(well, cands)              # vector over candidates (scalar each)
        best_c = np.nan; best_m = np.inf
        for c, p in zip(cands, preds):
            if not np.isfinite(p):
                continue
            m = np.mean((gru - p) ** 2)
            if m < best_m:
                best_m = m; best_c = c
        p0 = gr_tw_at(well, tvt_true)
        floor = np.sqrt(np.mean((gru - p0) ** 2)) if np.isfinite(p0) else np.nan
        if not np.isfinite(best_c):
            return None
        return dict(hat=best_c, true=tvt_true, resid=best_c - tvt_true,
                    persist_resid=center - tvt_true,
                    misfit_floor=floor, misfit_at_hat=np.sqrt(best_m),
                    n_used=n_used, drift=tvt_drift, support_frac=1.0)

    elif mode == "tvt_shape":
        # candidate = constant-TVT segment but USE the real per-row TVT structure:
        # ride at pos = (c) + Z? No. The honest constant-TVT-with-shape model:
        # we shift the whole TVT profile by a constant offset d and predict
        # GR_tw(tvt + d), find d. This keeps within-segment TVT micro-structure (shape)
        # and recovers the LEVEL offset d. resid = d (true offset is 0).
        d0 = (well["persist_tvt"] - tvt_true) if persist_center else 0.0
        if not np.isfinite(d0):
            return None
        cands = np.arange(d0 - hg, d0 + hg + 1e-9, step)
        tvtu = tvt[use]
        best_d = np.nan; best_m = np.inf
        for d in cands:
            pred = gr_tw_at(well, tvtu + d)
            ok = np.isfinite(pred)
            if ok.sum() < max(6, 0.5 * n_used):
                continue
            m = np.mean((gru[ok] - pred[ok]) ** 2)
            if m < best_m:
                best_m = m; best_d = d
        pred0 = gr_tw_at(well, tvtu)
        ok0 = np.isfinite(pred0)
        floor = np.sqrt(np.mean((gru[ok0] - pred0[ok0]) ** 2)) if ok0.sum() >= 6 else np.nan
        if not np.isfinite(best_d):
            return None
        return dict(hat=best_d, true=0.0, resid=best_d, persist_resid=d0,
                    misfit_floor=floor, misfit_at_hat=np.sqrt(best_m),
                    n_used=n_used, drift=tvt_drift, support_frac=float(ok0.mean()))


def segments_for_well(well, seglen):
    """Contiguous eval-zone segments of seglen rows (=ft), non-overlapping."""
    ev = np.where(well["eval_mask"])[0]
    if len(ev) < seglen:
        return []
    # split eval indices into contiguous runs (they should be contiguous after PS)
    runs = []
    start = ev[0]; prev = ev[0]
    for i in ev[1:]:
        if i == prev + 1:
            prev = i
        else:
            runs.append((start, prev)); start = i; prev = i
    runs.append((start, prev))
    segs = []
    for a, b in runs:
        n = b - a + 1
        k = n // seglen
        for j in range(k):
            s = a + j * seglen
            segs.append(np.arange(s, s + seglen))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwells", type=int, default=None)
    ap.add_argument("--seglen", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sids = sorted(os.path.basename(f).split("__")[0]
                  for f in glob.glob(os.path.join(DATA, "*__horizontal_well.csv")))
    rng = np.random.RandomState(args.seed)
    if args.nwells and args.nwells < len(sids):
        sids = list(rng.choice(sids, args.nwells, replace=False))

    # Two prior families:
    #  - 'oracle'  : prior centered on TRUE offset -> GR refinement CEILING given a
    #                perfect anchor. windows None(blind +/-40), 10, 5, 2 ft.
    #  - 'persist' : prior centered on REAL persistence anchor (last known TVT) ->
    #                what GR ADDS over flat persistence. windows 10, 5, 2 ft.
    PRIORS_ORACLE = [None, 10.0, 5.0, 2.0]
    PRIORS_PERSIST = [10.0, 5.0, 2.0]
    print(f"=== exp101 PROBE3 level registration  seglen={args.seglen}ft  nwells={len(sids)} ===")
    combos = []
    for m in ("pos", "tvt", "tvt_shape"):
        for p in PRIORS_ORACLE:
            combos.append((m, p, False))
        for p in PRIORS_PERSIST:
            combos.append((m, p, True))
    rows = {c: [] for c in combos}
    n_wells_used = 0
    for i, sid in enumerate(sids):
        w = load_well(sid)
        if w is None:
            continue
        n_wells_used += 1
        for idx in segments_for_well(w, args.seglen):
            for (mode, pw, pc) in combos:
                r = register_segment(w, idx, mode=mode, prior_win=pw, persist_center=pc)
                if r is not None:
                    r["sid"] = sid
                    rows[(mode, pw, pc)].append(r)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(sids)} wells")

    print(f"\nusable wells: {n_wells_used}")
    summary = {}
    for (mode, pw, pc) in combos:
        fam = "persist" if pc else "oracle"
        tag = f"{mode}_{fam}_w{('blind' if pw is None else int(pw))}"
        df = pd.DataFrame(rows[(mode, pw, pc)])
        if len(df) == 0:
            print(f"[{tag}] no segments"); continue
        df.to_csv(os.path.join(HERE, f"probe3_{tag}_seg{args.seglen}.csv"), index=False)
        ar = np.abs(df["resid"].values)
        rms = float(np.sqrt(np.mean(df["resid"].values ** 2)))
        # persistence-baseline RMS (sit at the prior center, no GR) for comparison
        if "persist_resid" in df.columns:
            pr = df["persist_resid"].values
            pr = pr[np.isfinite(pr)]
            persist_rms = float(np.sqrt(np.mean(pr ** 2))) if len(pr) else np.nan
            persist_med = float(np.median(np.abs(pr))) if len(pr) else np.nan
        else:
            persist_rms = persist_med = np.nan
        gain = (persist_rms - rms) if np.isfinite(persist_rms) else np.nan
        print(f"\n===== {tag}  (n_seg={len(df)}) =====")
        print(f"  |resid| median = {np.median(ar):.3f} ft   mean = {np.mean(ar):.3f}   GR-RMS = {rms:.3f}")
        print(f"  |resid| p25/p75/p90 = {np.percentile(ar,25):.2f}/{np.percentile(ar,75):.2f}/{np.percentile(ar,90):.2f}")
        print(f"  frac<0.5/<2/>10ft = {np.mean(ar<0.5):.3f}/{np.mean(ar<2.0):.3f}/{np.mean(ar>10.0):.3f}")
        if pc:
            print(f"  PERSIST baseline RMS = {persist_rms:.3f} (med {persist_med:.3f}) -> GR gain = {gain:+.3f} ft RMS")
        print(f"  misfit_floor(API@true) med = {df['misfit_floor'].median():.3f}   misfit_at_hat med = {df['misfit_at_hat'].median():.3f}")
        print(f"  within-seg drift med = {df['drift'].median():.3f} ft   support_frac med = {df['support_frac'].median():.3f}")
        summary[tag] = dict(mode=mode, family=fam, prior=('blind' if pw is None else pw),
                             n_seg=len(df), resid_med=float(np.median(ar)), resid_rms=rms,
                             persist_rms=persist_rms, gr_gain_rms=gain,
                             frac_lt05=float(np.mean(ar<0.5)), frac_lt2=float(np.mean(ar<2.0)),
                             frac_gt10=float(np.mean(ar>10.0)),
                             floor_med=float(df['misfit_floor'].median()),
                             at_hat_med=float(df['misfit_at_hat'].median()),
                             drift_med=float(df['drift'].median()))

    pd.DataFrame(summary).T.to_csv(os.path.join(HERE, f"probe3_summary_seg{args.seglen}.csv"))
    print("\ndone.")


if __name__ == "__main__":
    main()
