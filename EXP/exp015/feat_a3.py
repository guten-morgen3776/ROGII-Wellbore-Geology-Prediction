"""
exp015 / feat_a3 — FAMILY: typewell information content / ambiguity.

Hypothesis: The typewell GR(TVT) curve is the PF's likelihood lookup table. A flat /
repetitive / low-contrast / over-smooth typewell yields an uninformative (or aliased)
likelihood => the PF localizes poorly yet can be overconfident => distrust it, route to
persistence.

OBSERVABILITY: at test time we observe the full typewell (TVT,GR,Geology) for every well,
plus horizontal-well MD/X/Y/Z/GR for ALL rows (known + eval). We do NOT observe eval-zone
hw['TVT'] (that is the label). All features below are computed from the TYPEWELL curve and
from the KNOWN-zone last_tvt only. None touch eval-zone TVT. => fully deployable.

We build a battery of typewell-quality descriptors (global + windowed around last_tvt) and
write a feature table. Scoring is done by score_a3.py via the shared harness.
"""
import os, glob, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN_DIR = os.path.join(ROOT, 'input', 'train')


def load_well(wid):
    hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__typewell.csv'))
    return hw, tw


def _autocorr_len(y, max_lag):
    """lag at which normalized autocorrelation first drops below 1/e (correlation length)."""
    y = y - y.mean()
    denom = np.dot(y, y)
    if denom <= 0:
        return np.nan
    thr = 1.0 / np.e
    for lag in range(1, max_lag + 1):
        ac = np.dot(y[:-lag], y[lag:]) / denom
        if ac < thr:
            return float(lag)
    return float(max_lag)


def _max_offdiag_autocorr(y, min_lag, max_lag):
    """max normalized autocorrelation over lags in [min_lag,max_lag] (repetitiveness / aliasing).
    high => the curve repeats itself => PF can lock onto a wrong repeat."""
    y = y - y.mean()
    denom = np.dot(y, y)
    if denom <= 0 or max_lag <= min_lag:
        return np.nan
    best = -2.0
    hi = min(max_lag, len(y) - 1)
    for lag in range(min_lag, hi + 1):
        ac = np.dot(y[:-lag], y[lag:]) / denom
        if ac > best:
            best = ac
    return float(best) if best > -2 else np.nan


def feat_one(wid, dtvt=0.5):
    try:
        hw, tw = load_well(wid)
        tw_s = tw.sort_values('TVT')
        tvt = tw_s['TVT'].values.astype(float)
        gr_raw = tw_s['GR'].values.astype(float)
        if len(tvt) < 8:
            return dict(wid=wid, error='tw<8')

        kn = hw[hw['TVT_input'].notna()]
        ev = hw[hw['TVT_input'].isna()]
        if len(kn) == 0 or len(ev) == 0:
            return dict(wid=wid, error='no kn/ev')
        last_tvt = float(kn.iloc[-1]['TVT_input'])

        # ----- regularize the GR(TVT) curve onto a uniform grid (PF interps anyway) -----
        gr = pd.Series(gr_raw).interpolate(limit_direction='both').values
        if np.isnan(gr).all():
            return dict(wid=wid, error='gr all nan')
        gr = np.where(np.isnan(gr), np.nanmean(gr), gr)
        # uniform resample at the native step (already ~uniform but be safe)
        lo, hi = tvt[0], tvt[-1]
        span = hi - lo
        if span <= 0:
            return dict(wid=wid, error='span<=0')
        grid = np.arange(lo, hi + dtvt * 0.5, dtvt)
        g = np.interp(grid, tvt, gr)
        N = len(g)
        if N < 8:
            return dict(wid=wid, error='grid<8')

        # ---------- 0) sampling density ----------
        tw_density = len(tvt) / span                       # samples per ft of TVT
        # n_tw already in master; tw_tvt_span already in master

        # ---------- 1) dynamic range & SNR ----------
        p5, p50, p95 = np.percentile(g, [5, 50, 95])
        dyn_range = p95 - p5
        diffs = np.abs(np.diff(g))
        mad_local = np.median(diffs) if len(diffs) else np.nan      # median |local step|
        mean_local = np.mean(diffs) if len(diffs) else np.nan
        snr = dyn_range / (mad_local + 1e-9)                # big swings vs local jitter
        snr_mean = dyn_range / (mean_local + 1e-9)
        gr_std = float(np.std(g))
        # coefficient of variation of the curve (contrast normalized by level)
        cv = gr_std / (abs(p50) + 1e-9)

        # ---------- 2) local extrema / distinctiveness ----------
        # count sign changes of the first derivative on a lightly smoothed curve
        k = max(3, int(round(2.0 / dtvt)) | 1)             # ~2 ft smoothing window, odd
        if k < N:
            kern = np.ones(k) / k
            gsm = np.convolve(g, kern, mode='same')
        else:
            gsm = g
        d = np.diff(gsm)
        sign = np.sign(d)
        sign[sign == 0] = 1
        n_extrema = int(np.sum(sign[1:] != sign[:-1]))
        extrema_density = n_extrema / span                 # extrema per ft (high=busy=distinctive)
        # also per-100ft for readability handled in scoring

        # ---------- 3) autocorrelation length (smoothness / ambiguity) ----------
        max_lag = min(N - 1, int(round(200.0 / dtvt)))     # up to 200 ft
        acl = _autocorr_len(g, max_lag)
        acl_ft = acl * dtvt if acl == acl else np.nan      # correlation length in ft (long=smooth=ambiguous)

        # ---------- 4) repetitiveness / self-similarity (aliasing risk) ----------
        min_lag = max(2, int(round(10.0 / dtvt)))          # ignore very short lags
        rep_lag_max = min(N - 1, int(round(300.0 / dtvt)))
        rep = _max_offdiag_autocorr(g, min_lag, rep_lag_max)  # in [-1,1], high=repetitive

        # ---------- 5) monotonic fraction ----------
        if len(d) > 0:
            mono_frac = max((d > 0).mean(), (d < 0).mean())   # dominant-direction fraction
        else:
            mono_frac = np.nan
        # fraction of curve that is "flat" (|local step| below 10th pct of dynamic range scale)
        flat_thr = 0.02 * dyn_range
        flat_frac = float((diffs < flat_thr).mean()) if len(diffs) else np.nan

        # ---------- 6) GR contrast near last_tvt (is there a feature to track?) ----------
        # gradient magnitude of GR(TVT) in a +/- window around last_tvt, clamped to curve
        def window_stats(center, half):
            a, b = center - half, center + half
            m = (grid >= a) & (grid <= b)
            if m.sum() < 4:
                return np.nan, np.nan, np.nan
            w = g[m]
            dr = np.percentile(w, 95) - np.percentile(w, 5)
            dd = np.abs(np.diff(w))
            grad = float(np.mean(dd)) if len(dd) else np.nan
            return dr, grad, float(np.std(w))

        dr30, grad30, std30 = window_stats(last_tvt, 30.0)   # +/-30 ft local contrast
        dr60, grad60, std60 = window_stats(last_tvt, 60.0)
        # local SNR around last_tvt
        loc_snr30 = (dr30 / (mad_local + 1e-9)) if dr30 == dr30 else np.nan
        # gradient right at last_tvt (slope over +/-5ft) — contrast to start tracking from
        a5, b5 = last_tvt - 5.0, last_tvt + 5.0
        m5 = (grid >= a5) & (grid <= b5)
        if m5.sum() >= 3:
            slope_at_last = float(abs(np.polyfit(grid[m5], g[m5], 1)[0]))
        else:
            slope_at_last = np.nan

        # ---------- 7) where does last_tvt sit in the typewell? (edge => extrapolation) ----------
        pos_in_tw = (last_tvt - lo) / span                  # 0..1 (or outside)
        dist_to_lo = (last_tvt - lo)
        dist_to_hi = (hi - last_tvt)
        margin_to_edge = min(dist_to_lo, dist_to_hi)         # ft of typewell beyond last_tvt
        # forward room: PF must predict deeper -> how much typewell remains below last_tvt
        fwd_room = dist_to_hi

        # ---------- 8) entropy of GR distribution (how many distinct levels) ----------
        hist, _ = np.histogram(g, bins=16)
        p = hist / hist.sum()
        p = p[p > 0]
        gr_entropy = float(-(p * np.log(p)).sum())          # high=spread=informative

        # ---------- 9) spectral flatness (white=noise/ambiguous vs peaked=structured) ----------
        gg = g - g.mean()
        ps = np.abs(np.fft.rfft(gg)) ** 2
        ps = ps[1:]                                         # drop DC
        ps = ps[ps > 0]
        if len(ps) > 4:
            spec_flat = float(np.exp(np.mean(np.log(ps))) / (np.mean(ps) + 1e-12))
        else:
            spec_flat = np.nan

        return dict(
            wid=wid,
            tw_density=tw_density,
            tw_dyn_range=dyn_range, tw_mad_local=mad_local, tw_mean_local=mean_local,
            tw_snr=snr, tw_snr_mean=snr_mean, tw_gr_std=gr_std, tw_cv=cv,
            tw_n_extrema=n_extrema, tw_extrema_density=extrema_density,
            tw_acl_ft=acl_ft, tw_repetitiveness=rep,
            tw_mono_frac=mono_frac, tw_flat_frac=flat_frac,
            tw_dr30=dr30, tw_grad30=grad30, tw_std30=std30,
            tw_dr60=dr60, tw_grad60=grad60, tw_std60=std60,
            tw_loc_snr30=loc_snr30, tw_slope_at_last=slope_at_last,
            tw_pos_in_tw=pos_in_tw, tw_margin_to_edge=margin_to_edge, tw_fwd_room=fwd_room,
            tw_entropy=gr_entropy, tw_spec_flat=spec_flat,
        )
    except Exception as ex:
        return dict(wid=wid, error=str(ex))


def main():
    all_wids = sorted(os.path.basename(f).split('__')[0]
                      for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    print(f'[cfg] wells={len(all_wids)}', flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=9) as ex:
        for i, r in enumerate(ex.map(feat_one, all_wids), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f'  ...{i}/{len(all_wids)}', flush=True)
    ok = [r for r in rows if 'error' not in r]
    err = [r for r in rows if 'error' in r]
    fa = pd.DataFrame(ok)
    print(f'computed: {len(ok)} ok, {len(err)} err', flush=True)
    for r in err[:8]:
        print('  err', r['wid'], r['error'])
    out = os.path.join(HERE, 'feat_a3_table.csv')
    fa.to_csv(out, index=False)
    print(f'saved {fa.shape} -> {out}', flush=True)


if __name__ == '__main__':
    main()
