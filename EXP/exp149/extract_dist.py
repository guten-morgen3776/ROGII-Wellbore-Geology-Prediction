"""exp149 S1 (v2): learn the PF proposal as a data-calibrated AR(1) dip process (paper novelty ①).

The paper learns the angle-change Δθ as `0.984·δ(0)+0.016·KDE` and uses it as the PF proposal.
Two adaptations are forced by OUR data (measured at 1ft over LONG eval zones, vs the paper's
short expert-polyline wells):

  (1) The raw per-step Δ(dip) is dominated by TVT quantization (0.01ft → dip noise ~0.045 ft/ft),
      not geology. We measure dip on window-denoised pos (formation-marker depth = TVT+Z = EGFDL+C,
      exp116) so the learned innovation reflects real geology, not measurement noise.
  (2) Integrating iid Δθ with no mean-reversion random-walks the dip to infinity over thousands of
      steps (the paper's short horizons + 10° dip cap hid this). We fit a stable AR(1):
          rate_t = MOM·rate_{t-1} + innovation,   innovation ~ data KDE (heavy-tailed = paper's Δθ).
      MOM (= dip autocorrelation) and the innovation KDE are BOTH learned from data — this also
      tests [[exp097]]'s claim that the hand-tuned baseline (MOM=0.998, Gaussian VN=0.002) over-moves.

Rigid faults (exp122) are modeled as a SEPARATE jump process on pos (our refinement over the
paper's single KDE — faults are rigid TVT steps [[data-tvt-contains-fault-steps]], not dip kinks).

Leak-free: 5-fold by well; each fold's banks/MOM are built from the OTHER folds only.

Outputs: dist_banks.npz, dist_summary.png, dist_summary.json
"""
import os, glob, json, sys
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from scipy.ndimage import uniform_filter1d
import warnings; warnings.filterwarnings('ignore')

HERE   = os.path.dirname(os.path.abspath(__file__))
BASE   = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
FAULTS = os.path.abspath(os.path.join(HERE, '..', 'exp122', 'faults', 'faults.csv'))

NFOLD       = 5
LAT_DZDM    = 0.20      # |dZ/dMD| < 0.20 => lateral (inclination > ~79deg)
SMOOTH_W    = 9         # edge-safe moving-average window on pos (ft) to kill 0.01ft quantization
EDGE_TRIM   = 6         # drop this many steps at each well end (residual smoothing edge bias)
RATE_GEO_MAX = 0.30     # |dip| above this = fault/artifact, excluded from the dip DYNAMICS (modeled separately)
MOM_FIX     = 0.998     # AR(1) mean-reversion (kept = baseline; noisy 1ft data can't fit it robustly)
BW_SCALE    = 0.5       # Scott / 2  (paper)
NSAMP       = 200_000   # pre-sampled innovation bank size (paper: 10M -> 10k downsample)
SMOOTH_PCT  = 99.0      # |innovation| above this percentile = sharp kink (removed from smooth bank)
RATE_CLIP_PCT = (0.2, 99.8)   # data-driven dip cap (paper: max 10deg)
SEED = 20260628


def well_list():
    return sorted(os.path.basename(f).split('__')[0]
                  for f in glob.glob(os.path.join(BASE, '*__horizontal_well.csv')))


def _smooth(x, w):
    if w <= 1 or len(x) < w:
        return x
    return uniform_filter1d(x, size=w, mode='nearest')    # edge-safe (no zero-pad artifact)


def extract_well(wid):
    """Return (rate_geo, pairs_prev, pairs_cur, n_eval) for one well: lateral, geological dip only.
    rate = d(pos_smooth)/dMD (denoised apparent dip); fault/artifact-sized steps excluded from the
    dip dynamics (they become the SEPARATE fault-jump process). pairs are contiguous (prev,cur)."""
    hw = pd.read_csv(os.path.join(BASE, f'{wid}__horizontal_well.csv'))
    md  = hw.MD.values.astype(float)
    z   = hw.Z.values.astype(float)
    tvt = hw.TVT.values.astype(float)
    ti  = hw.TVT_input.values.astype(float)
    ok = np.isfinite(md) & np.isfinite(z) & np.isfinite(tvt)
    md, z, tvt, ti = md[ok], z[ok], tvt[ok], ti[ok]
    n_eval = int(np.sum(~np.isfinite(ti)))
    if len(md) < 40:
        return None
    pos = tvt + z                                         # formation-marker depth (smooth geology)
    pos_s = _smooth(pos, SMOOTH_W)
    dmd = np.diff(md); dz = np.diff(z)
    good = dmd > 0
    dmd_safe = np.where(good, dmd, 1.0)
    incl = np.abs(np.where(good, dz / dmd_safe, 1.0))     # |dZ/dMD|
    rate = np.where(good, np.diff(pos_s) / dmd_safe, 0.0) # d(pos)/dMD per step (denoised dip)
    keep = good & (incl < LAT_DZDM) & (np.abs(rate) < RATE_GEO_MAX)   # lateral, geological (no fault/artifact)
    if EDGE_TRIM > 0 and len(keep) > 2 * EDGE_TRIM:       # drop residual smoothing edge bias
        keep[:EDGE_TRIM] = False; keep[-EDGE_TRIM:] = False
    rate_geo = rate[keep]
    contig = keep[:-1] & keep[1:]                          # consecutive kept steps -> AR(1) pair
    pairs_prev = rate[:-1][contig]
    pairs_cur  = rate[1:][contig]
    return rate_geo, pairs_prev, pairs_cur, n_eval


def build_bank(innov, smooth=False):
    """scipy gaussian_kde (Scott/2) resampled to NSAMP. smooth=True removes the sharp-kink tail."""
    v = np.asarray(innov, float); v = v[np.isfinite(v)]
    if smooth:
        thr = np.percentile(np.abs(v), SMOOTH_PCT)
        v = v[np.abs(v) <= thr]
    if len(v) < 50 or np.std(v) == 0:
        return np.zeros(NSAMP)
    kde = gaussian_kde(v); kde.set_bandwidth(kde.factor * BW_SCALE)
    return kde.resample(NSAMP, seed=SEED)[0].astype(np.float64)


def ar1_fit(prev, cur):
    """innovation under the FIXED AR(1) MOM (rate_t = MOM*rate_{t-1} + innov) for stability.
    Also returns the OLS-estimated MOM on clean data as a diagnostic for [[exp097]]'s over-move claim."""
    denom = float(np.sum(prev * prev))
    mom_ols = float(np.sum(prev * cur) / denom) if denom > 0 else 0.0
    innov = cur - MOM_FIX * prev
    return MOM_FIX, innov, mom_ols


def main():
    wells = well_list()
    fold_of = {w: i % NFOLD for i, w in enumerate(wells)}

    pw = {}                          # wid -> (rate_lat, prev, cur)
    total_eval_steps = 0
    n_eval_by_fold = {ff: 0 for ff in range(NFOLD)}
    for k, wid in enumerate(wells):
        r = extract_well(wid)
        if r is None:
            continue
        rate_lat, prev, cur, n_eval = r
        pw[wid] = (rate_lat, prev, cur)
        total_eval_steps += n_eval
        n_eval_by_fold[fold_of[wid]] += n_eval
        if (k + 1) % 100 == 0:
            sys.stderr.write(f'  extracted {k+1}/{len(wells)}\n'); sys.stderr.flush()

    fdf = pd.read_csv(FAULTS)
    fdf_eval = fdf[fdf['in_eval'] == True].copy()
    fdf_eval['fold'] = fdf_eval['well'].map(fold_of)

    out = {'wells': np.array(wells), 'folds': np.array([fold_of[w] for w in wells]),
           'nfold': NFOLD, 'total_eval_steps': total_eval_steps, 'smooth_w': SMOOTH_W}
    summary = {'nfold': NFOLD, 'lat_dzdm': LAT_DZDM, 'smooth_w': SMOOTH_W, 'bw_scale': BW_SCALE,
               'total_eval_steps': int(total_eval_steps), 'n_eval_faults': int(len(fdf_eval)),
               'baseline_MOM': 0.998, 'baseline_VN': 0.002, 'folds': {}}

    # global (deployment) + per-fold leave-one-fold-out
    for f in range(-1, NFOLD):
        if f == -1:
            sel = list(pw.keys()); thr_w = fdf_eval; tag = 'g'
        else:
            sel = [w for w in pw if fold_of[w] != f]; thr_w = fdf_eval[fdf_eval['fold'] != f]; tag = str(f)
        prev = np.concatenate([pw[w][1] for w in sel])
        cur  = np.concatenate([pw[w][2] for w in sel])
        rate = np.concatenate([pw[w][0] for w in sel])
        mom, innov, mom_ols = ar1_fit(prev, cur)
        full_bank   = build_bank(innov, smooth=False)
        smooth_bank = build_bank(innov, smooth=True)
        # matched-variance Gaussian control (verifier's fix): isolates heavy-tail SHAPE vs Gaussian at
        # the SAME std as the full data bank. If full(heavy) != gauss_matched, the SHAPE matters (paper);
        # if full == gauss_matched == baseline, the learned distribution adds nothing.
        gauss_bank  = np.random.default_rng(SEED + 7).normal(0.0, float(np.std(innov)), NSAMP)
        rate_lo = float(np.percentile(rate, RATE_CLIP_PCT[0]))
        rate_hi = float(np.percentile(rate, RATE_CLIP_PCT[1]))
        throws  = thr_w['throw'].values.astype(float)
        train_steps = total_eval_steps if f == -1 else (total_eval_steps - n_eval_by_fold[f])  # fold-matched denom
        lam     = len(thr_w) / max(train_steps, 1)
        out[f'full_{tag}']    = full_bank
        out[f'smooth_{tag}']  = smooth_bank
        out[f'gauss_{tag}']   = gauss_bank
        out[f'throw_{tag}']   = throws if len(throws) else np.zeros(1)
        out[f'mom_{tag}']     = np.array([mom])
        out[f'rate_lo_{tag}'] = np.array([rate_lo])
        out[f'rate_hi_{tag}'] = np.array([rate_hi])
        out[f'lam_{tag}']     = np.array([lam])
        rec = {'MOM': mom, 'MOM_ols_data': mom_ols, 'innov_std': float(np.std(innov)),
               'rate_std': float(np.std(rate)), 'rate_lo': rate_lo, 'rate_hi': rate_hi, 'lam': float(lam),
               'innov_kurtosis': float(((innov - innov.mean())**4).mean() / np.std(innov)**4)}
        if f == -1:
            summary['global'] = rec
        else:
            summary['folds'][f] = rec

    np.savez_compressed(os.path.join(HERE, 'dist_banks.npz'), **out)
    with open(os.path.join(HERE, 'dist_summary.json'), 'w') as fp:
        json.dump(summary, fp, indent=2)
    g = summary['global']
    print('=== exp149 S1 v2: data-calibrated AR(1) dip proposal ===')
    print(f'wells={len(pw)}  total_eval_steps={total_eval_steps}  eval_faults={len(fdf_eval)}')
    print(f'PROPOSAL :  MOM={g["MOM"]:.5f}(fixed)  innov_std={g["innov_std"]:.5f}  rate_std={g["rate_std"]:.4f}  '
          f'innov_kurtosis={g["innov_kurtosis"]:.1f}')
    print(f'BASELINE :  MOM=0.99800        VN=0.00200    (Gaussian, kurtosis=3.0)')
    print(f'DATA diag:  OLS-MOM(clean dip autocorr)={g["MOM_ols_data"]:.5f}  '
          f'=> baseline VN {"OVER-moves" if g["innov_std"]<0.002 else "~matches/under"} '
          f'(data innov_std {g["innov_std"]:.5f} vs 0.002); '
          f'innovation {"HEAVY-tailed" if g["innov_kurtosis"]>4 else "~Gaussian"} (paper: heavy tail)')

    # rebuild global pieces for plotting
    prev = np.concatenate([pw[w][1] for w in pw]); cur = np.concatenate([pw[w][2] for w in pw])
    mom, innov, _ = ar1_fit(prev, cur)
    rate = np.concatenate([pw[w][0] for w in pw])
    _plot(innov, rate, out['full_g'], fdf_eval['throw'].values.astype(float),
          mom, g['innov_std'], out['lam_g'][0])


def _plot(innov, rate, bank, throws, mom, innov_std, lam):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    try: import japanize_matplotlib  # noqa
    except Exception: plt.rcParams['font.family'] = 'DejaVu Sans'
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    a = ax[0, 0]
    rng = np.percentile(innov, [0.3, 99.7]); bins = np.linspace(rng[0], rng[1], 200)
    a.hist(innov, bins=bins, density=True, alpha=0.45, color='steelblue', label='data innovation')
    a.hist(bank, bins=bins, density=True, histtype='step', lw=1.8, color='crimson', label='KDE bank (Scott/2)')
    # Gaussian baseline VN for comparison
    xs = np.linspace(rng[0], rng[1], 400)
    a.plot(xs, np.exp(-0.5*(xs/0.002)**2)/(0.002*np.sqrt(2*np.pi)), 'k--', lw=1.2, label='baseline VN=0.002 (Gaussian)')
    a.set_yscale('log'); a.set_title(f'AR(1) innovation = paper Δθ analog\nMOM(data)={mom:.5f}  innov_std={innov_std:.5f}')
    a.set_xlabel('innovation [ft/ft]'); a.set_ylabel('density (log)'); a.legend(fontsize=8)

    a = ax[0, 1]
    rr = np.percentile(rate, [0.2, 99.8])
    a.hist(rate, bins=np.linspace(rr[0], rr[1], 200), density=True, color='seagreen', alpha=0.6)
    a.axvline(0, color='k', ls='--', lw=1); a.set_yscale('log')
    a.set_title(f'denoised dip d(pos)/dMD (0付近集中=persistence)\nstd={np.std(rate):.4f} median={np.median(rate):.4f}')
    a.set_xlabel('dip [ft/ft]'); a.set_ylabel('density (log)')

    a = ax[1, 0]
    a.hist(throws, bins=60, color='darkorange', alpha=0.75)
    a.set_title(f'断層 throw (eval, exp122) n={len(throws)}\nλ/step={lam:.2e} median|throw|={np.median(np.abs(throws)):.2f}ft')
    a.set_xlabel('throw [ft]'); a.set_ylabel('count')

    a = ax[1, 1]
    ai = np.sort(np.abs(innov))[::-1]; ai = ai[ai > 0]
    ccdf = np.arange(1, len(ai)+1)/len(ai)
    a.loglog(ai, ccdf, '.', ms=2, color='purple')
    gx = np.abs(np.random.default_rng(0).normal(0, 0.002, len(ai))); gx = np.sort(gx)[::-1]
    a.loglog(gx, ccdf, '-', lw=1, color='gray', label='Gaussian VN=0.002')
    a.set_title('|innovation| 裾 (log-log CCDF) — 重テール vs Gaussian'); a.legend(fontsize=8)
    a.set_xlabel('|innovation|'); a.set_ylabel('P(>x)')

    fig.suptitle('exp149 S1 v2: データ較正AR(1)dip提案 (KDE innovation, leak-free) — paper ①', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(os.path.join(HERE, 'dist_summary.png'), dpi=110)
    print('wrote dist_summary.png')


if __name__ == '__main__':
    main()
