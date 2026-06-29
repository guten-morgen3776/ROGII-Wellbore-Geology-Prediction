"""exp149 S2: honest 773 CV of the KDE-proposal PF (paper novelty ①), same-split vs baseline.

The PF latent is the formation-marker depth pos = TVT+Z = EGFDL+C (exp116, the SMOOTH geology;
TVT itself is non-smooth — it mixes in the known trajectory Z). rate = d(pos)/dMD = apparent
geological dip; a flat formation => rate≈0 => persistence. The ONLY change vs baseline is the
proposal: the hand-tuned momentum `rate = 0.998*rate + 0.002*noise` ([exp011]/[exp135], blamed
by [[exp097]] for over-movement) is replaced by a data-learned `rate += sample(Δrate-KDE)`
(leak-free, fold-excluded bank from S1). TVT is derived each step as pos − Z[i] with the KNOWN Z.

Motions (all share likelihood / resampling / readout with the baseline; only the proposal differs):
  baseline      : exact [exp135] pos-form PF (sanity: pooled≈11.08, persist=15.9099)
  single_build  : full Δrate KDE (faults folded into tail, paper-faithful), init rate = build dip
  smooth_build  : smooth Δrate KDE (fault tail removed) + separate fault jump, init rate = build dip
  smooth_flat   : smooth Δrate KDE + fault jump, init rate = 0 (pure persistence prior)

Per well we store (n, persist_sse) and per motion (sse, sumerr) so between/within
(=[[exp143]]/[[exp148]] decomposition) and the diffuse判定 are exact and same-split.

Robust chunked runner (BLAS-pinned / independent procs / incremental fsync), mirrors exp135.
  CHUNK / NCHUNK : parallel split.  NSEEDS (128).  NWELLS (subset cap, smoke).  MOTIONS (csv).
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import glob, sys, time
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE   = os.path.dirname(os.path.abspath(__file__))
BASE   = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
N_SEEDS = int(os.environ.get('NSEEDS', '128'))
SCALE   = 5.0
# Explicit (bank, init-dip, fault) config. The decisive trio is baseline / kde_heavy / gauss_matched:
#   kde_heavy    : full data innovation KDE (heavy tail), no fault   <- paper-faithful learned proposal
#   gauss_matched: Gaussian innovation at the SAME std as kde_heavy  <- isolates heavy-tail SHAPE vs Gaussian
#                  (verifier's control: if kde_heavy==gauss_matched the learned *distribution* adds nothing)
#   kde_build    : smooth (99pct-trimmed) innovation, under-dispersed <- shows proposal noise is exploration
#   kde_fault    : kde_build + separate rigid fault-jump process      <- does modeling faults help?
MO_CFG = {
    'kde_heavy':     ('full',   'build', False),
    'gauss_matched': ('gauss',  'build', False),
    'kde_build':     ('smooth', 'build', False),
    'kde_flat':      ('smooth', 'flat',  False),
    'kde_fault':     ('smooth', 'build', True),
}
MOTIONS = os.environ.get('MOTIONS', 'baseline,kde_heavy,gauss_matched,kde_build').split(',')
_VERSION = 'v3'          # bump if the schema/motions change -> stale part files are rejected in combine()

# ---- load learned proposal banks (S1) ----
_B = np.load(os.path.join(HERE, 'dist_banks.npz'), allow_pickle=True)
WELL2FOLD = {w: int(f) for w, f in zip(_B['wells'], _B['folds'])}

def banks_for(wid):
    """Leave-one-fold-out banks for this well (falls back to global if well unseen)."""
    tag = str(WELL2FOLD.get(wid, -1)) if wid in WELL2FOLD else 'g'
    if tag == '-1':
        tag = 'g'
    return dict(full=_B[f'full_{tag}'], smooth=_B[f'smooth_{tag}'], gauss=_B[f'gauss_{tag}'],
                throw=_B[f'throw_{tag}'], lam=float(_B[f'lam_{tag}'][0]),
                mom=float(_B[f'mom_{tag}'][0]),
                rate_lo=float(_B[f'rate_lo_{tag}'][0]), rate_hi=float(_B[f'rate_hi_{tag}'][0]))

# ---------------------------------------------------------------------------
# baseline PF — EXACT copy of exp135 run_pf_once (pos = TVT+Z form)
# ---------------------------------------------------------------------------
def run_pf_baseline(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir, n_particles=500, seed=42):
    N = n_particles; rng = np.random.default_rng(seed)
    pos = last_tvt + last_Z + 2.0 * rng.standard_normal(N); rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    lo_c, hi_c = tw_tvt[0] - 100, tw_tvt[-1] + 100
    res = np.empty(len(md_v)); prev = last_MD; ll = 0.0
    for i in range(len(md_v)):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N); pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo_c, hi_c); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs; lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.)), 1e-300)
        ll += np.log(max(float((w * lk).sum()), 1e-300)); w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w**2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N); w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev = md_v[i]
    return res, ll

# ---------------------------------------------------------------------------
# KDE-proposal PF — TVT-rate (dip) form. Likelihood/resample/readout identical to baseline.
# ---------------------------------------------------------------------------
def run_pf_kde(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir,
               innov_bank, throw_bank, lam, mom, rate_lo, rate_hi, init_rate, use_fault,
               n_particles=500, seed=42):
    N = n_particles; rng = np.random.default_rng(seed)
    pos  = last_tvt + last_Z + 2.0 * rng.standard_normal(N)        # latent = formation-marker depth (exp116)
    rate = (ir if init_rate == 'build' else 0.0) + 0.01 * rng.standard_normal(N)  # apparent dip d(pos)/dMD
    w = np.ones(N) / N
    PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5
    lo_c, hi_c = tw_tvt[0] - 100, tw_tvt[-1] + 100
    nb = len(innov_bank); nt = len(throw_bank)
    res = np.empty(len(md_v)); prev = last_MD; ll = 0.0
    for i in range(len(md_v)):
        dm = max(md_v[i] - prev, 1.0)
        # data-calibrated AR(1) dip: mean-reversion (MOM, learned) + heavy-tailed innovation (KDE, paper ①)
        rate = mom * rate + innov_bank[rng.integers(0, nb, N)]
        rate = np.clip(rate, rate_lo - 0.05, rate_hi + 0.05)      # data-driven dip cap (paper: 10deg)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        if use_fault and nt > 0:
            fmask = rng.random(N) < (lam * dm)                    # rigid fault jump on pos (our refinement)
            pos = pos + fmask * throw_bank[rng.integers(0, nt, N)]
        tvt_p = np.clip(pos - z_v[i], lo_c, hi_c); pos = tvt_p + z_v[i]   # derive TVT with KNOWN trajectory Z
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs; lk = np.maximum(np.exp(-0.5 * np.minimum(d**2, 600.)), 1e-300)
        ll += np.log(max(float((w * lk).sum()), 1e-300)); w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w**2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N); w = np.ones(N) / N
        res[i] = float(np.dot(w, pos - z_v[i])); prev = md_v[i]
    return res, ll

def ens(run_fn, n_seeds=N_SEEDS, scale=SCALE):
    preds = []; liks = []
    for s in range(n_seeds):
        p, ll = run_fn(s); preds.append(p); liks.append(ll)
    liks = np.array(liks); wts = np.exp((liks - liks.max()) / scale); wts /= wts.sum()
    return (wts[:, None] * np.stack(preds, 0)).sum(0)

def process_well(wid):
    try:
        hw = pd.read_csv(os.path.join(BASE, f'{wid}__horizontal_well.csv'))
        tw = pd.read_csv(os.path.join(BASE, f'{wid}__typewell.csv'))
        tw_s = tw.sort_values('TVT'); tw_tvt = tw_s.TVT.values.astype(float)
        tw_gr = tw_s.GR.fillna(tw_s.GR.mean()).values.astype(float)
        kn = hw[hw.TVT_input.notna()]; ev = hw[hw.TVT_input.isna()]
        if len(ev) == 0 or len(kn) < 5: return None
        last = kn.iloc[-1]; last_tvt = float(last.TVT_input); last_Z = float(last.Z); last_MD = float(last.MD)
        tw_at_k = np.interp(kn.TVT_input.values, tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(kn.GR.fillna(0).values - tw_at_k), 10., 60.))
        tail = kn.tail(30); dt = np.diff(tail.TVT_input.values); dz = np.diff(tail.Z.values); dm = np.diff(tail.MD.values)
        m = dm > 0
        ir      = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0   # pos-rate = apparent dip (baseline & KDE)
        md_v = ev.MD.values.astype(float); z_v = ev.Z.values.astype(float)
        gr_raw = hw.GR.values[ev.index]
        gr_v = hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
        true = ev.TVT.values.astype(float); n = len(true)
        per_sse = float(np.sum((true - last_tvt)**2))
        bk = banks_for(wid)
        rec = dict(wid=wid, n=n, n_known=len(kn), persist_sse=per_sse,
                   z_span=float(np.nanmax(z_v) - np.nanmin(z_v)), md_span=float(md_v.max() - md_v.min()),
                   gr_nan_frac=float(np.mean(~np.isfinite(gr_raw))), gs=gs, fold=WELL2FOLD.get(wid, -1))
        for mo in MOTIONS:
            if mo == 'baseline':
                pred = ens(lambda s: run_pf_baseline(md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir, seed=s))
            else:
                bandkey, init, fault = MO_CFG[mo]          # explicit (bank, init-dip, fault) per motion
                band = bk[bandkey]
                pred = ens(lambda s, b=band, f=fault, ini=init: run_pf_kde(
                    md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir,
                    b, bk['throw'], bk['lam'], bk['mom'], bk['rate_lo'], bk['rate_hi'], ini, f, seed=s))
            err = true - pred
            rec[f'sse_{mo}'] = float(np.sum(err**2)); rec[f'sumerr_{mo}'] = float(np.sum(err))
        return rec
    except Exception as e:
        return dict(wid=wid, n=0, error=repr(e))

def cols():
    base = ['wid', 'n', 'n_known', 'persist_sse', 'z_span', 'md_span', 'gr_nan_frac', 'gs', 'fold']
    for mo in MOTIONS: base += [f'sse_{mo}', f'sumerr_{mo}']
    return base

def main_chunk():
    chunk = int(os.environ.get('CHUNK', '0')); nch = int(os.environ.get('NCHUNK', '1'))
    wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(BASE, '*__horizontal_well.csv')))
    nw = int(os.environ.get('NWELLS', '0'))
    if nw > 0: wells = wells[:nw]
    mine = wells[chunk::nch]
    part = os.path.join(HERE, f'pw_part{chunk}.csv'); done = set()
    if os.path.exists(part):
        try: done = set(pd.read_csv(part).wid.unique())
        except Exception: pass
    C = cols(); new = not os.path.exists(part) or os.path.getsize(part) == 0
    f = open(part, 'a')
    if new: f.write(','.join(C) + '\n')
    t0 = time.time(); cnt = 0
    for wid in mine:
        if wid in done: continue
        r = process_well(wid)
        if r and r.get('n', 0) > 0:
            f.write(','.join(str(r.get(c, '')) for c in C) + '\n'); f.flush(); os.fsync(f.fileno())
        cnt += 1
        if cnt % 5 == 0: sys.stderr.write(f'[c{chunk}] {cnt}/{len(mine)-len(done)} {time.time()-t0:.0f}s\n'); sys.stderr.flush()
    f.close(); sys.stderr.write(f'[c{chunk}] DONE {cnt} {time.time()-t0:.0f}s\n')

def combine():
    parts = sorted(glob.glob(os.path.join(HERE, 'pw_part*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates('wid')
    # operational guard (verifier finding): drop wells with any NaN sse/sumerr so pooled()/sum() can't
    # silently skip-and-mismatch across motions. Report how many were dropped.
    sse_cols = [c for c in df.columns if c.startswith('sse_') or c.startswith('sumerr_')] + ['persist_sse', 'n']
    bad = df[sse_cols].isna().any(axis=1)
    if bad.any():
        sys.stderr.write(f'WARNING: dropping {int(bad.sum())} wells with NaN sse/sumerr\n')
        df = df[~bad].reset_index(drop=True)
    df.to_csv(os.path.join(HERE, 'pf_kde_per_well.csv'), index=False)
    N = df.n.sum()
    def pooled(sse_col): return np.sqrt(df[sse_col].sum() / N)
    def betweenwithin(mo):
        sse = df[f'sse_{mo}'].values; se = df[f'sumerr_{mo}'].values; nn = df.n.values
        between = np.sqrt(np.sum(se**2 / nn) / N)
        within = np.sqrt(np.sum(sse - se**2 / nn) / N)
        return between, within
    print(f'=== exp149 KDE-proposal PF | {len(df)} wells | {N_SEEDS} seeds | motions={MOTIONS} ===')
    pp = pooled("persist_sse")
    flag = '' if abs(pp - 15.9099) < 0.01 or len(df) < 770 else '  <-- MISMATCH (expect 15.9099 at full 773)'
    print(f'sanity persist pooled = {pp:.4f}  (expect 15.9099 at full 773){flag}')
    hdr = f'{"motion":16s} {"pooled":>8s} {"between":>8s} {"within":>8s}  {"vs base":>8s}'
    print(hdr); print('-' * len(hdr))
    base_pooled = pooled('sse_baseline') if 'sse_baseline' in df.columns else None
    for mo in MOTIONS:
        if f'sse_{mo}' not in df.columns: continue
        b, wi = betweenwithin(mo); p = pooled(f'sse_{mo}')
        delta = f'{p - base_pooled:+.4f}' if base_pooled is not None else ''
        print(f'{mo:16s} {p:8.4f} {b:8.4f} {wi:8.4f}  {delta:>8s}')

if __name__ == '__main__':
    combine() if '--combine' in sys.argv else main_chunk()
