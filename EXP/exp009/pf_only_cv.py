"""
exp009 — PF-only honest pooled CV harness (leak-free)

Goal: measure what the physical-model NB's *hidden-well engine* (PF ensemble,
the ONLY path that runs on real test wells since the physical model + marker
columns are train-only) actually scores on held-out train wells, vs flat
persistence and the beam ensemble.

Leak discipline: the true `TVT` column is used ONLY as ground truth for scoring.
Predictors see only TVT_input (NaN in eval zone), Z, MD, GR, and the typewell.
We do NOT run the tvt_from_contacts physical model (it reads true TVT + the
train-only marker columns; it never fires on real hidden test wells).

PF / beam code copied verbatim from
pub_nb/rogii-wellbore-tvt-physical-model.py so the numbers are faithful.

Usage:
  python pf_only_cv.py [N_WELLS] [N_SEEDS] [N_PARTICLES] [N_PROC]
  defaults: N_WELLS=80  N_SEEDS=32  N_PARTICLES=500  N_PROC=8
"""
import os, sys, glob, warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN_DIR = os.path.join(ROOT, 'input', 'train')


def load_well(wid):
    hw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(TRAIN_DIR, f'{wid}__typewell.csv'))
    return hw, tw


# ---------- PF (verbatim from the NB) ----------
def run_particle_filter(hw, tw, n_particles=500, seed=42):
    tw_s   = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr  = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)

    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy(), 0.0

    last     = kn.iloc[-1]
    last_tvt = float(last['TVT_input'])
    last_Z   = float(last['Z'])
    last_MD  = float(last['MD'])

    tw_at_k = np.interp(kn['TVT_input'].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn['GR'].fillna(0).values - tw_at_k), 10., 60.))

    tail = kn.tail(30)
    dt = np.diff(tail['TVT_input'].values)
    dz = np.diff(tail['Z'].values)
    dm = np.diff(tail['MD'].values)
    m  = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    N   = n_particles
    rng = np.random.default_rng(seed)
    ls   = last_tvt + last_Z
    pos  = ls + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N)
    w    = np.ones(N) / N

    MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5

    md_v = ev['MD'].values.astype(float)
    z_v  = ev['Z'].values.astype(float)
    gr_interp = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(float)[ev.index]

    out_vals = hw['TVT_input'].values.astype(float).copy()
    res = np.empty(len(ev))
    prev_MD = last_MD
    log_lik = 0.0

    for i in range(len(ev)):
        dm_step = max(md_v[i] - prev_MD, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos  = pos + rate * dm_step + PN * rng.standard_normal(N)
        tvt_p = pos - z_v[i]
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100, tw_tvt[-1] + 100)
        pos   = tvt_p + z_v[i]

        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d  = (gr_v[i] - eg) / gs
        lk = np.exp(-0.5 * np.minimum(d**2, 600.))
        lk = np.maximum(lk, 1e-300)
        avg_lk = float((w * lk).sum())
        log_lik += np.log(max(avg_lk, 1e-300))
        w = w * lk
        ws = w.sum()
        w = w / ws if ws > 0 else np.ones(N) / N

        n_eff = 1.0 / (w**2).sum()
        if n_eff < RESAMP * N:
            cum = np.cumsum(w)
            u0  = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos  = pos[idx]  + RP * rng.standard_normal(N)
            rate = rate[idx] + RR * rng.standard_normal(N)
            w    = np.ones(N) / N

        res[i] = float(np.dot(w, pos - z_v[i]))
        prev_MD = md_v[i]

    out_vals[list(ev.index)] = res
    return out_vals, log_lik


def run_pf_lik_ensemble(hw, tw, n_particles=500, n_seeds=128, scale=5.0):
    preds, liks = [], []
    for s in range(n_seeds):
        p, ll = run_particle_filter(hw, tw, n_particles=n_particles, seed=s)
        preds.append(p); liks.append(ll)
    liks   = np.array(liks)
    liks_n = liks - liks.max()
    weights = np.exp(liks_n / scale)
    weights /= weights.sum()
    return (weights[:, None] * np.stack(preds, 0)).sum(0)


# ---------- beam (verbatim) ----------
BEAM_CONFIGS = [
    (10, 20.0, 144.0, 2), (10, 8.0, 64.0, 2), (8, 35.0, 220.0, 1),
    (10, 14.0, 90.0, 5), (20, 4.0, 36.0, 3), (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2), (20, 30.0, 200.0, 2), (15, 10.0, 80.0, 4),
    (25, 6.0, 50.0, 3), (10, 40.0, 300.0, 1), (12, 18.0, 120.0, 5),
    (30, 8.0, 70.0, 2), (10, 50.0, 400.0, 0),
]


def beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs=10, mc=20.0, es=144.0, r=2):
    n = len(hgr); nt = len(tw_tvt)
    if n == 0:
        return np.array([last_tvt])
    if r > 0 and n > max(3, 2 * r + 1):
        win = min(2 * r + 1, n if n % 2 == 1 else n - 1)
        sgr = savgol_filter(hgr, win, min(2, win - 1))
    else:
        sgr = hgr.copy()
    si = int(np.argmin(np.abs(tw_tvt - last_tvt)))
    MOVES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    MC = mc * np.array([2., 1., 0., 1., 2.])
    bidx = np.full(bs, si, dtype=np.int64)
    bcost = np.full(bs, np.inf); bcost[0] = 0.; bn = 1
    result = np.zeros(n)
    for step in range(n):
        gv = sgr[step]
        ni = bidx[:bn, None] + MOVES[None, :]
        ci = np.clip(ni, 0, nt - 1)
        valid = (ni >= 0) & (ni < nt)
        gr_e = (gv - tw_gr[ci])**2 / es
        tot = bcost[:bn, None] + gr_e + MC[None, :]
        tot = np.where(valid, tot, np.inf)
        ni_f = ni.flatten(); tot_f = tot.flatten(); vf = valid.flatten()
        ni_f = ni_f[vf]; tot_f = tot_f[vf]
        order = np.argsort(tot_f)
        ni_s = ni_f[order]; tot_s = tot_f[order]
        _, first = np.unique(ni_s, return_index=True)
        ni_u = ni_s[first]; tot_u = tot_s[first]
        kept = min(bs, len(ni_u))
        top = np.argpartition(tot_u, min(kept - 1, len(tot_u) - 1))[:kept]
        top = top[np.argsort(tot_u[top])]
        bidx[:kept] = ni_u[top]; bcost[:kept] = tot_u[top]
        if kept < bs:
            bidx[kept:] = bidx[kept - 1]; bcost[kept:] = np.inf
        bn = kept
        result[step] = tw_tvt[bidx[0]]
    return result


def run_beam_ensemble(hw, tw):
    kn = hw[hw['TVT_input'].notna()]
    ev = hw[hw['TVT_input'].isna()]
    if len(ev) == 0:
        return hw['TVT_input'].values.astype(float).copy()
    last_tvt = float(kn.iloc[-1]['TVT_input'])
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s['TVT'].values.astype(float)
    tw_gr = tw_s['GR'].fillna(tw_s['GR'].mean()).values.astype(float)
    gr_all = hw['GR'].interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)
    hgr = gr_all[ev.index]
    beam_results = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
                    for (bs, mc, es, r) in BEAM_CONFIGS]
    beam_mean = np.stack(beam_results, 0).mean(0)
    out = hw['TVT_input'].values.astype(float).copy()
    out[list(ev.index)] = beam_mean
    return out


# ---------- worker ----------
_CFG = {'n_seeds': 32, 'n_particles': 500}


def _init(n_seeds, n_particles):
    _CFG['n_seeds'] = n_seeds
    _CFG['n_particles'] = n_particles


def score_well(wid):
    """Return per-well SSE and n for pf/pers/beam, leak-free."""
    try:
        hw, tw = load_well(wid)
        ev_mask = hw['TVT_input'].isna().values
        n = int(ev_mask.sum())
        if n == 0:
            return None
        true = hw['TVT'].values.astype(float)[ev_mask]   # ground truth ONLY for scoring

        # flat persistence
        kn = hw[hw['TVT_input'].notna()]
        last_val = float(kn.iloc[-1]['TVT_input'])
        pers = np.full(n, last_val)

        pf_full = run_pf_lik_ensemble(hw, tw, n_particles=_CFG['n_particles'],
                                      n_seeds=_CFG['n_seeds'], scale=5.0)
        pf = pf_full[ev_mask]

        beam_full = run_beam_ensemble(hw, tw)
        beam = beam_full[ev_mask]

        def sse(p):
            d = p - true
            return float(np.dot(d, d))
        return dict(wid=wid, n=n,
                    sse_pf=sse(pf), sse_pers=sse(pers), sse_beam=sse(beam),
                    rmse_pf=float(np.sqrt(sse(pf) / n)),
                    rmse_pers=float(np.sqrt(sse(pers) / n)),
                    rmse_beam=float(np.sqrt(sse(beam) / n)))
    except Exception as e:
        return dict(wid=wid, error=str(e))


def main():
    n_wells     = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    n_seeds     = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    n_particles = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    n_proc      = int(sys.argv[4]) if len(sys.argv) > 4 else 8

    all_wids = sorted(os.path.basename(f).split('__')[0]
                      for f in glob.glob(os.path.join(TRAIN_DIR, '*__horizontal_well.csv')))
    rng = np.random.default_rng(0)
    if n_wells >= len(all_wids):
        wids = all_wids
    else:
        wids = sorted(rng.choice(all_wids, size=n_wells, replace=False).tolist())

    print(f'[cfg] wells={len(wids)} seeds={n_seeds} particles={n_particles} proc={n_proc}', flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=n_proc,
                             initializer=_init, initargs=(n_seeds, n_particles)) as ex:
        for i, r in enumerate(ex.map(score_well, wids), 1):
            if r is not None:
                results.append(r)
            if i % 10 == 0:
                print(f'  ...{i}/{len(wids)} done', flush=True)

    ok   = [r for r in results if 'error' not in r and r is not None]
    errs = [r for r in results if r is not None and 'error' in r]

    def pooled(key):
        tot_sse = sum(r[key] for r in ok)
        tot_n   = sum(r['n'] for r in ok)
        return np.sqrt(tot_sse / tot_n) if tot_n else float('nan')

    tot_n = sum(r['n'] for r in ok)
    print('\n==================== POOLED RMSE (leak-free, eval zone) ====================')
    print(f'wells scored : {len(ok)}  (skipped/err {len(errs)})   eval points pooled: {tot_n}')
    print(f'  flat persistence : {pooled("sse_pers"):.4f}   (anchor; exp001 773-well = 15.91)')
    print(f'  PF 128->{n_seeds}-seed  : {pooled("sse_pf"):.4f}')
    print(f'  beam 14-config   : {pooled("sse_beam"):.4f}')

    # per-well win rates & medians
    pf_w  = np.array([r['rmse_pf']   for r in ok])
    pe_w  = np.array([r['rmse_pers'] for r in ok])
    bm_w  = np.array([r['rmse_beam'] for r in ok])
    print('\nper-well RMSE medians:  '
          f'pers {np.median(pe_w):.3f}  pf {np.median(pf_w):.3f}  beam {np.median(bm_w):.3f}')
    print(f'PF beats persistence in {100*np.mean(pf_w < pe_w):.0f}% of wells')

    # bootstrap CI of pooled PF RMSE over wells
    brng = np.random.default_rng(1)
    boots = []
    sse_pf = np.array([r['sse_pf'] for r in ok]); ns = np.array([r['n'] for r in ok])
    for _ in range(2000):
        idx = brng.integers(0, len(ok), len(ok))
        boots.append(np.sqrt(sse_pf[idx].sum() / ns[idx].sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f'PF pooled RMSE 95% well-bootstrap CI: [{lo:.3f}, {hi:.3f}]')

    if errs:
        print('\nerrors:')
        for r in errs[:10]:
            print('  ', r['wid'], r['error'])

    out = pd.DataFrame(ok)
    out.to_csv(os.path.join(HERE, 'pf_only_cv_results.csv'), index=False)
    print(f'\nsaved -> {os.path.join(HERE, "pf_only_cv_results.csv")}')


if __name__ == '__main__':
    main()
