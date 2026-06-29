"""exp158 S1: honest 773 CV of the AMCL-augmented PF, same-split vs the deployed baseline PF.

AMCL augmentation = random-particle injection triggered by w_fast/w_slow (see amcl_pf_core.py).
It is a per-well ONLINE mechanism (no cross-well training) => no fold leakage; honest CV is just
"run on all 773 train wells, pool RMSE", with persistence pooled == 15.9099 as the aggregation sanity.

Per well we store, for baseline and each AMCL motion: (sse, sumerr) for the between/within
decomposition ([[exp143]]/[[exp148]]) AND per-well dSSE so the THIN-TAIL screen is exact and
same-split: the established deploy criterion ([[exp149]]/[[exp152]]) is NOT pooled CV (dominated by
the catastrophic worst-5% tail that does NOT transfer to LB) but whether the gain is DIFFUSE
(helps the median well) vs concentrated in the diverged tail (thin-tail => likely NO-GO on LB).
We also store AMCL injection diagnostics (is the recovery firing, on how many wells?).

Robust chunked runner (BLAS-pinned / independent procs / incremental fsync), mirrors exp149/exp135.
env: CHUNK/NCHUNK (parallel split), NSEEDS (default 128), NWELLS (subset cap=smoke only, NOT for
adjudication per CLAUDE.md), MOTIONS (csv), A_SLOW/A_FAST/INJ_SR/FORCE_THRESH (AMCL knobs).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import glob, sys, time
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

from amcl_pf_core import run_pf_baseline, run_pf_amcl, ens, ens_diag

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
N_SEEDS = int(os.environ.get('NSEEDS', '128'))
SCALE = 5.0
_VERSION = 'v1'

# AMCL knobs (ROS amcl defaults: recovery_alpha_slow=0.001, recovery_alpha_fast=0.1).
A_SLOW = float(os.environ.get('A_SLOW', '0.001'))
A_FAST = float(os.environ.get('A_FAST', '0.1'))
INJ_SR = float(os.environ.get('INJ_SR', '0.02'))         # injected-rate (dip) prior std around build dip ir
INJ_THRESH = float(os.environ.get('INJ_THRESH', '0.3'))  # only a SUSTAINED collapse injects (sweep-tuned)

# explicit (a_slow, a_fast, force_resample, inj_thresh, inj_sigma_rate) per motion. Thresholds baked
# from the sweep_smoke direction-finding (inj_thresh<0.5 wrecks easy wells via GR-decoy survival;
# the 128-seed ensemble bounds the damage). The trio brackets gentle / moderate / active recovery:
#   amcl_at05 : inject ONLY at n_eff resamples, inj_thresh=0.5 (literal "at resampling time"; safest)
#   amcl_fc05 : ALSO force resample+inject on sustained collapse, inj_thresh=0.5 (kidnapped-robot recovery)
#   amcl_fc03 : force, inj_thresh=0.3 (MORE active -> best shot at the diverged tail AMCL targets)
_C = dict(a_slow=A_SLOW, a_fast=A_FAST, inj_sigma_rate=INJ_SR)
AMCL_CFG = {
    'amcl_at05': dict(force_resample=False, inj_thresh=0.5, **_C),
    'amcl_fc05': dict(force_resample=True,  inj_thresh=0.5, **_C),
    'amcl_fc03': dict(force_resample=True,  inj_thresh=0.3, **_C),
}
MOTIONS = os.environ.get('MOTIONS', 'baseline,amcl_at05,amcl_fc05,amcl_fc03').split(',')

DIAG_KEYS = ['inj_events', 'inj_particles', 'frac_steps_pinj', 'mean_pinj', 'n_resamples']


def process_well(wid):
    try:
        hw = pd.read_csv(os.path.join(BASE, f'{wid}__horizontal_well.csv'))
        tw = pd.read_csv(os.path.join(BASE, f'{wid}__typewell.csv'))
        tw_s = tw.sort_values('TVT')
        tw_tvt = tw_s.TVT.values.astype(float)
        tw_gr = tw_s.GR.fillna(tw_s.GR.mean()).values.astype(float)
        kn = hw[hw.TVT_input.notna()]
        ev = hw[hw.TVT_input.isna()]
        if len(ev) == 0 or len(kn) < 5:
            return None
        last = kn.iloc[-1]
        last_tvt, last_Z, last_MD = float(last.TVT_input), float(last.Z), float(last.MD)
        tw_at_k = np.interp(kn.TVT_input.values, tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(kn.GR.fillna(0).values - tw_at_k), 10., 60.))
        tail = kn.tail(30)
        dt = np.diff(tail.TVT_input.values); dz = np.diff(tail.Z.values); dm = np.diff(tail.MD.values)
        m = dm > 0
        ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
        md_v = ev.MD.values.astype(float)
        z_v = ev.Z.values.astype(float)
        gr_raw = hw.GR.values[ev.index]
        gr_v = hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
        true = ev.TVT.values.astype(float)
        n = len(true)
        per_sse = float(np.sum((true - last_tvt) ** 2))
        args = (md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir)
        rec = dict(wid=wid, n=n, n_known=len(kn), persist_sse=per_sse,
                   z_span=float(np.nanmax(z_v) - np.nanmin(z_v)),
                   md_span=float(md_v.max() - md_v.min()),
                   gr_nan_frac=float(np.mean(~np.isfinite(gr_raw))), gs=gs)
        for mo in MOTIONS:
            if mo == 'baseline':
                pred = ens(lambda s: run_pf_baseline(*args, seed=s), n_seeds=N_SEEDS, scale=SCALE)
                diag = None
            else:
                cfg = AMCL_CFG[mo]
                pred, diag = ens_diag(lambda s, c=cfg: run_pf_amcl(*args, seed=s, **c),
                                      n_seeds=N_SEEDS, scale=SCALE)
            err = true - pred
            rec[f'sse_{mo}'] = float(np.sum(err ** 2))
            rec[f'sumerr_{mo}'] = float(np.sum(err))
            if diag is not None:
                for k in DIAG_KEYS:
                    rec[f'{k}_{mo}'] = diag[k]
        return rec
    except Exception as e:
        return dict(wid=wid, n=0, error=repr(e))


def cols():
    base = ['wid', 'n', 'n_known', 'persist_sse', 'z_span', 'md_span', 'gr_nan_frac', 'gs']
    for mo in MOTIONS:
        base += [f'sse_{mo}', f'sumerr_{mo}']
        if mo != 'baseline':
            base += [f'{k}_{mo}' for k in DIAG_KEYS]
    return base


def main_chunk():
    chunk = int(os.environ.get('CHUNK', '0')); nch = int(os.environ.get('NCHUNK', '1'))
    wells = sorted(os.path.basename(f).split('__')[0]
                   for f in glob.glob(os.path.join(BASE, '*__horizontal_well.csv')))
    nw = int(os.environ.get('NWELLS', '0'))
    if nw > 0:
        wells = wells[:nw]
    mine = wells[chunk::nch]
    part = os.path.join(HERE, f'pw_part{chunk}.csv'); done = set()
    if os.path.exists(part):
        try:
            done = set(pd.read_csv(part).wid.unique())
        except Exception:
            pass
    C = cols(); new = not os.path.exists(part) or os.path.getsize(part) == 0
    f = open(part, 'a')
    if new:
        f.write(','.join(C) + '\n')
    t0 = time.time(); cnt = 0
    for wid in mine:
        if wid in done:
            continue
        r = process_well(wid)
        if r and r.get('n', 0) > 0:
            f.write(','.join(str(r.get(c, '')) for c in C) + '\n'); f.flush(); os.fsync(f.fileno())
        cnt += 1
        if cnt % 5 == 0:
            sys.stderr.write(f'[c{chunk}] {cnt}/{len(mine) - len(done)} {time.time() - t0:.0f}s\n')
            sys.stderr.flush()
    f.close(); sys.stderr.write(f'[c{chunk}] DONE {cnt} {time.time() - t0:.0f}s\n')


def combine():
    parts = sorted(glob.glob(os.path.join(HERE, 'pw_part*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates('wid')
    sse_cols = [c for c in df.columns if c.startswith('sse_') or c.startswith('sumerr_')] + ['persist_sse', 'n']
    bad = df[sse_cols].isna().any(axis=1)
    if bad.any():
        sys.stderr.write(f'WARNING: dropping {int(bad.sum())} wells with NaN sse/sumerr\n')
        df = df[~bad].reset_index(drop=True)
    df.to_csv(os.path.join(HERE, 'amcl_per_well.csv'), index=False)
    Ntot = df.n.sum()

    def pooled(c):
        return np.sqrt(df[c].sum() / Ntot)

    def betweenwithin(mo):
        sse = df[f'sse_{mo}'].values; se = df[f'sumerr_{mo}'].values; nn = df.n.values
        between = np.sqrt(np.sum(se ** 2 / nn) / Ntot)
        within = np.sqrt(np.sum(sse - se ** 2 / nn) / Ntot)
        return between, within

    present = [mo for mo in MOTIONS if f'sse_{mo}' in df.columns]
    print(f'=== exp158 AMCL-PF | {len(df)} wells | {N_SEEDS} seeds | motions={present} ===')
    print(f'   knobs: a_slow={A_SLOW} a_fast={A_FAST} inj_sigma_rate={INJ_SR} inj_thresh={INJ_THRESH}')
    pp = pooled('persist_sse')
    flag = '' if (abs(pp - 15.9099) < 0.01 or len(df) < 770) else '  <-- MISMATCH (expect 15.9099 at full 773)'
    print(f'sanity persist pooled = {pp:.4f}  (expect 15.9099 at full 773){flag}')

    base_pooled = pooled('sse_baseline') if 'sse_baseline' in df.columns else None
    hdr = f'{"motion":16s} {"pooled":>8s} {"between":>8s} {"within":>8s} {"vs base":>8s}'
    print('\n' + hdr); print('-' * len(hdr))
    for mo in present:
        b, wi = betweenwithin(mo); p = pooled(f'sse_{mo}')
        delta = f'{p - base_pooled:+.4f}' if base_pooled is not None else ''
        print(f'{mo:16s} {p:8.4f} {b:8.4f} {wi:8.4f} {delta:>8s}')

    # ---- THIN-TAIL screen: is the gain diffuse or concentrated in the diverged tail? ----
    if base_pooled is not None:
        base_sse = df['sse_baseline'].values
        nn = df.n.values
        base_rmse = np.sqrt(base_sse / nn)
        order = np.argsort(base_sse)[::-1]          # worst baseline wells first
        n_w = len(df)
        k5 = max(1, int(round(0.05 * n_w)))
        tail_idx = order[:k5]
        print('\n--- thin-tail screen (gain decomposition; deploy criterion per [[exp149]]/[[exp152]]) ---')
        print(f'{"motion":16s} {"dSSE_tot":>10s} {"%gain@w5%":>9s} {"med_dRMSE":>10s} {"#impr":>6s} {"#wors":>6s}')
        for mo in present:
            if mo == 'baseline':
                continue
            d_sse = df[f'sse_{mo}'].values - base_sse        # negative = improvement
            tot = d_sse.sum()
            tail_share = (d_sse[tail_idx].sum() / tot * 100.0) if tot != 0 else float('nan')
            mo_rmse = np.sqrt(df[f'sse_{mo}'].values / nn)
            med_drmse = float(np.median(mo_rmse - base_rmse))
            n_impr = int((d_sse < -1e-9).sum()); n_wors = int((d_sse > 1e-9).sum())
            print(f'{mo:16s} {tot:10.1f} {tail_share:8.1f}% {med_drmse:+10.4f} {n_impr:6d} {n_wors:6d}')
        print('  (%gain@w5% near 100 => thin-tail = rescue concentrated in worst-5% wells => LB non-transfer risk;')
        print('   med_dRMSE<0 => diffuse improvement reaching the median well => transfer-plausible.)')

    # ---- AMCL injection diagnostics: is the recovery actually firing? ----
    print('\n--- AMCL injection activity (mean over wells) ---')
    for mo in present:
        if mo == 'baseline' or f'inj_events_{mo}' not in df.columns:
            continue
        n_active = int((df[f'inj_events_{mo}'] > 0).sum())
        print(f'{mo:16s} wells_with_injection={n_active}/{len(df)} '
              f'mean_inj_events={df[f"inj_events_{mo}"].mean():.2f} '
              f'mean_inj_particles={df[f"inj_particles_{mo}"].mean():.1f} '
              f'mean_frac_steps_pinj={df[f"frac_steps_pinj_{mo}"].mean():.3f} '
              f'mean_pinj={df[f"mean_pinj_{mo}"].mean():.3f}')


if __name__ == '__main__':
    combine() if '--combine' in sys.argv else main_chunk()
