"""exp158 unit checks (fast, local):
  1) BIT-EXACT: run_pf_amcl(inject=False) must reproduce run_pf_baseline for-bit across wells/seeds.
     This proves the AMCL code adds ZERO behavioral change when disabled (no stray rng draws),
     so any measured delta is the injection, not a refactor artifact.
  2) SMOKE: run_pf_amcl(inject=True) runs, and injections actually FIRE on a hard (diverging) well.
  3) ANCHOR: a few-well persistence pooled (cheap proxy that the loader matches exp135/exp149).
"""
import os, glob, sys
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
sys.path.insert(0, HERE)
from amcl_pf_core import run_pf_baseline, run_pf_amcl


def load_args(wid):
    hw = pd.read_csv(os.path.join(BASE, f'{wid}__horizontal_well.csv'))
    tw = pd.read_csv(os.path.join(BASE, f'{wid}__typewell.csv'))
    tw_s = tw.sort_values('TVT')
    tw_tvt = tw_s.TVT.values.astype(float)
    tw_gr = tw_s.GR.fillna(tw_s.GR.mean()).values.astype(float)
    kn = hw[hw.TVT_input.notna()]; ev = hw[hw.TVT_input.isna()]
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
    md_v = ev.MD.values.astype(float); z_v = ev.Z.values.astype(float)
    gr_v = hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
    true = ev.TVT.values.astype(float)
    return (md_v, z_v, gr_v, tw_tvt, tw_gr, gs, last_tvt, last_Z, last_MD, ir), true, float(last_tvt)


def main():
    wells = sorted(os.path.basename(f).split('__')[0]
                   for f in glob.glob(os.path.join(BASE, '*__horizontal_well.csv')))
    test_wells = wells[:12]

    # --- 1) bit-exact: inject=False == baseline ---
    print('=== 1) BIT-EXACT: run_pf_amcl(inject=False) vs run_pf_baseline ===')
    max_abs = 0.0; checked = 0
    for wid in test_wells:
        got = load_args(wid)
        if got is None:
            continue
        args, true, _ = got
        for s in (0, 1, 7, 42):
            rb, llb = run_pf_baseline(*args, seed=s)
            ra, lla, _ = run_pf_amcl(*args, inject=False, seed=s)
            da = float(np.max(np.abs(rb - ra)))
            dl = abs(llb - lla)
            max_abs = max(max_abs, da, dl)
            checked += 1
    print(f'  checked {checked} (well,seed) pairs | max|Δpred|+max|Δll| = {max_abs:.3e}')
    assert max_abs == 0.0, 'NOT bit-exact: inject=False diverges from baseline -> stray rng draw'
    print('  PASS: inject=False is bit-identical to baseline.\n')

    # --- 2) smoke: inject=True fires and runs ---
    print('=== 2) SMOKE: inject=True runs; report injection activity over test wells ===')
    any_fired = False
    for wid in test_wells[:6]:
        got = load_args(wid)
        if got is None:
            continue
        args, true, last_tvt = got
        ra, lla, dg = run_pf_amcl(*args, inject=True, force_resample=True, seed=0)
        rmse_b = np.sqrt(np.mean((true - run_pf_baseline(*args, seed=0)[0]) ** 2))
        rmse_a = np.sqrt(np.mean((true - ra) ** 2))
        if dg['inj_events'] > 0:
            any_fired = True
        print(f'  {wid}: inj_events={dg["inj_events"]:3d} inj_particles={dg["inj_particles"]:5d} '
              f'frac_steps_pinj={dg["frac_steps_pinj"]:.3f} mean_pinj={dg["mean_pinj"]:.3f} '
              f'n_resamp={dg["n_resamples"]:3d} | seed0 rmse base={rmse_b:.2f} amcl={rmse_a:.2f}')
    print(f'  injection fired on >=1 test well: {any_fired}\n')

    # --- 3) loader anchor: persistence pooled on test wells (cheap sanity loader matches exp135) ---
    sse = 0.0; nn = 0
    for wid in test_wells:
        got = load_args(wid)
        if got is None:
            continue
        _, true, last_tvt = got
        sse += float(np.sum((true - last_tvt) ** 2)); nn += len(true)
    print(f'=== 3) ANCHOR: persistence pooled over {len(test_wells)} test wells = {np.sqrt(sse/nn):.4f} '
          f'(full-773 must be 15.9099 in combine) ===')
    print('\nALL CHECKS DONE.')


if __name__ == '__main__':
    main()
