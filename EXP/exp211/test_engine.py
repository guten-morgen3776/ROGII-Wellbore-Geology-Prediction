"""exp211 engine parity: stiff(pn1.0)==base(bit) & stiff(pn0.7)==exp201 cache(bit)."""
import os, sys
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp166'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp160'))
import pf_engine as eng
from pf_common import prep_well, list_train_wells
import pf_stiff

ENTROPY = 12345
N_SEEDS = 128
N_PART = 500
SCALE = 5.0
SEEDS = np.random.SeedSequence(ENTROPY).generate_state(N_SEEDS).astype(np.int64)

cache = np.load(os.path.join(ROOT, 'EXP', 'exp201', 'blend_cache.npz'))
cwid = cache['wid'].astype(str)
cn = cache['n']; cbounds = cache['bounds']
coff = {w: (int(cbounds[i]), int(cn[i])) for i, w in enumerate(cwid)}
cbase = cache['base']; cstiff = cache['stiff_0.7']; ctrue = cache['true']

wells = [w for w in list_train_wells()][:8]
print('warmup...')
S0 = None
for w in wells:
    S0 = prep_well(w)
    if S0 is not None and S0['true'] is not None:
        S0['gg'], S0['vmin'], S0['step'] = eng._build_grid(S0['tw_tvt'], S0['tw_gr'])
        eng.run_store(S0, 'base', SEEDS[:4], n_particles=50)
        pf_stiff.run_store_stiff(S0, SEEDS[:4], n_particles=50, pn_mult=0.7)
        break

max_b_vs_cache = 0.0; max_pn1_vs_base = 0.0; max_pn07_vs_cache = 0.0
for w in wells:
    S = prep_well(w)
    if S is None or S['true'] is None:
        continue
    S['gg'], S['vmin'], S['step'] = eng._build_grid(S['tw_tvt'], S['tw_gr'])
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=2.0)
    base = eng.combine(pb, lb, SCALE)
    pb1, lb1 = pf_stiff.run_store_stiff(S, SEEDS, n_particles=N_PART, pn_mult=1.0)
    stiff1 = eng.combine(pb1, lb1, SCALE)
    pb7, lb7 = pf_stiff.run_store_stiff(S, SEEDS, n_particles=N_PART, pn_mult=0.7)
    stiff7 = eng.combine(pb7, lb7, SCALE)
    off, nn = coff[w]
    cb = cbase[off:off+nn]; cs = cstiff[off:off+nn]; ct = ctrue[off:off+nn]
    assert np.array_equal(ct, S['true'].astype(np.float64)), f'{w} true mismatch (alignment!)'
    max_b_vs_cache = max(max_b_vs_cache, float(np.max(np.abs(base - cb))))
    max_pn1_vs_base = max(max_pn1_vs_base, float(np.max(np.abs(stiff1 - base))))
    max_pn07_vs_cache = max(max_pn07_vs_cache, float(np.max(np.abs(stiff7 - cs))))
    print(f'{w}: n={nn}  base-vs-cache={np.max(np.abs(base-cb)):.2e}  '
          f'pn1-vs-base={np.max(np.abs(stiff1-base)):.2e}  pn07-vs-cache={np.max(np.abs(stiff7-cs)):.2e}')

print(f'\nMAX base-vs-cache     = {max_b_vs_cache:.3e}  (want 0)')
print(f'MAX stiff(pn1)-vs-base= {max_pn1_vs_base:.3e}  (want 0)')
print(f'MAX stiff(pn0.7)-cache= {max_pn07_vs_cache:.3e}  (want 0)')
ok = max_b_vs_cache == 0 and max_pn1_vs_base == 0 and max_pn07_vs_cache == 0
print('PARITY OK' if ok else 'PARITY FAIL')
