"""
exp165 parity 検証:
  (A) numba base == exp160 pf_numba.run_ens(grid=True)         → EXACT(同一 numba コード・同一 seed)
  (B) numba base ≈ numpy-twin base(legacy MT, 同一 RNG 順)     → FP/resample chaos のみ(twin を reference 認定)
  (C) numba {t8,combined,kde} ≈ twin {同} (single-seed & pooled) → numba 変種が twin と同じ数式か
  (D) 原典 {exp159 t8 / exp149 kde / exp132 ramp}(default_rng)を同井で走らせ pooled 比較 → seed-draw 内で同程度か
  (E) persistence pooled == 15.9099 集計健全性
"""
import os, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
EXP149 = os.path.abspath(os.path.join(HERE, '..', 'exp149'))
sys.path.insert(0, HERE); sys.path.insert(0, EXP160)
import pf_engine as eng
import pf_twin as twin
import pf_numba
from pf_common import prep_well, list_train_wells, load_well, train_dir
from run_variants import build_setup, kde_for, SEEDS, SPREAD, SCALE

_TRAIN = train_dir()


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    wells = list_train_wells()[:nw]
    seeds5 = SEEDS[:8]      # small seed set for parity speed

    print(f"=== exp165 parity verify | {len(wells)} wells | {len(seeds5)} seeds ===\n")

    # ---------- (A) numba base == exp160 ----------
    print("(A) numba base vs exp160 pf_numba (bit-exact, single well, full 128 seeds combine):")
    amax = 0.0
    for wid in wells[:4]:
        S = prep_well(wid)
        if S is None or S["true"] is None:
            continue
        S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])
        pb, lb = eng.run_store(S, 'base', SEEDS, init_spread=SPREAD)
        mine = eng.combine(pb, lb, SCALE)
        ref = pf_numba.run_ens(S, n_seeds=len(SEEDS), n_particles=500, scale=SCALE, grid=True)
        d = float(np.max(np.abs(mine - ref)))
        amax = max(amax, d)
        print(f"    {wid}: max|diff|={d:.3e}")
    print(f"    -> A max|diff| = {amax:.3e}  {'EXACT-OK' if amax < 1e-9 else 'CHECK!'}\n")

    # ---------- (B,C) numba vs twin, single-seed + pooled ----------
    for variant in ['base', 't8', 'combined', 'kde']:
        print(f"({'B' if variant=='base' else 'C'}) numba '{variant}' vs numpy-twin:")
        ss_n = ss_t = 0.0; nn = 0; per_well_max = 0.0; seed0_max = 0.0
        for wid in wells:
            S = prep_well(wid)
            if S is None or S["true"] is None:
                continue
            S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])
            true = S["true"].astype(np.float64); n = len(true)
            bs = build_setup(wid_hw(wid), n, np.where(ev_of(wid))[0],
                             hw_xy(wid)[0], hw_xy(wid)[1]) if variant == 'combined' else None
            kd = kde_for(wid) if variant == 'kde' else None
            # numba
            pn, ln = eng.run_store(S, variant, seeds5, init_spread=SPREAD, build=bs, kde=kd)
            mn = eng.combine(pn, ln, SCALE)
            # twin (single seed0 for bit-ish check + full combine)
            preds_t = []; liks_t = []
            for s in seeds5:
                r, ll = twin.run_pf(variant, S, int(s), init_spread=SPREAD, build=bs, kde=kd)
                preds_t.append(r); liks_t.append(ll)
            preds_t = np.stack(preds_t); liks_t = np.array(liks_t)
            mt = eng.combine(preds_t, liks_t, SCALE)
            seed0_max = max(seed0_max, float(np.max(np.abs(pn[0] - preds_t[0]))))
            per_well_max = max(per_well_max, float(np.max(np.abs(mn - mt))))
            ss_n += float(np.sum((mn - true) ** 2)); ss_t += float(np.sum((mt - true) ** 2)); nn += n
        print(f"    seed0 max|diff|={seed0_max:.3e}  combined max|diff|={per_well_max:.3e}")
        print(f"    pooled numba={np.sqrt(ss_n/nn):.4f}  twin={np.sqrt(ss_t/nn):.4f}  "
              f"Δ={np.sqrt(ss_n/nn)-np.sqrt(ss_t/nn):+.4f}\n")

    # ---------- (E) persistence sanity (full 773 quick from prep) ----------
    print("(E) persistence pooled (all 773) sanity:")
    sse = 0.0; nn = 0
    for wid in list_train_wells():
        S = prep_well(wid)
        if S is None or S["true"] is None:
            continue
        t = S["true"]; sse += float(np.sum((t - S["last_tvt"]) ** 2)); nn += len(t)
    print(f"    persistence pooled = {np.sqrt(sse/nn):.4f}  (expect 15.9099)\n")


# small helpers to avoid reloading hw repeatedly in messy ways
_HW_CACHE = {}
def _hw(wid):
    if wid not in _HW_CACHE:
        _HW_CACHE[wid] = load_well(wid, _TRAIN)[0]
    return _HW_CACHE[wid]
def wid_hw(wid):
    return _hw(wid)
def ev_of(wid):
    return _hw(wid)['TVT_input'].isna().values
def hw_xy(wid):
    hw = _hw(wid); m = hw['TVT_input'].isna().values
    return hw['X'].values[m], hw['Y'].values[m]


if __name__ == '__main__':
    main()
