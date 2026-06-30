"""
exp165 — 5 つの PF 系手法を **同一 exp160 numba_grid base・同一 seed 集合(paired)** で
honest 773 CV 評価し、各手法の per-well 残差を「組み合わせ解析」に十分な形で保存する。

評価する 7 arm(0..6):
  0 base     : exp160 numba_grid PF (kernel gauss, gauss-momentum, typewell, scale=5)
  1 t8       : exp159 Student-t(nu=8) kernel                      (他は base と同一)
  2 combined : exp132 ramp 参照(自ビルド×型井, w=clip(1-d/2400))   (他は base と同一)
  3 kde      : exp149 kde_heavy 提案(データ学習 heavy-tail dip)     (他は base と同一)
  4 beam     : exp023 14-config beam ensemble(GR 追従の独立経路)
  5 pers     : flat persistence (last_tvt)
  6 selector : exp023 selector(base PF を scale routing + beam-mix + persistence-hold)

base/t8/combined/kde は**同一 seed 配列**(SeedSequence(12345))で走らせるため per-seed paired。
保存(per well, memsafe streaming): 残差 r_a = pred_a - true について
  - Gram[7,7] = Σ_points r_a·r_b    (任意の凸ブレンドの SSE = wᵀGw / oracle 選択 / 相関 が全部出る)
  - sumerr[7] = Σ_points r_a          (between/within 分解, thin-tail dSSE 用)
  - n, code, z_span, fold             (selector bin・層別用)
集計健全性: pers arm の pooled = 15.9099(exp001)で公式773CV と同集計を検算。

  python run_variants.py --limit 12     # smoke
  python run_variants.py                # full 773  (background)
"""
import os, sys, glob, time, csv
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
EXP023 = os.path.abspath(os.path.join(HERE, '..', 'exp023'))
EXP149 = os.path.abspath(os.path.join(HERE, '..', 'exp149'))
sys.path.insert(0, HERE); sys.path.insert(0, EXP160); sys.path.insert(0, EXP023)

import pf_engine as eng
from pf_common import prep_well, list_train_wells, load_well, train_dir
import exp023_cv as sel   # run_beam_ensemble, selector_well_code, parse_selector_variant

N_SEEDS = int(os.environ.get('NSEEDS', '128'))
N_PART = int(os.environ.get('NPART', '500'))
SPREAD = 2.0          # exp160 base init spread (paired across all arms)
SCALE = 5.0           # deploy
ENTROPY = 12345
ARMS = ['base', 't8', 'combined', 'kde', 'beam', 'pers', 'selector']
NA = len(ARMS)
SEL_SCALES = (3.0, 5.0, 8.0, 12.0)

_TRAIN = train_dir()
SEEDS = np.random.SeedSequence(ENTROPY).generate_state(N_SEEDS).astype(np.int64)

# ---- KDE proposal banks (exp149, leave-one-fold-out, leak-free) ----
_B = np.load(os.path.join(EXP149, 'dist_banks.npz'), allow_pickle=True)
_WELL2FOLD = {w: int(f) for w, f in zip(_B['wells'], _B['folds'])}


def kde_for(wid):
    tag = str(_WELL2FOLD.get(wid, -1)) if wid in _WELL2FOLD else 'g'
    if tag == '-1':
        tag = 'g'
    return dict(innov=_B[f'full_{tag}'], mom=float(_B[f'mom_{tag}'][0]),
                rate_lo=float(_B[f'rate_lo_{tag}'][0]), rate_hi=float(_B[f'rate_hi_{tag}'][0]),
                fold=_WELL2FOLD.get(wid, -1))


def incl_deg(df):
    dZ = df.Z.diff(); dXY = np.hypot(df.X.diff(), df.Y.diff())
    return np.degrees(np.arctan2(dXY, -dZ))


def make_ref(tvt, gr):
    m = np.isfinite(tvt) & np.isfinite(gr); tvt, gr = tvt[m], gr[m]
    if len(tvt) < 2:
        return None, None
    o = np.argsort(tvt); tvt, gr = tvt[o], gr[o]
    u, idx = np.unique(tvt, return_inverse=True)
    g = np.zeros_like(u); c = np.zeros_like(u)
    np.add.at(g, idx, gr); np.add.at(c, idx, 1.0)
    return u, g / c


def build_setup(hw, n_eval, ev_index, ev_X, ev_Y):
    """exp132 combined-ref: 自ビルド grid + ramp 重み w_steps(eval点ごと)。leak-free(TVT_input known-only)。"""
    hw = hw.copy()
    hw['incl'] = incl_deg(hw)
    hor = hw.incl.values >= 85
    il = int(np.argmax(hor)) if hor.any() else len(hw)
    build = hw.iloc[:il]
    Ta, Ga = make_ref(build.TVT_input.values, build.GR.values)
    if Ta is None or len(Ta) < 2:
        return dict(has_build=False)
    ggb, vminb, stepb = eng._build_grid(Ta, Ga)
    bx, by = build.X.values, build.Y.values
    if len(bx) > 0:
        d_ev = np.sqrt((ev_X[:, None] - bx[None, :]) ** 2 + (ev_Y[:, None] - by[None, :]) ** 2).min(axis=1)
    else:
        d_ev = np.full(n_eval, 1e9)
    w_steps = np.clip(1.0 - d_ev / 2400.0, 0.0, 1.0).astype(np.float64)
    return dict(has_build=True, ggb=ggb, vminb=vminb, stepb=stepb,
                a0b=float(Ta[0]), a1b=float(Ta[-1]), w_steps=w_steps)


def process_well(wid):
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = load_well(wid, _TRAIN)
    ev_mask = hw['TVT_input'].isna().values
    ev_idx = np.where(ev_mask)[0]
    true = S["true"].astype(np.float64)
    n = len(true)
    if n != int(ev_mask.sum()):
        return None  # alignment guard
    pers = float(S["last_tvt"])

    # grid (shared typewell reference for base/t8/combined)
    S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])

    # arm predictions (n,)
    preds = {}

    # base PF (store seeds for base + selector multi-scale)
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    preds['base'] = eng.combine(pb, lb, SCALE)

    # t8
    pt, lt = eng.run_store(S, 't8', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    preds['t8'] = eng.combine(pt, lt, SCALE)

    # combined (ramp)
    bs = build_setup(hw, n, ev_idx, hw['X'].values[ev_mask], hw['Y'].values[ev_mask])
    pc, lc = eng.run_store(S, 'combined', SEEDS, n_particles=N_PART, init_spread=SPREAD, build=bs)
    preds['combined'] = eng.combine(pc, lc, SCALE)

    # kde_heavy
    pk, lk = eng.run_store(S, 'kde', SEEDS, n_particles=N_PART, init_spread=SPREAD, kde=kde_for(wid))
    preds['kde'] = eng.combine(pk, lk, SCALE)

    # beam ensemble (exp023, GR-following independent path)
    preds['beam'] = sel.run_beam_ensemble(hw, tw)[ev_mask]

    # persistence
    preds['pers'] = np.full(n, pers)

    # selector (exp023): route base PF multi-scale + beam-mix + persistence-hold
    sc = {s: eng.combine(pb, lb, s) for s in SEL_SCALES}
    code, variant, n_eval, z_span = sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = sel.parse_selector_variant(variant)
    base_s = sc[float(round(scale_v))] if float(round(scale_v)) in sc else sc[5.0]
    sel_pred = (1 - hold_w) * ((1 - beam_w) * base_s + beam_w * preds['beam']) + hold_w * pers
    preds['selector'] = sel_pred

    # residuals -> Gram + sumerr
    R = np.stack([preds[a] - true for a in ARMS], 0)   # (NA, n)
    gram = R @ R.T                                      # (NA, NA)
    sumerr = R.sum(axis=1)                              # (NA,)
    return dict(wid=wid, n=n, code=int(code), z_span=float(z_span),
                fold=int(_WELL2FOLD.get(wid, -1)),
                gram=gram, sumerr=sumerr)


def _row_cols():
    cols = ['wid', 'n', 'code', 'z_span', 'fold']
    cols += [f'se_{a}' for a in ARMS]
    for i in range(NA):
        for j in range(i, NA):
            cols.append(f'g_{i}_{j}')
    return cols


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='per_well.csv')
    args = ap.parse_args()

    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    part = os.path.join(HERE, args.out)
    done = set()
    if os.path.exists(part) and os.path.getsize(part) > 0:
        try:
            done = set(pd.read_csv(part).wid.astype(str))
        except Exception:
            pass
    cols = _row_cols()
    new = not os.path.exists(part) or os.path.getsize(part) == 0
    f = open(part, 'a', newline='')
    wr = csv.writer(f)
    if new:
        wr.writerow(cols)

    t0 = time.time(); cnt = 0
    for wid in wells:
        if wid in done:
            continue
        try:
            r = process_well(wid)
        except Exception as e:
            sys.stderr.write(f'[err] {wid}: {repr(e)}\n'); sys.stderr.flush()
            continue
        if r is None:
            continue
        row = [r['wid'], r['n'], r['code'], f"{r['z_span']:.6f}", r['fold']]
        row += [f"{x:.8e}" for x in r['sumerr']]
        for i in range(NA):
            for j in range(i, NA):
                row.append(f"{r['gram'][i, j]:.8e}")
        wr.writerow(row); f.flush(); os.fsync(f.fileno())
        cnt += 1
        if cnt % 25 == 0:
            el = time.time() - t0
            sys.stderr.write(f'{cnt} done ({el:.0f}s, {el/cnt:.2f}s/well)\n'); sys.stderr.flush()
    f.close()

    # quick sanity (persistence pooled)
    df = pd.read_csv(part)
    NN = df.n.sum()
    per_pooled = float(np.sqrt(df['g_5_5'].sum() / NN))
    base_pooled = float(np.sqrt(df['g_0_0'].sum() / NN))
    sys.stderr.write(f'\n=== exp165 done: {len(df)} wells, {NN} pts, {time.time()-t0:.0f}s ===\n')
    sys.stderr.write(f'persistence pooled = {per_pooled:.4f}  (expect 15.9099 @773)\n')
    sys.stderr.write(f'base PF pooled     = {base_pooled:.4f}  (expect ~10.7248 @773 = exp160)\n')


if __name__ == '__main__':
    main()
