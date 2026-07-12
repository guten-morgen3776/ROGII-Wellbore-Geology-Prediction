"""
exp221 — 11-arm honest-CV 残差 Gram(exp219 build_gram9 の継承 + k16=exp195 を arm10 追加)。

exp219 の 10 arm {base, combined, beam, selector, pers, uk, stiff, selector_decorr, cseg, selector_cseg} に:
  10 k16 = exp195 K16-spline+kernel kNN(nested-LOO κ, honest 9.7766)
を per-point で追加し、11x11 残差 Gram を per_well11.csv に保存する。

**arm0-9 は build_gram9 の module-level エンジン(bg9.eng/bg9.sel/pf_stiff/seg_engine/同一 SEEDS)を
verbatim 再利用**して per_well10.csv と bit 一致(parity)。k16 は exp195 の honest per-well 予測
(dump_exp195.py の npz)を well 名 keyed でロードし、`ev` 順の整合を assert
(max|R0_195 − (true − pers)| < 1e-6)して arm10 に stack する。

  EXP/exp008/.venv/bin/python EXP/exp221/build_gram11.py --limit 8              # smoke(parity + k16 検算)
  EXP/exp008/.venv/bin/python EXP/exp221/build_gram11.py --shard 0 --nshard 3   # 3 分割 shard0(background)
  EXP/exp008/.venv/bin/python EXP/exp221/build_gram11.py                        # full 773 単一プロセス
"""
import os
import sys
import time
import csv
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp219'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp211'))

import build_gram9 as bg9    # exp219: imports build_gram8/6 + pf_stiff + seg_engine、UK reference 構築(数十秒)

# --- reuse build_gram9 の module-level エンジン(同一 seed → arm0-9 bit 一致)---
bg = bg9.bg
eng = bg9.eng
sel = bg9.sel
prep_well = bg9.prep_well
load_well = bg9.load_well
build_setup = bg9.build_setup
pf_stiff = bg9.pf_stiff
se = bg9.se
SEEDS = bg9.SEEDS
SEG_SEEDS = bg9.SEG_SEEDS
N_PART = bg9.N_PART
SPREAD = bg9.SPREAD
SCALE = bg9.SCALE
SEL_SCALES = bg9.SEL_SCALES
_TRAIN = bg9._TRAIN
PN_STIFF = bg9.PN_STIFF
DECORR_R = bg9.DECORR_R

ARMS = list(bg9.ARMS) + ['k16']        # arm10 = exp195
NA = len(ARMS)
assert NA == 11 and bg9.NA == 10

# --- exp195 honest per-well 予測(dump_exp195.py)---
_DUMP = os.path.join(HERE, 'exp195_honest_preds.npz')
_Z = np.load(_DUMP, allow_pickle=True)
_K16_PRED = {str(w): p.astype(np.float64) for w, p in zip(_Z['wells'], _Z['pred_h'])}
_K16_R0 = {str(w): r.astype(np.float64) for w, r in zip(_Z['wells'], _Z['R0'])}


def process_well(wid):
    """build_gram9.process_well を verbatim 再現し、arm10=k16(exp195 honest)を追加。"""
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = load_well(wid, _TRAIN)
    ev_mask = hw['TVT_input'].isna().values
    ev_idx = np.where(ev_mask)[0]
    true = S["true"].astype(np.float64)
    n = len(true)
    if n != int(ev_mask.sum()):
        return None
    pers = float(S["last_tvt"])

    # ---- alignment against exp034 (method-independent target) ----
    if wid not in bg._SLICE:
        raise RuntimeError(f'{wid} not in exp034 slices')
    a, b = bg._SLICE[wid]
    if (b - a) != n:
        raise RuntimeError(f'{wid} n mismatch exp034={b - a} here={n}')
    tgt34 = bg._TGT[a:b]
    amax = float(np.max(np.abs((true - pers) - tgt34)))
    if amax > 5e-2:
        raise RuntimeError(f'{wid} target misaligned max|d|={amax:.3e}')

    # ---- UK arm = exp117 augment_k4_a1(build_gram9 と同一)----
    p_uk = bg._uk_augment(hw, wid, true, n)
    if p_uk is None:
        return None

    # ---- PF arms (exp166 engine, bit-identical to build_gram9) ----
    S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    base = eng.combine(pb, lb, SCALE)
    bs = build_setup(hw, n, ev_idx, hw['X'].values[ev_mask], hw['Y'].values[ev_mask])
    pc, lc = eng.run_store(S, 'combined', SEEDS, n_particles=N_PART, init_spread=SPREAD, build=bs)
    combined = eng.combine(pc, lc, SCALE)
    beam = sel.run_beam_ensemble(hw, tw)[ev_mask]

    sc = {s: eng.combine(pb, lb, s) for s in SEL_SCALES}
    code, variant, n_eval, z_span = sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = sel.parse_selector_variant(variant)
    key = float(round(scale_v))
    base_s = sc[key] if key in sc else sc[5.0]
    selector = (1 - hold_w) * ((1 - beam_w) * base_s + beam_w * beam) + hold_w * pers

    pbs, lbs = pf_stiff.run_store_stiff(S, SEEDS, n_particles=N_PART, pn_mult=PN_STIFF)
    stiff = eng.combine(pbs, lbs, SCALE)

    scs = {s: eng.combine(pbs, lbs, s) for s in SEL_SCALES}
    stiff_s = scs[key] if key in scs else scs[5.0]
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    selector_decorr = (1 - hold_w) * ((1 - beam_w) * base_dc_s + beam_w * beam) + hold_w * pers

    pcs, lcs = se.run_store_seg(S, SEG_SEEDS, n_particles=N_PART)
    cseg = se.combine(pcs, lcs, SCALE)

    scc = {s: se.combine(pcs, lcs, s) for s in SEL_SCALES}
    cseg_s = scc[key] if key in scc else scc[5.0]
    selector_cseg = (1 - hold_w) * ((1 - beam_w) * cseg_s + beam_w * beam) + hold_w * pers

    # ---- arm10: k16 (exp195 honest, nested-LOO κ) ----
    if wid not in _K16_PRED:
        raise RuntimeError(f'{wid} missing in exp195 dump')
    ph = _K16_PRED[wid]; r0_195 = _K16_R0[wid]
    if len(ph) != n:
        raise RuntimeError(f'{wid} k16 len {len(ph)} != n {n}')
    ka = float(np.max(np.abs(r0_195 - (true - pers))))
    if ka > 1e-6:
        raise RuntimeError(f'{wid} k16 misaligned max|R0-(true-pers)|={ka:.3e}')
    k16 = pers + ph                                    # TVT 予測(pers==exp195 anchor で相殺→residual=ph−R0)

    preds = np.stack([base, combined, beam, selector, np.full(n, pers), p_uk,
                      stiff, selector_decorr, cseg, selector_cseg, k16], axis=0)   # (11, n)
    R = preds - true
    gram = R @ R.T
    sumerr = R.sum(axis=1)
    delta = preds - pers
    return dict(wid=wid, n=n, code=int(code), z_span=float(z_span),
                fold=-1, gram=gram, sumerr=sumerr, uk_align=amax, k16_align=ka,
                dmean=delta.mean(axis=1), dabsmean=np.abs(delta).mean(axis=1), dstd=delta.std(axis=1))


def _row_cols():
    cols = ['wid', 'n', 'code', 'z_span', 'fold', 'uk_align', 'k16_align']
    cols += [f'se_{a}' for a in ARMS]
    cols += [f'dm_{a}' for a in ARMS]
    cols += [f'dam_{a}' for a in ARMS]
    cols += [f'ds_{a}' for a in ARMS]
    for i in range(NA):
        for j in range(i, NA):
            cols.append(f'g_{i}_{j}')
    return cols


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', type=int, default=-1)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--out', default='per_well11.csv')
    args = ap.parse_args()

    wells = bg.list_train_wells()
    if args.limit:
        wells = wells[:args.limit]
    out = args.out
    if args.shard >= 0:
        wells = [w for k, w in enumerate(wells) if k % args.nshard == args.shard]
        out = out.replace('.csv', f'_shard{args.shard}of{args.nshard}.csv')

    part = os.path.join(HERE, out)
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
        row = [r['wid'], r['n'], r['code'], f"{r['z_span']:.6f}", r['fold'],
               f"{r['uk_align']:.2e}", f"{r['k16_align']:.2e}"]
        row += [f"{x:.8e}" for x in r['sumerr']]
        row += [f"{x:.8e}" for x in r['dmean']]
        row += [f"{x:.8e}" for x in r['dabsmean']]
        row += [f"{x:.8e}" for x in r['dstd']]
        for i in range(NA):
            for j in range(i, NA):
                row.append(f"{r['gram'][i, j]:.8e}")
        wr.writerow(row); f.flush()
        cnt += 1
        if cnt % 25 == 0:
            el = time.time() - t0
            sys.stderr.write(f'{cnt} done ({el:.0f}s, {el / cnt:.2f}s/well)\n'); sys.stderr.flush()
    f.close()

    df = pd.read_csv(part)
    N = int(df.n.sum())
    def pooled(idx):
        return float(np.sqrt(df[f'g_{idx}_{idx}'].sum() / N))
    print(f'\n=== exp221 gram11: {len(df)} wells, {N} pts, {time.time() - t0:.0f}s ===')
    print(f'max uk_align={df.uk_align.max():.2e}  max k16_align={df.k16_align.max():.2e}')
    for i, aa in enumerate(ARMS):
        print(f'  {aa:>16} pooled = {pooled(i):.4f}')
    print('expect arm0-9: base 10.7248 / combined 10.5195 / beam 15.6972 / selector 10.1683 / '
          'pers 15.9099 / uk 10.6217 / stiff 11.0844 / selector_decorr 10.0835 / cseg 10.6820')
    print('expect arm10 k16 = 9.7766 (exp195 honest nested-LOO)')


if __name__ == '__main__':
    main()
