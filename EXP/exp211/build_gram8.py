"""
exp211 — 8-arm honest-CV 残差 Gram を作る(exp169 build_gram6 の継承 + 2 arm 追加)。

exp169 の 6 arm {base, combined, beam, selector, pers, uk} に:
  6 stiff           = pn_mult=0.7 の stiff PF(scale5)= exp201 の decorrelation 相手
  7 selector_decorr = selector の base 成分を 0.65·base + 0.35·stiff に置換(ユーザ仮説)
を per-point で計算し、8x8 残差 Gram を per_well8.csv に保存する。

**arm0-5 は build_gram6 の実装を verbatim 再利用**(eng/sel/SEEDS/build_setup を import)して
per_well6.csv と bit 一致 → parity で担保。stiff は exp201 pf_numba_pn を per-seed で呼び、
base と同一 seed で paired(process noise スケールだけ変える忠実版)。

  EXP/exp008/.venv/bin/python EXP/exp211/build_gram8.py --limit 8   # smoke(parity+alignment)
  EXP/exp008/.venv/bin/python EXP/exp211/build_gram8.py             # full 773(background ~1.5h)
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
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp169'))

# build_gram6 の module-level 初期化(UK reference/variogram/groups build 等)をそのまま流用。
# import 時に UK reference を構築するため数十秒かかる(必要な処理)。
import build_gram6 as bg   # noqa
import pf_stiff

eng = bg.eng
sel = bg.sel
prep_well = bg.prep_well
load_well = bg.load_well
build_setup = bg.build_setup
SEEDS = bg.SEEDS
N_PART = bg.N_PART
SPREAD = bg.SPREAD
SCALE = bg.SCALE
SEL_SCALES = bg.SEL_SCALES
_TRAIN = bg._TRAIN

PN_STIFF = 0.7          # exp201 最良の stiff(mild, corr≈0.88)
DECORR_R = 0.35         # decorr blend の stiff 重み(exp201: 0.65 base / 0.35 stiff)
ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff', 'selector_decorr']
NA = len(ARMS)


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
        return None
    pers = float(S["last_tvt"])

    # ---- alignment against exp034 (method-independent target = true - last) ----
    if wid not in bg._SLICE:
        raise RuntimeError(f'{wid} not in exp034 slices')
    a, b = bg._SLICE[wid]
    if (b - a) != n:
        raise RuntimeError(f'{wid} n mismatch exp034={b - a} here={n}')
    tgt34 = bg._TGT[a:b]
    amax = float(np.max(np.abs((true - pers) - tgt34)))
    if amax > 5e-2:
        raise RuntimeError(f'{wid} target misaligned max|d|={amax:.3e}')

    # ---- UK arm = exp117 augment_k4_a1(build_gram6 と同一)----
    p_uk = bg._uk_augment(hw, wid, true, n)
    if p_uk is None:
        return None

    # ---- PF arms (exp166 engine, bit-identical to build_gram6) ----
    S["gg"], S["vmin"], S["step"] = eng._build_grid(S["tw_tvt"], S["tw_gr"])
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    base = eng.combine(pb, lb, SCALE)
    bs = build_setup(hw, n, ev_idx, hw['X'].values[ev_mask], hw['Y'].values[ev_mask])
    pc, lc = eng.run_store(S, 'combined', SEEDS, n_particles=N_PART, init_spread=SPREAD, build=bs)
    combined = eng.combine(pc, lc, SCALE)
    beam = sel.run_beam_ensemble(hw, tw)[ev_mask]

    # selector: scale-route base seeds + beam-mix + persistence-hold (exp023)
    sc = {s: eng.combine(pb, lb, s) for s in SEL_SCALES}
    code, variant, n_eval, z_span = sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = sel.parse_selector_variant(variant)
    key = float(round(scale_v))
    base_s = sc[key] if key in sc else sc[5.0]
    selector = (1 - hold_w) * ((1 - beam_w) * base_s + beam_w * beam) + hold_w * pers

    # ---- stiff arm (exp201 pn_mult=0.7, same seeds → paired) ----
    pbs, lbs = pf_stiff.run_store_stiff(S, SEEDS, n_particles=N_PART, pn_mult=PN_STIFF)
    stiff = eng.combine(pbs, lbs, SCALE)                      # arm 6 (scale5)

    # ---- selector_decorr: selector の base を decorr blend に置換(0.65 base + 0.35 stiff)----
    scs = {s: eng.combine(pbs, lbs, s) for s in SEL_SCALES}
    stiff_s = scs[key] if key in scs else scs[5.0]
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    selector_decorr = (1 - hold_w) * ((1 - beam_w) * base_dc_s + beam_w * beam) + hold_w * pers  # arm 7

    preds = np.stack([base, combined, beam, selector,
                      np.full(n, pers), p_uk, stiff, selector_decorr], axis=0)   # (8, n)
    R = preds - true                                                             # (8, n) residuals
    gram = R @ R.T
    sumerr = R.sum(axis=1)
    delta = preds - pers
    dmean = delta.mean(axis=1)
    dabsmean = np.abs(delta).mean(axis=1)
    dstd = delta.std(axis=1)
    return dict(wid=wid, n=n, code=int(code), z_span=float(z_span),
                fold=-1, gram=gram, sumerr=sumerr, uk_align=amax,
                dmean=dmean, dabsmean=dabsmean, dstd=dstd)


def _row_cols():
    cols = ['wid', 'n', 'code', 'z_span', 'fold', 'uk_align']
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
    ap.add_argument('--out', default='per_well8.csv')
    args = ap.parse_args()

    wells = bg.list_train_wells() if hasattr(bg, 'list_train_wells') else __import__('pf_common').list_train_wells()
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
        row = [r['wid'], r['n'], r['code'], f"{r['z_span']:.6f}", r['fold'], f"{r['uk_align']:.2e}"]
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
    print(f'\n=== exp211 gram8: {len(df)} wells, {N} pts, {time.time() - t0:.0f}s ===')
    print(f'max uk_align = {df.uk_align.max():.2e}')
    for i, aa in enumerate(ARMS):
        print(f'  {aa:>16} pooled = {pooled(i):.4f}')
    print('expect arm0-5: base 10.7248 / combined 10.5195 / beam 15.6972 / selector 10.1683 / '
          'pers 15.9099 / uk 10.6217')


if __name__ == '__main__':
    main()
