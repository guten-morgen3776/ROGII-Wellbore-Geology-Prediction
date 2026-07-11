"""
exp219 — 10-arm honest-CV 残差 Gram(exp211 build_gram8 の継承 + C_segment_pf 2 arm 追加)。

exp211 の 8 arm {base, combined, beam, selector, pers, uk, stiff, selector_decorr} に:
  8 cseg          = exp212 軸C C_segment_pf(区分線形セグメント SMC, mean scale5)= exp212 の LB 提出アーム
  9 selector_cseg = selector の base_s を **Cseg_s に全置換**(r=1, selector_decorr の Cseg 版)
を per-point で計算し、10x10 残差 Gram を per_well10.csv に保存する。

**arm0-7 は build_gram8 の実装を verbatim 再利用**(bg.eng/bg.sel/pf_stiff/同一 SEEDS)して
per_well8.csv と bit 一致 → parity で担保。cseg は exp212 seg_pf カーネルを verbatim import
(seg_engine)し **同一 seed(SeedSequence12345)/500 粒子/scale5** で忠実再現(smoke で 10.68195 検算)。

なぜ 2 arm か(affine で全戦略を張るため):
  - **arm8 cseg**            → 最終ブレンド winner ⊕ cseg / 大域 affine 用(exp212 LB=8.562 の相手)。
  - **arm9 selector_cseg**   → selector の base slot に Cseg を注入(=exp211 winner が stiff でやった機構の Cseg 版)。
    selector は base slot に対し **affine** なので、arm{3 selector, 7 selector_decorr, 9 selector_cseg} の
    affine 結合で「base_s を w_b·base+w_s·stiff+w_c·Cseg に置換した anchor」を全て張れる
    (selector_stiff = (arm7 − 0.65·arm3)/0.35 で復元可)。

  EXP/exp008/.venv/bin/python EXP/exp219/build_gram9.py --limit 8              # smoke(parity + cseg 検算)
  EXP/exp008/.venv/bin/python EXP/exp219/build_gram9.py --shard 0 --nshard 3   # 3 分割の shard0(background)
  EXP/exp008/.venv/bin/python EXP/exp219/build_gram9.py                        # full 773 単一プロセス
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
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp211'))
sys.path.insert(0, HERE)

import build_gram8 as bg8      # imports build_gram6(bg) + pf_stiff、UK reference 構築(数十秒)
import build_gram6 as bg
import pf_stiff
import seg_engine as se

eng = bg.eng
sel = bg.sel
prep_well = bg.prep_well
load_well = bg.load_well
build_setup = bg.build_setup
SEEDS = bg.SEEDS                # SeedSequence(12345).generate_state(128) == seg の seed
N_PART = bg.N_PART             # 500
SPREAD = bg.SPREAD             # 2.0
SCALE = bg.SCALE               # 5.0
SEL_SCALES = bg.SEL_SCALES     # (3,5,8,12)
_TRAIN = bg._TRAIN

PN_STIFF = bg8.PN_STIFF        # 0.7
DECORR_R = bg8.DECORR_R        # 0.35
ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff',
        'selector_decorr', 'cseg', 'selector_cseg']
NA = len(ARMS)

# seg seed は exp212 と同一(SeedSequence12345)。SEEDS(build_gram6 の ENTROPY=12345)と一致するが
# 明示のため seg_engine.default_seeds を使い、build 開始時に一致を assert する。
SEG_SEEDS = se.default_seeds(len(SEEDS))
assert np.array_equal(SEG_SEEDS, SEEDS), 'seg seeds must equal PF SEEDS (SeedSequence 12345)'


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

    # ---- UK arm = exp117 augment_k4_a1(build_gram8 と同一)----
    p_uk = bg._uk_augment(hw, wid, true, n)
    if p_uk is None:
        return None

    # ---- PF arms (exp166 engine, bit-identical to build_gram8) ----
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

    # ---- selector_decorr: selector の base を decorr blend(0.65 base + 0.35 stiff)に置換 ----
    scs = {s: eng.combine(pbs, lbs, s) for s in SEL_SCALES}
    stiff_s = scs[key] if key in scs else scs[5.0]
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    selector_decorr = (1 - hold_w) * ((1 - beam_w) * base_dc_s + beam_w * beam) + hold_w * pers  # arm 7

    # ---- cseg arm (exp212 C_segment_pf, same seeds → paired, scale5 mean) ----
    pcs, lcs = se.run_store_seg(S, SEG_SEEDS, n_particles=N_PART)
    cseg = se.combine(pcs, lcs, SCALE)                       # arm 8 (scale5) == exp212 canonical

    # ---- selector_cseg: selector の base_s を Cseg_s に全置換(r=1)----
    scc = {s: se.combine(pcs, lcs, s) for s in SEL_SCALES}
    cseg_s = scc[key] if key in scc else scc[5.0]
    selector_cseg = (1 - hold_w) * ((1 - beam_w) * cseg_s + beam_w * beam) + hold_w * pers        # arm 9

    preds = np.stack([base, combined, beam, selector, np.full(n, pers), p_uk,
                      stiff, selector_decorr, cseg, selector_cseg], axis=0)   # (10, n)
    R = preds - true                                                          # (10, n) residuals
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
    ap.add_argument('--shard', type=int, default=-1)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--out', default='per_well10.csv')
    args = ap.parse_args()

    wells = bg.list_train_wells() if hasattr(bg, 'list_train_wells') else __import__('pf_common').list_train_wells()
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
    print(f'\n=== exp219 gram10: {len(df)} wells, {N} pts, {time.time() - t0:.0f}s ===')
    print(f'max uk_align = {df.uk_align.max():.2e}')
    for i, aa in enumerate(ARMS):
        print(f'  {aa:>16} pooled = {pooled(i):.4f}')
    print('expect arm0-7: base 10.7248 / combined 10.5195 / beam 15.6972 / selector 10.1683 / '
          'pers 15.9099 / uk 10.6217 / stiff 11.0844 / selector_decorr 10.0835')
    print('expect arm8 cseg = 10.6820 (exp212 C_segment_pf standalone 10.68195)')


if __name__ == '__main__':
    main()
