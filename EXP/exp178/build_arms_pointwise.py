"""
exp178 — exp169 Blend C を per-point で再構成するため、PF selector / augment-UK(+base/combined)
の **per-point delta**(= pred − last_known_tvt)を 773 井分 dump する。

exp169/build_gram6.py は per-well Gram のみ保存し per-point を捨てている。ここでは build_gram6 を
import して **その engine 設定(seeds/PF/UK)を verbatim 再利用**(bit 一致)し、process_well と同一の
計算から per-point 配列だけを取り出して保存する。整列は build_gram6 と同じ exp034 target 照合で保証。

保存(per-well npz, resumable): arm_cache/{wid}.npz  keys = base_d, combined_d, selector_d, uk_d, n
  (_d = pred − last。target = true − last は exp034_components.npz から取れるので true は保存不要)

  EXP/exp008/.venv/bin/python EXP/exp178/build_arms_pointwise.py --limit 8   # smoke(parity+alignment)
  EXP/exp008/.venv/bin/python EXP/exp178/build_arms_pointwise.py             # full 773(background ~1h)

parity(full 実行後 verify_arms.py): base 10.7248 / combined 10.5195 / selector 10.1683 / uk 10.6217
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp169'))
import build_gram6 as B   # module-level: builds exp117 UK reference/variogram/groups(数秒)+ engine setup

CACHE = os.path.join(HERE, 'arm_cache')
os.makedirs(CACHE, exist_ok=True)


def compute_well(wid):
    """build_gram6.process_well と同一計算。per-point delta(pred−last)を返す。"""
    S = B.prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = B.load_well(wid, B._TRAIN)
    ev_mask = hw['TVT_input'].isna().values
    ev_idx = np.where(ev_mask)[0]
    true = S["true"].astype(np.float64)
    n = len(true)
    if n != int(ev_mask.sum()):
        return None
    pers = float(S["last_tvt"])

    # alignment against exp034 (method-independent target = true - last)
    a, b = B._SLICE[wid]
    if (b - a) != n:
        raise RuntimeError(f'{wid} n mismatch exp034={b - a} here={n}')
    tgt34 = B._TGT[a:b]
    amax = float(np.max(np.abs((true - pers) - tgt34)))
    if amax > 5e-2:
        raise RuntimeError(f'{wid} target misaligned max|d|={amax:.3e}')

    # UK arm = exp117 augment_k4_a1(ユーザ指定)
    p_uk = B._uk_augment(hw, wid, true, n)
    if p_uk is None:
        return None

    # PF arms (exp166 engine, bit-identical to build_gram6)
    S["gg"], S["vmin"], S["step"] = B.eng._build_grid(S["tw_tvt"], S["tw_gr"])
    pb, lb = B.eng.run_store(S, 'base', B.SEEDS, n_particles=B.N_PART, init_spread=B.SPREAD)
    base = B.eng.combine(pb, lb, B.SCALE)
    bs = B.build_setup(hw, n, ev_idx, hw['X'].values[ev_mask], hw['Y'].values[ev_mask])
    pc, lc = B.eng.run_store(S, 'combined', B.SEEDS, n_particles=B.N_PART, init_spread=B.SPREAD, build=bs)
    combined = B.eng.combine(pc, lc, B.SCALE)
    beam = B.sel.run_beam_ensemble(hw, tw)[ev_mask]
    sc = {s: B.eng.combine(pb, lb, s) for s in B.SEL_SCALES}
    code, variant, n_eval, z_span = B.sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = B.sel.parse_selector_variant(variant)
    base_s = sc[float(round(scale_v))] if float(round(scale_v)) in sc else sc[5.0]
    selector = (1 - hold_w) * ((1 - beam_w) * base_s + beam_w * beam) + hold_w * pers

    return dict(n=n, amax=amax,
                base_d=(base - pers), combined_d=(combined - pers),
                selector_d=(selector - pers), uk_d=(np.asarray(p_uk, float) - pers))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    wells = B.list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    t0 = time.time(); cnt = 0; skipped = []
    for wid in wells:
        out = os.path.join(CACHE, f'{wid}.npz')
        if os.path.exists(out):
            continue
        try:
            r = compute_well(wid)
        except Exception as e:
            sys.stderr.write(f'[err] {wid}: {repr(e)}\n'); sys.stderr.flush()
            continue
        if r is None:
            skipped.append(wid); sys.stderr.write(f'[skip] {wid}\n'); sys.stderr.flush()
            continue
        np.savez(out,
                 base_d=r['base_d'].astype(np.float32),
                 combined_d=r['combined_d'].astype(np.float32),
                 selector_d=r['selector_d'].astype(np.float32),
                 uk_d=r['uk_d'].astype(np.float32),
                 n=np.int64(r['n']))
        cnt += 1
        if cnt % 25 == 0:
            el = time.time() - t0
            sys.stderr.write(f'{cnt} done ({el:.0f}s, {el / cnt:.2f}s/well)\n'); sys.stderr.flush()
    print(f'=== exp178 arms: {cnt} new wells, {len(skipped)} skipped, {time.time() - t0:.0f}s ===', flush=True)
    if skipped:
        print(f'skipped(UK/align fail): {skipped}', flush=True)


if __name__ == '__main__':
    main()
