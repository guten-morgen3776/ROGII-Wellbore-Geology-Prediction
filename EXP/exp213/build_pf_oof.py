"""
exp213 — exp211 winner(selector_decorr anchor + 崩壊井 UK 救済)の per-point honest OOF を再生成する。

exp211 は per-well 残差 Gram(per_well8.csv)しか保存していないため、exp209 型の per-point
ブレンド枠(exp178 Gram + exp094 projection)に「PF アーム = exp211 winner」を差し込むには
winner の per-point OOF 予測が要る。arm_cache には selector_decorr(routed-scale)も stiff_s も
無いので、engine を再実行して忠実再生成する。

build_gram8.process_well を per-point 出力に拡張(bit 一致担保: 同一 eng/sel/SEEDS/UK ref)。
各井の per-point delta(pred-pers)を保存し、gate は dis(decorr,combined)=winner の崩壊信号
(μ=1.904763, σ=3.259808, α=1.0, τ=1.0)。出力を exp034 canonical 順に組み立てて npz 化。

保存 arm(delta = pred - last_tvt, arms178 と同形式):
  base, combined, beam, selector, uk, stiff, selector_decorr, winner211
  + 井別 g_r(rescue gate), dis_decorr_combined, dis_base_combined

  EXP/exp008/.venv/bin/python EXP/exp213/build_pf_oof.py --limit 4      # smoke(parity)
  EXP/exp008/.venv/bin/python EXP/exp213/build_pf_oof.py --workers 8    # full 773
  EXP/exp008/.venv/bin/python EXP/exp213/build_pf_oof.py --assemble     # per-well npz → 1 npz(exp034順)
"""
import os
import sys
import time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp211'))

# build_gram8 imports build_gram6 (UK reference build ~数十秒) + pf_stiff
import build_gram8 as BG8  # noqa: E402

eng = BG8.eng
sel = BG8.sel
prep_well = BG8.prep_well
load_well = BG8.load_well
build_setup = BG8.build_setup
SEEDS = BG8.SEEDS
N_PART = BG8.N_PART
SPREAD = BG8.SPREAD
SCALE = BG8.SCALE
SEL_SCALES = BG8.SEL_SCALES
_TRAIN = BG8._TRAIN
pf_stiff = BG8.pf_stiff
bg = BG8.bg
PN_STIFF = BG8.PN_STIFF          # 0.7
DECORR_R = BG8.DECORR_R          # 0.35

# winner rescue gate(exp211 build_submission GATE_CONST['decorr'] + P['alpha'/'tau'])
GATE_MU, GATE_SD = 1.904763, 3.259808     # dis_decorr_combined moments (773 honest)
BASE_MU, BASE_SD = 1.484404970195272, 3.3103785435826905  # dis_base_combined(Blend C, 参考)
RESCUE_ALPHA, GATE_TAU = 1.0, 1.0

OUTDIR = os.path.join(HERE, 'oof_arms')
ARMS_SAVE = ['base', 'combined', 'beam', 'selector', 'uk', 'stiff', 'selector_decorr', 'winner211']


def process_well(wid):
    """build_gram8.process_well を per-point 出力に拡張(数式は完全同一)。"""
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

    # alignment vs exp034(target = true - last)
    if wid not in bg._SLICE:
        raise RuntimeError(f'{wid} not in exp034 slices')
    a, b = bg._SLICE[wid]
    if (b - a) != n:
        raise RuntimeError(f'{wid} n mismatch exp034={b - a} here={n}')
    tgt34 = bg._TGT[a:b]
    amax = float(np.max(np.abs((true - pers) - tgt34)))
    if amax > 5e-2:
        raise RuntimeError(f'{wid} target misaligned max|d|={amax:.3e}')

    # UK arm(exp117 augment_k4_a1)
    p_uk = bg._uk_augment(hw, wid, true, n)
    if p_uk is None:
        return None

    # PF arms(exp166 engine, build_gram8 と bit 一致)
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

    # stiff arm(exp201 pn0.7, same seeds)
    pbs, lbs = pf_stiff.run_store_stiff(S, SEEDS, n_particles=N_PART, pn_mult=PN_STIFF)
    stiff = eng.combine(pbs, lbs, SCALE)

    # selector_decorr(selector の base を decorr blend に置換)
    scs = {s: eng.combine(pbs, lbs, s) for s in SEL_SCALES}
    stiff_s = scs[key] if key in scs else scs[5.0]
    base_dc_s = (1.0 - DECORR_R) * base_s + DECORR_R * stiff_s
    selector_decorr = (1 - hold_w) * ((1 - beam_w) * base_dc_s + beam_w * beam) + hold_w * pers

    # ---- winner gate: dis(decorr, combined) at scale5(deploy と同一) ----
    p_decorr5 = (1.0 - DECORR_R) * base + DECORR_R * stiff       # 0.65*base + 0.35*stiff at SCALE=5
    dis_dc = float(np.sqrt(np.mean((p_decorr5 - combined) ** 2)))
    dis_bc = float(np.sqrt(np.mean((base - combined) ** 2)))     # 参考(Blend C gate)
    z = (dis_dc - GATE_MU) / GATE_SD
    g_r = min(max(RESCUE_ALPHA * (z - GATE_TAU), 0.0), 1.0)
    winner = (1.0 - g_r) * selector_decorr + g_r * p_uk

    absd = dict(base=base, combined=combined, beam=beam, selector=selector,
                uk=p_uk, stiff=stiff, selector_decorr=selector_decorr, winner211=winner)
    # save delta = pred - pers(arms178 と同形式), float64(bit-parity 用)
    out = {a: (absd[a].astype(np.float64) - pers) for a in ARMS_SAVE}
    out['n'] = np.int64(n)
    out['g_r'] = np.float64(g_r)
    out['dis_dc'] = np.float64(dis_dc)
    out['dis_bc'] = np.float64(dis_bc)
    out['uk_align'] = np.float64(amax)
    return wid, out


def _worker(wid):
    outp = os.path.join(OUTDIR, f'{wid}.npz')
    if os.path.exists(outp) and os.path.getsize(outp) > 0:
        return (wid, 'skip')
    try:
        r = process_well(wid)
    except Exception as e:
        return (wid, f'ERR {e!r}')
    if r is None:
        return (wid, 'none')
    _, out = r
    np.savez(outp, **out)
    return (wid, 'ok')


def run(limit=0, workers=1):
    os.makedirs(OUTDIR, exist_ok=True)
    wells = bg.list_train_wells()
    if limit:
        wells = wells[:limit]
    todo = [w for w in wells if not (os.path.exists(os.path.join(OUTDIR, f'{w}.npz'))
                                     and os.path.getsize(os.path.join(OUTDIR, f'{w}.npz')) > 0)]
    print(f'total wells={len(wells)}  todo={len(todo)}  workers={workers}', flush=True)
    t0 = time.time(); done = 0
    if workers <= 1:
        for w in todo:
            wid, st = _worker(w); done += 1
            if st.startswith('ERR'):
                sys.stderr.write(f'[err] {wid}: {st}\n'); sys.stderr.flush()
            if done % 20 == 0:
                el = time.time() - t0
                print(f'{done}/{len(todo)} ({el:.0f}s, {el/done:.2f}s/well)', flush=True)
    else:
        import multiprocessing as mp
        ctx = mp.get_context('fork')
        with ctx.Pool(workers) as pool:
            for wid, st in pool.imap_unordered(_worker, todo, chunksize=1):
                done += 1
                if st.startswith('ERR'):
                    sys.stderr.write(f'[err] {wid}: {st}\n'); sys.stderr.flush()
                if done % 20 == 0:
                    el = time.time() - t0
                    print(f'{done}/{len(todo)} ({el:.0f}s, {el/done:.2f}s/well)', flush=True)
    print(f'run done: {done} wells in {time.time()-t0:.0f}s', flush=True)


def assemble():
    """per-well npz を exp034 canonical 順(arms178 と同一 well 配列)に組み立てて 1 npz へ。"""
    A = np.load(os.path.join(ROOT, 'EXP', 'exp178', 'arms178.npz'), allow_pickle=True)
    well = A['well'].astype(str)
    N = len(well)
    # per-well contiguous slices(arms178 = exp034 order)
    sl = {}; i = 0
    while i < N:
        w = well[i]; j = i
        while j < N and well[j] == w:
            j += 1
        sl[w] = (i, j); i = j

    arms = {a: np.full(N, np.nan, np.float64) for a in ARMS_SAVE}
    W = len(sl)
    wid_arr = np.empty(W, dtype='<U8'); n_arr = np.zeros(W, np.int64)
    gr_arr = np.zeros(W); disdc_arr = np.zeros(W); disbc_arr = np.zeros(W); ukal_arr = np.zeros(W)
    miss = []
    for k, (w, (a, b)) in enumerate(sl.items()):
        p = os.path.join(OUTDIR, f'{w}.npz')
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            miss.append(w); continue
        z = np.load(p)
        if int(z['n']) != (b - a):
            raise RuntimeError(f'{w} n mismatch npz={int(z["n"])} slice={b-a}')
        for arm in ARMS_SAVE:
            arms[arm][a:b] = z[arm]
        wid_arr[k] = w; n_arr[k] = int(z['n'])
        gr_arr[k] = float(z['g_r']); disdc_arr[k] = float(z['dis_dc'])
        disbc_arr[k] = float(z['dis_bc']); ukal_arr[k] = float(z['uk_align'])
    if miss:
        raise RuntimeError(f'missing {len(miss)} wells: {miss[:8]}')
    for arm in ARMS_SAVE:
        assert np.isfinite(arms[arm]).all(), f'{arm} has NaN'
    outp = os.path.join(HERE, 'oof_pf_arms.npz')
    np.savez(outp, well=well, target=A['target'].astype(np.float64),
             wid=wid_arr, n=n_arr, g_r=gr_arr, dis_dc=disdc_arr, dis_bc=disbc_arr,
             uk_align=ukal_arr, **{a: arms[a] for a in ARMS_SAVE})
    tgt = A['target'].astype(np.float64)
    print(f'\n=== assembled {outp} ({N} pts, {W} wells, max uk_align={ukal_arr.max():.2e}) ===')
    print(f'  n_fire(g_r>0) = {(gr_arr>0).sum()}   (expect winner ~62)')
    for arm in ARMS_SAVE:
        r = arms[arm].astype(np.float64) - tgt
        print(f'  {arm:>16} pooled = {np.sqrt(np.mean(r**2)):.4f}')
    print('  expect: base 10.7248 / combined 10.5195 / beam 15.6972 / selector 10.1683 / '
          'uk 10.6217 / stiff 11.0844 / selector_decorr 10.0835 / winner211 ~9.571')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--assemble', action='store_true')
    args = ap.parse_args()
    if args.assemble:
        assemble()
    else:
        run(limit=args.limit, workers=args.workers)


if __name__ == '__main__':
    main()
