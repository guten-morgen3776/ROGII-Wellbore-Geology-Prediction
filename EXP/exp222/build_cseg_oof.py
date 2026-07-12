"""
exp222 — cseg(exp212 C_segment_pf, scale5)の per-point honest OOF を生成する。

exp219 winner(anchor=0.65·selector_decorr+0.35·cseg, gate dis(decorr,combined), UK 救済)を
exp213 型の per-point ブレンド枠(exp178 Gram + exp094 projection)に「pf アーム」として差し込むには
winner の per-point OOF が要る。exp213 の oof_pf_arms.npz は既に per-point の
{selector_decorr, uk, winner211, g_r(gate)} を持つ(fixed-μσ deploy 版)ので、
**足りないのは cseg(arm8) の per-point だけ**。ここでそれを生成する。

    exp219_winner_pp = (1-g)·(0.65·selector_decorr_pp + 0.35·cseg_pp) + g·uk_pp     (delta 空間で恒等)

エンジン忠実性: exp219 seg_engine(= exp212 seg_pf njit カーネル verbatim)を同一 seed
(SeedSequence12345)/500 粒子/scale5 で呼ぶ → cseg standalone pooled が exp212 の 10.68195 を
EXACT 再現するのを assemble 時に検算(per_well10.csv の g_8_8 と bit 一致想定)。

保存 delta = cseg_pred - last_tvt(arms178 / oof_pf_arms と同形式)。

  EXP/exp008/.venv/bin/python EXP/exp222/build_cseg_oof.py --limit 3      # smoke
  EXP/exp008/.venv/bin/python EXP/exp222/build_cseg_oof.py --workers 8    # full 773
  EXP/exp008/.venv/bin/python EXP/exp222/build_cseg_oof.py --assemble     # → oof_cseg.npz(exp034順)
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
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp169'))   # build_gram6(prep_well/_SLICE/_TGT/SEEDS...)
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp219'))   # seg_engine(exp212 seg_pf verbatim)

import build_gram6 as bg      # prep_well / _SLICE / _TGT / list_train_wells / N_PART / SCALE / SEEDS
import seg_engine as se       # exp212 seg_pf verbatim(scale5 mean == C_segment_pf canonical)

prep_well = bg.prep_well
N_PART = bg.N_PART            # 500
SCALE = bg.SCALE              # 5.0
SEG_SEEDS = se.default_seeds(len(bg.SEEDS))   # SeedSequence(12345).generate_state(128)
assert np.array_equal(SEG_SEEDS, bg.SEEDS), 'seg seeds must equal PF SEEDS (SeedSequence 12345)'

OUTDIR = os.path.join(HERE, 'cseg_arms')


def process_well(wid):
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    true = S["true"].astype(np.float64)
    n = len(true)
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

    # cseg arm(exp212 C_segment_pf, 128 seeds, 500 particles, scale5 mean == canonical)
    pcs, lcs = se.run_store_seg(S, SEG_SEEDS, n_particles=N_PART)
    cseg = se.combine(pcs, lcs, SCALE)

    out = {'cseg': (cseg.astype(np.float64) - pers), 'n': np.int64(n), 'uk_align': np.float64(amax)}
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
    # warm up numba(seg_pf njit compile)in parent before fork
    if todo:
        _worker(todo[0])
        todo = [w for w in todo if not (os.path.exists(os.path.join(OUTDIR, f'{w}.npz'))
                                        and os.path.getsize(os.path.join(OUTDIR, f'{w}.npz')) > 0)]
    t0 = time.time(); done = 0
    if workers <= 1:
        for w in todo:
            wid, st = _worker(w); done += 1
            if st.startswith('ERR'):
                sys.stderr.write(f'[err] {wid}: {st}\n'); sys.stderr.flush()
            if done % 20 == 0:
                el = time.time() - t0
                print(f'{done}/{len(todo)} ({el:.0f}s, {el/max(done,1):.2f}s/well)', flush=True)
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
                    print(f'{done}/{len(todo)} ({el:.0f}s, {el/max(done,1):.2f}s/well)', flush=True)
    print(f'run done: {done} wells in {time.time()-t0:.0f}s', flush=True)


def assemble():
    """per-well cseg npz を exp034 canonical 順(arms178 と同一 well 配列)へ組み立て、oof_pf_arms と整合検算。"""
    A = np.load(os.path.join(ROOT, 'EXP', 'exp178', 'arms178.npz'), allow_pickle=True)
    well = A['well'].astype(str)
    target = A['target'].astype(np.float64)
    N = len(well)
    sl = {}; i = 0
    while i < N:
        w = well[i]; j = i
        while j < N and well[j] == w:
            j += 1
        sl[w] = (i, j); i = j

    cseg = np.full(N, np.nan, np.float64)
    miss = []
    for w, (a, b) in sl.items():
        p = os.path.join(OUTDIR, f'{w}.npz')
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            miss.append(w); continue
        z = np.load(p)
        if int(z['n']) != (b - a):
            raise RuntimeError(f'{w} n mismatch npz={int(z["n"])} slice={b-a}')
        cseg[a:b] = z['cseg']
    if miss:
        raise RuntimeError(f'missing {len(miss)} wells: {miss[:8]}')
    assert np.isfinite(cseg).all(), 'cseg has NaN'

    outp = os.path.join(HERE, 'oof_cseg.npz')
    np.savez(outp, well=well, target=target, cseg=cseg)
    r = cseg - target
    print(f'\n=== assembled {outp} ({N} pts, {len(sl)} wells) ===')
    print(f'  cseg pooled = {np.sqrt(np.mean(r**2)):.4f}   (expect 10.6820 = exp212/exp219 arm8)')

    # ---- exp219 winner reconstruction check (fixed-μσ deploy gate from exp213 oof_pf_arms) ----
    zpf = np.load(os.path.join(ROOT, 'EXP', 'exp213', 'oof_pf_arms.npz'), allow_pickle=True)
    assert np.array_equal(zpf['well'].astype(str), well)
    sel_dc = zpf['selector_decorr'].astype(np.float64)
    uk = zpf['uk'].astype(np.float64)
    win211 = zpf['winner211'].astype(np.float64)
    # per-well gate g_r broadcast to per-point
    widv = zpf['wid'].astype(str); gr = zpf['g_r'].astype(np.float64)
    gmap = {w: g for w, g in zip(widv, gr)}
    gpp = np.array([gmap[w] for w in well])
    anchor = 0.65 * sel_dc + 0.35 * cseg
    winner219 = (1.0 - gpp) * anchor + gpp * uk
    rr = winner219 - target
    print(f'  exp219 winner(fixed-μσ) pooled = {np.sqrt(np.mean(rr**2)):.4f}   '
          f'(exp219 per-fold 9.3519; fixed-μσ ~9.36 の想定)')
    print(f'  (sanity) winner211(fixed-μσ) pooled = {np.sqrt(np.mean((win211-target)**2)):.4f}  (exp213 doc 9.5789)')
    print(f'  n_fire(g_r>0) = {(gr>0).sum()}')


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
