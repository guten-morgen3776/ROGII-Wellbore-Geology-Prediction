"""
exp163 selector 分解 ablation (full 773, honest CV)。
selector の利得が「scale 使い分け / hold(persistence混合) / beam 混合」のどれに由来するかを
clean に分解する。PF だけ exp160 高速版(spread3=3.0 に合わせた pf_engine_sel)に差し替え、
beam/selector/persistence は exp023(公開NB忠実移植)をそのまま再利用。

各 well で PF を 1 回(128 seed)走らせ、scale {3,5,8,12} は **事後 combine** で導出
(scale は seed統合温度なので 1 run で全 scale が出る)。変種:

  pers          : flat persistence (last_tvt)                      … 床
  scale8_global : PF scale=8 全井固定 (no routing/hold/beam)        … 素のPF基準
  scale12_global: PF scale=12 全井固定 (単一最良)
  beam_only     : beam ensemble のみ
  scale_only    : 井別 scale 選択のみ (beam_w=0, hold_w=0)
  hold_only     : scale=8 固定 + 井別 hold のみ (beam_w=0)
  no_beam       : 井別 scale + 井別 hold (beam_w=0)
  full          : 井別 scale + hold + beam (= selector 本体)

分解: routing=scale8-scale_only / hold=scale8-hold_only / routing+hold=scale8-no_beam / beam=no_beam-full

  python ablation.py            # full 773
  python ablation.py --limit 10 # smoke
"""
import os, sys, time, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
EXP023 = os.path.abspath(os.path.join(HERE, '..', 'exp023'))
sys.path.insert(0, HERE); sys.path.insert(0, EXP160); sys.path.insert(0, EXP023)

import pf_engine_sel as eng
from pf_common import prep_well, list_train_wells, load_well, train_dir
import exp023_cv as sel   # run_beam_ensemble, selector_well_code, parse_selector_variant, SELECTOR_*

_TRAIN = train_dir()

N_SEEDS = 128
N_PART = 500
SPREAD = 3.0
ENTROPY = 12345
SCALES = (3, 5, 8, 12)
VARIANTS = ['pers', 'scale8_global', 'scale12_global', 'beam_only',
            'scale_only', 'hold_only', 'no_beam', 'full']


def combine(preds, liks, scale):
    lk = liks - liks.max()
    w = np.exp(lk / float(scale)); w /= w.sum()
    return w @ preds


def ablate_well(wid):
    S = prep_well(wid)
    if S is None or S["true"] is None:
        return None
    hw, tw = load_well(wid, _TRAIN)
    preds, liks = eng.run_store(S, n_seeds=N_SEEDS, n_particles=N_PART,
                                init_spread=SPREAD, entropy=ENTROPY)
    sc = {s: combine(preds, liks, s) for s in SCALES}     # eval-zone per scale
    pf_mean = preds.mean(0)

    ev_mask = hw['TVT_input'].isna().values
    beam_ev = sel.run_beam_ensemble(hw, tw)[ev_mask]
    true = S["true"].astype(np.float64)
    n = len(true)
    pers = float(S["last_tvt"])
    persv = np.full(n, pers)

    code, variant, n_eval, z_span = sel.selector_well_code(hw)
    scale_v, beam_w, hold_w = sel.parse_selector_variant(variant)
    base = sc[int(round(scale_v))]

    preds_var = {
        'pers':           persv,
        'scale8_global':  sc[8],
        'scale12_global': sc[12],
        'beam_only':      beam_ev,
        'scale_only':     base,
        'hold_only':      (1 - hold_w) * sc[8] + hold_w * pers,
        'no_beam':        (1 - hold_w) * base + hold_w * pers,
        'full':           (1 - hold_w) * ((1 - beam_w) * base + beam_w * beam_ev) + hold_w * pers,
    }
    sse = {v: float(np.sum((true - p) ** 2)) for v, p in preds_var.items()}
    return dict(wid=wid, n=n, code=int(code), z_span=float(z_span), n_eval=float(n_eval),
                scale=float(scale_v), beam_w=float(beam_w), hold_w=float(hold_w), sse=sse)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]

    t0 = time.time()
    rows = []
    for i, wid in enumerate(wells):
        r = ablate_well(wid)
        if r:
            rows.append(r)
        if (i + 1) % 50 == 0:
            sys.stderr.write(f"{i+1}/{len(wells)} {time.time()-t0:.0f}s\n"); sys.stderr.flush()

    n = np.array([r["n"] for r in rows])
    npts = int(n.sum())
    pooled = {}
    for v in VARIANTS:
        ss = np.array([r["sse"][v] for r in rows])
        pooled[v] = float(np.sqrt(ss.sum() / npts))

    # persistence sanity from pers variant
    persist = pooled['pers']
    dt = time.time() - t0

    dec = {
        'routing_gain(scale8->scale_only)': round(pooled['scale8_global'] - pooled['scale_only'], 4),
        'hold_gain(scale8->hold_only)':     round(pooled['scale8_global'] - pooled['hold_only'], 4),
        'routing+hold(scale8->no_beam)':    round(pooled['scale8_global'] - pooled['no_beam'], 4),
        'beam_gain(no_beam->full)':         round(pooled['no_beam'] - pooled['full'], 4),
        'total_selector(scale8->full)':     round(pooled['scale8_global'] - pooled['full'], 4),
    }

    # save
    np.savez_compressed(os.path.join(HERE, "ablation_per_well.npz"),
                        wids=np.array([r["wid"] for r in rows]),
                        n=n, code=np.array([r["code"] for r in rows]),
                        z_span=np.array([r["z_span"] for r in rows]),
                        n_eval=np.array([r["n_eval"] for r in rows]),
                        **{f"sse_{v}": np.array([r["sse"][v] for r in rows]) for v in VARIANTS})
    summ = dict(wells=len(rows), npts=npts, n_seeds=N_SEEDS, n_particles=N_PART,
                spread=SPREAD, pooled=pooled, decomposition=dec, time_s=dt)
    with open(os.path.join(HERE, "ablation_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)

    print(f"\n=== exp163 selector ablation | wells={len(rows)} npts={npts} | "
          f"seeds={N_SEEDS} N={N_PART} spread={SPREAD} ===")
    print(f"{'variant':16s} {'pooled':>9}")
    for v in VARIANTS:
        print(f"{v:16s} {pooled[v]:9.4f}")
    print(f"\npersistence sanity: {persist:.4f}  (=15.9099 なら集計健全)")
    print("\n-- 分解 (正=改善ft) --")
    for k, val in dec.items():
        print(f"  {k:38s}: {val:+.4f}")
    print(f"\n(参考) exp023 published full selector = 10.3680 (64seed, PCG). 本 full は {pooled['full']:.4f} "
          f"(128seed, SeedSeq, spread3) → seed-draw/RNG型差の範囲で整合確認")
    print(f"time: {dt:.0f}s")


if __name__ == "__main__":
    main()
