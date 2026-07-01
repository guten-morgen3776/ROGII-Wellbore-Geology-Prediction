"""
exp166 — 773 paired Δ(=pooled(t8)−pooled(base))が seed family でどれだけ動くか直接測定。

base + t8 を **384 seed**(SeedSequence(12345).generate_state(384))で 773 全井に走らせ、per-seed
予測を一時保持。事後に **3つの disjoint 128-seed ブロック**(seeds[0:128]/[128:256]/[256:384])
= **独立した3つの seed family** で 128-seed lik-加重アンサンブルを組み、各 family の
pooled(base)/pooled(t8)/Δ を出す。加えて 128-subset bootstrap で Δ 分布(誤差棒)も。

狙い: 128-seed の 773 Δ が seed family でどれだけ振れるか
 → 振れが小さければ「t8 効果 −0.092 は実体(=旧 base の −0.36 からの縮小は本物)」が確定し、
   LB の +0.316 は 52井 draw 分散(std 0.28)で説明される、と ①(実効果縮小)と②(52井分散)を切り分け。

memsafe streaming(per-well CSV, 再開可)。集計健全性は base pooled=10.7248(exp160)で検算。
  python seed_sensitivity.py            # full 773 (~2.3h)
  python seed_sensitivity.py --limit 8  # smoke
"""
import os, sys, time, csv
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
sys.path.insert(0, HERE); sys.path.insert(0, EXP160)
import pf_engine as eng
from pf_common import prep_well, list_train_wells

S_TOTAL = 384
N_PART = 500
SPREAD = 2.0
SCALE = 5.0
ENTROPY = 12345
N_BOOT = 40
SEEDS = np.random.SeedSequence(ENTROPY).generate_state(S_TOTAL).astype(np.int64)

# seed-subset configs: 3 disjoint 128-blocks (独立 family) + full384 + bootstrap 128-subsets
def build_cfgs():
    cfgs = [('full384', np.arange(S_TOTAL)),
            ('blk0', np.arange(0, 128)), ('blk1', np.arange(128, 256)), ('blk2', np.arange(256, 384))]
    rng = np.random.default_rng(ENTROPY ^ 0x5DEECE66)
    for r in range(N_BOOT):
        cfgs.append((f'boot{r}', rng.choice(S_TOTAL, size=128, replace=False)))
    return cfgs

CFGS = build_cfgs()
CFG_NAMES = [c[0] for c in CFGS]


def process_well(wid):
    S = prep_well(wid)
    if S is None or S['true'] is None:
        return None
    true = S['true'].astype(np.float64); nn = len(true)
    pb, lb = eng.run_store(S, 'base', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    pt, lt = eng.run_store(S, 't8', SEEDS, n_particles=N_PART, init_spread=SPREAD)
    rec = dict(wid=wid, n=nn, per_sse=float(np.sum((true - S['last_tvt']) ** 2)))
    for name, idx in CFGS:
        rb = true - eng.combine(pb[idx], lb[idx], SCALE)
        rt = true - eng.combine(pt[idx], lt[idx], SCALE)
        rec[f'b_{name}'] = float(rb @ rb)
        rec[f't_{name}'] = float(rt @ rt)
    return rec


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='seed_sens.csv'); args = ap.parse_args()
    wells = list_train_wells()
    if args.limit:
        wells = wells[:args.limit]
    part = os.path.join(HERE, args.out); done = set()
    if os.path.exists(part) and os.path.getsize(part) > 0:
        try:
            done = set(pd.read_csv(part).wid.astype(str))
        except Exception:
            pass
    cols = ['wid', 'n', 'per_sse'] + [f'b_{c}' for c in CFG_NAMES] + [f't_{c}' for c in CFG_NAMES]
    new = not os.path.exists(part) or os.path.getsize(part) == 0
    f = open(part, 'a', newline=''); wr = csv.writer(f)
    if new:
        wr.writerow(cols)
    t0 = time.time(); cnt = 0
    for wid in wells:
        if wid in done:
            continue
        try:
            r = process_well(wid)
        except Exception as e:
            sys.stderr.write(f'[err] {wid}: {e!r}\n'); continue
        if r is None:
            continue
        wr.writerow([r['wid'], r['n'], f"{r['per_sse']:.8e}"] +
                    [f"{r['b_'+c]:.8e}" for c in CFG_NAMES] + [f"{r['t_'+c]:.8e}" for c in CFG_NAMES])
        f.flush(); os.fsync(f.fileno()); cnt += 1
        if cnt % 25 == 0:
            sys.stderr.write(f'{cnt} done {time.time()-t0:.0f}s ({(time.time()-t0)/cnt:.2f}s/well)\n'); sys.stderr.flush()
    f.close()
    summarize(part)


def summarize(part):
    df = pd.read_csv(part); N = df['n'].sum()
    pooled = lambda col: float(np.sqrt(df[col].sum() / N))
    per_pooled = float(np.sqrt(df['per_sse'].sum() / N))
    print(f"\n=== exp166 seed-sensitivity | {len(df)} wells | {S_TOTAL} seeds | persist={per_pooled:.4f}(expect15.9099) ===")
    print(f"{'config':9s} {'base':>9s} {'t8':>9s} {'Δ(t8-base)':>11s}")
    deltas = {}
    for c in CFG_NAMES:
        b = pooled(f'b_{c}'); t = pooled(f't_{c}'); deltas[c] = t - b
        if c in ('full384', 'blk0', 'blk1', 'blk2'):
            print(f"{c:9s} {b:9.4f} {t:9.4f} {t-b:+11.4f}")
    blk = np.array([deltas['blk0'], deltas['blk1'], deltas['blk2']])
    boot = np.array([deltas[f'boot{r}'] for r in range(N_BOOT)])
    print(f"\n--- 128-seed 773 paired Δ の seed family 感度 ---")
    print(f"3 disjoint 128-blocks(独立family) Δ = {blk[0]:+.4f}, {blk[1]:+.4f}, {blk[2]:+.4f}")
    print(f"   mean {blk.mean():+.4f}  std {blk.std(ddof=1):.4f}  range {blk.max()-blk.min():.4f}")
    print(f"bootstrap 128-subset(n={N_BOOT}, 相関で過小): mean {boot.mean():+.4f}  std {boot.std():.4f}  "
          f"[min {boot.min():+.3f}, max {boot.max():+.3f}]")
    print(f"full-384 Δ(最安定・真効果推定) = {deltas['full384']:+.4f}")
    print(f"\n読み: Δ の seed 振れ(std)が小さく全 family で負(=t8 良)なら、−0.09 の真効果は実体。")
    _plot(blk, boot, deltas['full384'])


def _plot(blk, boot, full):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    try:
        import japanize_matplotlib  # noqa
    except Exception:
        pass
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(boot, bins=20, color='C1', alpha=0.55, label=f'bootstrap 128-subset (std {boot.std():.3f})')
    for i, d in enumerate(blk):
        ax.axvline(d, color='C0', lw=2, ls='-', label='disjoint 128-block(独立family)' if i == 0 else None)
    ax.axvline(full, color='red', lw=2, ls='--', label=f'full-384 Δ {full:+.3f}')
    ax.axvline(0, color='k', lw=1)
    ax.axvline(-0.151, color='green', ls=':', lw=1.5, label='旧PCG base 52井public −0.151')
    ax.axvline(0.316, color='purple', ls=':', lw=1.5, label='exp160 base 52井public +0.316')
    ax.set_xlabel('773 paired Δ = pooled(t8) − pooled(base)')
    ax.set_ylabel('count'); ax.set_title('773 paired Δ の seed family 感度\n(773 Δ は seed で小振れ=真効果は実体。52井 public(緑/紫)の振れは桁違いに大)')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_seed_sensitivity.png'), dpi=110); plt.close(fig)
    print('saved -> fig_seed_sensitivity.png')


if __name__ == '__main__':
    main()
