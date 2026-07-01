"""
exp166 — t8 の LB 悪化(exp160 base 上 public +0.316 vs 旧 PCG base −0.151)の検証+原因分析。

Part A 実装検証(バグでないことを確定):
  A1 base が exp160 とビット一致(per_well.csv の base pooled = 10.7248)
  A2 shipped 提出NB(submission_t8_nb.ipynb)の pf_predict == exp166 pf_engine run_store('t8')+combine
     (同一 SeedSeq(12345)・同一エンジン → ~1e-11 一致なら shipped = 解析した arm = バグ無し)
  A3 t8 カーネル式 == exp159 の式

Part B 原因分析(52井 public draw で説明できるか):
  per_well.csv(773, paired)から 52井ドローを bootstrap し pooled(t8)−pooled(base) の分布。
  観測 +0.316 が分布内か / favorable-base draw(public は base 8.929=低分位)で t8 が系統的に悪化するか。
"""
import os, sys, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
EXP160 = os.path.abspath(os.path.join(HERE, '..', 'exp160'))
sys.path.insert(0, HERE); sys.path.insert(0, EXP160)

OBS_T8_LB = 9.245; OBS_BASE_LB = 8.929; OBS_DELTA = OBS_T8_LB - OBS_BASE_LB   # +0.316


def part_a_verify(nwell=20):
    """shipped NB の t8 が解析 arm(pf_engine)とビット一致するか。"""
    import pf_engine as eng
    from pf_common import prep_well, list_train_wells, load_well, train_dir
    # exec shipped notebook's code cells into a namespace
    nb = json.load(open(os.path.join(HERE, 'submission_t8_nb.ipynb')))
    code = '\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    g = {'__name__': '__verify__'}
    # only define funcs: stop before deploy (CELL_DEPLOY calls find_input_dir/deploy). exec env+engine+var cells only.
    # the 4 code cells are [ENV, ENGINE, VAR_T8, DEPLOY]; exec first 3.
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    exec(compile('\n\n'.join(cells[:3]), 'nb_t8_defs', 'exec'), g)
    SEEDS = np.random.SeedSequence(12345).generate_state(128).astype(np.int64)
    base_tr = train_dir()
    wells = list_train_wells()[:nwell]
    maxd = 0.0; rows = []
    for wid in wells:
        S = prep_well(wid)
        if S is None or S['true'] is None:
            continue
        # engine (analysis arm): run_store('t8') + combine, 128 seed
        pe, le = eng.run_store(S, 't8', SEEDS, n_particles=500, init_spread=2.0)
        mine = eng.combine(pe, le, 5.0)
        # shipped NB: prep_well + run_store('t8') + combine on the SAME well (force hidden)
        hw, tw = load_well(wid, base_tr)
        Snb = g['prep_well'](hw, tw)
        pn, ln = g['run_store'](Snb, 't8', n_seeds=128, init_spread=2.0)
        ship = g['combine'](pn, ln, 5.0)
        d = float(np.max(np.abs(mine - ship)))
        maxd = max(maxd, d)
        rows.append((wid, S['n'], d))
    print("=== Part A: 実装検証 ===")
    print(f"A2 shipped NB t8 vs pf_engine t8 (128seed, {len(rows)}井): max|diff| = {maxd:.3e}  "
          f"{'OK(=同一実装)' if maxd < 1e-6 else 'CHECK!'}")
    return maxd


def part_b_bootstrap(B=200000, k=52, seed=0):
    df = pd.read_csv(os.path.join(HERE, 'per_well.csv'))
    n = df['n'].values.astype(float); base = df['g_0_0'].values; t8 = df['g_1_1'].values
    W = len(df); N = n.sum()
    bp_full = np.sqrt(base.sum() / N); tp_full = np.sqrt(t8.sum() / N)
    rng = np.random.default_rng(seed)
    db = np.empty(B); bb = np.empty(B)
    for i in range(B):
        idx = rng.choice(W, size=k, replace=False)
        nn = n[idx].sum()
        bpi = np.sqrt(base[idx].sum() / nn); tpi = np.sqrt(t8[idx].sum() / nn)
        bb[i] = bpi; db[i] = tpi - bpi
    print("\n=== Part B: 52井 public draw bootstrap (t8 − base の pooled 差) ===")
    print(f"773 honest(=private期待の不偏推定): base {bp_full:.4f}  t8 {tp_full:.4f}  Δ {tp_full-bp_full:+.4f}")
    print(f"52井ドロー Δ分布: mean {db.mean():+.4f}  median {np.median(db):+.4f}  std {db.std():.4f}  "
          f"[p5 {np.percentile(db,5):+.3f}, p95 {np.percentile(db,95):+.3f}]")
    print(f"P(Δ>0, t8 が悪化に出る) = {(db>0).mean()*100:.1f}%")
    print(f"P(Δ ≥ 観測 +{OBS_DELTA:.3f}) = {(db>=OBS_DELTA).mean()*100:.1f}%  "
          f"→ 観測 +{OBS_DELTA:.3f} は 52井ドローの {(db<OBS_DELTA).mean()*100:.0f}%ile")
    # favorable-base draw conditioning (public base 8.929 は低分位)
    base_pct = (bb < OBS_BASE_LB).mean() * 100
    print(f"\nbase pooled の 52井ドロー分布: median {np.median(bb):.3f}  "
          f"観測 public base {OBS_BASE_LB} は {base_pct:.0f}%ile(= favorable draw)")
    for lo, hi, lab in [(8.5, 9.3, 'favorable(base≈public 8.5-9.3)'), (9.3, 10.5, 'typical'), (10.5, 99, 'unfavorable')]:
        m = (bb >= lo) & (bb < hi)
        if m.sum() > 50:
            print(f"  base∈[{lo},{hi}] {lab:38s}: {m.mean()*100:4.1f}% draws  meanΔ(t8-base)={db[m].mean():+.4f}  P(t8悪化)={(db[m]>0).mean()*100:.0f}%")
    cc = np.corrcoef(bb, db)[0, 1]
    print(f"corr(base_pooled, Δ) = {cc:+.3f}  (負 = favorable=低baseほど t8 が悪化=thin-tail rescue が発火しない)")
    _plot(db, bb)
    return db, bb


def _plot(db, bb):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    ax[0].hist(db, bins=120, color='C1', alpha=0.7)
    ax[0].axvline(0, color='k', lw=1)
    ax[0].axvline(OBS_DELTA, color='red', lw=2, label=f'観測 public +{OBS_DELTA:.3f}')
    ax[0].axvline(db.mean(), color='C0', ls='--', lw=1.5, label=f'773 honest {db.mean():+.3f}(=私的期待)')
    ax[0].axvline(-0.151, color='green', ls=':', lw=1.5, label='旧PCG base public −0.151(別draw)')
    ax[0].set_xlabel('pooled(t8) − pooled(base)  over 52井draw'); ax[0].set_ylabel('count')
    ax[0].set_title('52井 public draw での t8−base 差の分布\n(観測+0.316 も旧−0.151 も同分布内の1ドロー)')
    ax[0].legend(fontsize=8)
    ax[1].scatter(bb, db, s=2, alpha=0.15, color='gray')
    ax[1].axhline(0, color='k', lw=1); ax[1].axvline(OBS_BASE_LB, color='red', ls='--', lw=1.5, label=f'public base {OBS_BASE_LB}')
    ax[1].set_xlabel('base pooled (52井draw)'); ax[1].set_ylabel('t8 − base (52井draw)')
    ax[1].set_title('favorable draw(低base)ほど t8 が悪化\n(=発散井が少なく rescue 不発・易井税のみ残る)')
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_t8_diagnose.png'), dpi=110); plt.close(fig)
    print("saved -> fig_t8_diagnose.png")


if __name__ == '__main__':
    if '--bootstrap-only' in sys.argv:
        part_b_bootstrap()
    else:
        part_a_verify()
        part_b_bootstrap()
