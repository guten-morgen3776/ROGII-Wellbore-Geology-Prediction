"""exp139 Phase1 — 劣化oracle感度(773フル honest)。

Phase0 で判明: clean SDF場では PF も argmin も真値(表現フロア0.17ft)。よって融合の価値は
**ノイズ/多義な emission に対する PF の頑健性が argmin を上回るか**に尽きる。これを2系統で測る:

 (i) 平滑バイアス(単峰): center=true+smooth_noise(std)。CNN の滑らかな層変位誤差の代理。
     argmin=center => RMSE≈std。PF も center を追従 => PF≈argmin と予想(=この regime では融合無益)。
 (ii) 多峰デコイ: 真の山 + 競合デコイ(~25ft, frac の step で優勢)。CNN の GR多義の代理。
     argmin は枝が飛ぶ(大誤差)。PF は運動事前で枝を整合 => PF<<argmin なら融合に headroom。

各 well で per-noise を決定論シードで固定(再開可能&公平)。reference に oracle_exact(上限)。
chunked/resumable(exp135 方式)。サニティ: persist pooled=15.9099。

実行:
  smoke : python phase1_degraded.py smoke           # 8well 単発
  本番  : CHUNK=k NCHUNK=6 python phase1_degraded.py # k=0..5 を並列(背景)
  集計  : python phase1_degraded.py --combine
"""
import os, sys, glob, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf_sdf_core as core

BASE = core.BASE
WELLS = sorted(os.path.basename(f).split('__')[0]
               for f in glob.glob(os.path.join(BASE, '*__horizontal_well.csv')))

# --- 劣化パラメータ ---
SM_STDS = [4, 8, 12, 15, 20]      # 平滑バイアス argmin カーブ
SM_PF_STD = 15                    # PF を回す平滑バイアス水準(実CNN ~15ft の代理)
MM_FRACS = [0.1, 0.2, 0.3, 0.4]   # 多峰 argmin カーブ(デコイ優勢割合)
MM_PF_FRAC = 0.3                  # PF を回す多峰水準
D0, Lc, KLOG = 25.0, 40.0, 3.0
SIG_ORA, SIG_SM, SIG_MM = 3.0, 5.0, 6.0
ORA_SEEDS = int(os.environ.get('ORA_SEEDS', 16))
SM_SEEDS = int(os.environ.get('SM_SEEDS', 24))
MM_SEEDS = int(os.environ.get('MM_SEEDS', 32))

COLS = (['wid', 'n', 'persist_sse', 'ora_pf_sse', 'ora_argmin_sse',
         'sm15_pf_sse', 'mm_pf_sse']
        + [f'sm_argmin_sse_{s}' for s in SM_STDS]
        + [f'mm_argmin_sse_{int(f*100):02d}' for f in MM_FRACS])


def _sse(pred, true):
    return float(np.sum((pred - true) ** 2))


def process_well(wid):
    feat = core.load_features(wid)
    if feat is None:
        return None
    args = feat['args']; true = feat['true']; n = feat['n']
    out = dict(wid=wid, n=n)
    out['persist_sse'] = _sse(np.full(n, feat['last_tvt']), true)

    # --- oracle exact(上限) ---
    emi = core.OracleExactEmission(true)
    out['ora_argmin_sse'] = _sse(emi.argmin_decode(), true)
    out['ora_pf_sse'] = _sse(core.run_ens(args, emission=emi, alpha=1.0,
                                          sigma_sdf=SIG_ORA, n_seeds=ORA_SEEDS), true)

    # --- 平滑バイアス: argmin カーブ + PF@std15 ---
    for s in SM_STDS:
        em = core.make_smooth_bias_emission(true, s, Lc, wid)
        out[f'sm_argmin_sse_{s}'] = _sse(em.argmin_decode(), true)
        if s == SM_PF_STD:
            out['sm15_pf_sse'] = _sse(core.run_ens(args, emission=em, alpha=1.0,
                                                   sigma_sdf=SIG_SM, n_seeds=SM_SEEDS), true)

    # --- 多峰デコイ: argmin カーブ + PF@frac0.3 ---
    for f in MM_FRACS:
        em = core.make_multimodal_emission(true, D0, f, Lc, KLOG, wid)
        out[f'mm_argmin_sse_{int(f*100):02d}'] = _sse(em.argmin_decode(), true)
        if abs(f - MM_PF_FRAC) < 1e-9:
            out['mm_pf_sse'] = _sse(core.run_ens(args, emission=em, alpha=1.0,
                                                 sigma_sdf=SIG_MM, n_seeds=MM_SEEDS), true)
    return out


def run_chunk():
    chunk = int(os.environ.get('CHUNK', 0)); nch = int(os.environ.get('NCHUNK', 1))
    mine = WELLS[chunk::nch]
    part = os.path.join(HERE, f'pw_part{chunk}.csv'); done = set()
    if os.path.exists(part):
        import pandas as pd
        try: done = set(pd.read_csv(part).wid.unique())
        except Exception: pass
    new = not os.path.exists(part) or os.path.getsize(part) == 0
    f = open(part, 'a')
    if new: f.write(','.join(COLS) + '\n')
    t0 = time.time(); cnt = 0
    for wid in mine:
        if wid in done: continue
        r = process_well(wid)
        if r and r.get('n', 0) > 0:
            f.write(','.join(str(r.get(c, '')) for c in COLS) + '\n')
            f.flush(); os.fsync(f.fileno())
        cnt += 1
        if cnt % 5 == 0:
            sys.stderr.write(f'[c{chunk}] {cnt}/{len(mine)-len(done)} {time.time()-t0:.0f}s\n')
            sys.stderr.flush()
    f.close(); sys.stderr.write(f'[c{chunk}] DONE {cnt} {time.time()-t0:.0f}s\n')


def smoke():
    print('=== smoke (8 wells) ===')
    rows = [process_well(w) for w in WELLS[:8]]
    rows = [r for r in rows if r]
    import pandas as pd
    df = pd.DataFrame(rows)
    N = df.n.sum()
    def pooled(c): return float(np.sqrt(df[c].sum() / N))
    print(f'persist        {pooled("persist_sse"):.3f}')
    print(f'oracle  PF/arg {pooled("ora_pf_sse"):.3f} / {pooled("ora_argmin_sse"):.3f}')
    print(f'smoothBias15 PF/arg {pooled("sm15_pf_sse"):.3f} / {pooled("sm_argmin_sse_15"):.3f}')
    print(f'multimodal30 PF/arg {pooled("mm_pf_sse"):.3f} / {pooled("mm_argmin_sse_30"):.3f}')


def combine():
    import pandas as pd
    parts = sorted(glob.glob(os.path.join(HERE, 'pw_part*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates('wid')
    df.to_csv(os.path.join(HERE, 'phase1_per_well.csv'), index=False)
    N = df.n.sum()
    def pooled(c): return float(np.sqrt(df[c].sum() / N))
    def permed(c): return float(np.median(np.sqrt(df[c] / df.n)))
    def tail_share(c, q):  # worst-q SSE share
        r = (df[c] / df.n).values; k = int(np.ceil(len(df) * q))
        idx = np.argsort(r)[::-1][:k]
        return float(df[c].values[idx].sum() / df[c].sum())
    print(f'=== exp139 Phase1 degraded-oracle | {len(df)} wells ===')
    print(f'[sanity] persist pooled = {pooled("persist_sse"):.4f}  (expect 15.9099)')
    print()
    print('--- pooled RMSE (ft):  PF-decode  vs  argmin-decode ---')
    print(f'oracle_exact      {pooled("ora_pf_sse"):7.3f}   {pooled("ora_argmin_sse"):7.3f}   (上限/表現フロア)')
    print(f'smoothBias std15  {pooled("sm15_pf_sse"):7.3f}   {pooled("sm_argmin_sse_15"):7.3f}   '
          f'Δ(PF-arg)={pooled("sm15_pf_sse")-pooled("sm_argmin_sse_15"):+.3f}')
    print(f'multimodal f0.3   {pooled("mm_pf_sse"):7.3f}   {pooled("mm_argmin_sse_30"):7.3f}   '
          f'Δ(PF-arg)={pooled("mm_pf_sse")-pooled("mm_argmin_sse_30"):+.3f}')
    print()
    print('--- argmin-decode pooled カーブ ---')
    print('  smoothBias std :', {s: round(pooled(f"sm_argmin_sse_{s}"), 2) for s in SM_STDS})
    print('  multimodal frac:', {f: round(pooled(f"mm_argmin_sse_{int(f*100):02d}"), 2) for f in MM_FRACS})
    print()
    print('--- per-well median RMSE / thin-tail(worst5%,20% SSE share) ---')
    for name, c in [('persist', 'persist_sse'), ('sm15_PF', 'sm15_pf_sse'),
                    ('mm_PF', 'mm_pf_sse'), ('mm_argmin', 'mm_argmin_sse_30')]:
        print(f'  {name:10s} median {permed(c):6.3f}  tail5%={tail_share(c,0.05):.2f} tail20%={tail_share(c,0.20):.2f}')


if __name__ == '__main__':
    if '--combine' in sys.argv: combine()
    elif 'smoke' in sys.argv: smoke()
    else: run_chunk()
