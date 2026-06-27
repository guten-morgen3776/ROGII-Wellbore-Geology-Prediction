"""exp139 Phase2a-PF — 実CNN-SDF(exp063 leak-free decode)を PF emission にして測定。
相関ベース判定(タイプ(ii))を pooled RMSE の測定値に変換する。

configs(全773 honest, chunked):
  persist          : 横引き(sanity ~15.91)
  gr (alpha=0)     : deployed PF=型井GR emission(sanity ~11.08)
  cnn_s8/s15(a=1)  : emission=CNN decode中心(sigma 8/15) → PFが慣性で(iii)over-active を直すか
  mix05 (a=0.5)    : 型井GR + CNN decode soft prior → CNNが deployed を改善するか(=直交性)
CNN decode は exp063 OOF を eval 行へ整列(欠損は persist へフォールバック)。
"""
import os, sys, glob, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pf_sdf_core as core
BASE = core.BASE
_oof = pd.read_csv(os.path.join(HERE, 'cnn_oof_exp063.csv'))
OOF = {w: dict(zip(g.row_idx.values, g.tvt_pred.values)) for w, g in _oof.groupby('well')}
WELLS = sorted(OOF.keys())
N_SEEDS = int(os.environ.get('NSEEDS', 32))
COLS = ['wid', 'n', 'persist_sse', 'gr_sse', 'cnn_s8_sse', 'cnn_s15_sse', 'mix05_sse', 'cov']


def _sse(p, t): return float(np.sum((p - t) ** 2))


def process_well(wid):
    feat = core.load_features(wid)
    if feat is None: return None
    args = feat['args']; true = feat['true']; n = feat['n']
    idx = feat['ev_index']; last = feat['last_tvt']
    m = OOF.get(wid, {})
    cnn = np.array([m.get(int(i), np.nan) for i in idx])
    cov = float(np.mean(np.isfinite(cnn)))
    cnn = np.where(np.isfinite(cnn), cnn, last)  # 欠損は persist
    emi = core.OracleExactEmission(cnn)          # emission center = CNN decode
    out = dict(wid=wid, n=n, cov=round(cov, 3))
    out['persist_sse'] = _sse(np.full(n, last), true)
    out['gr_sse'] = _sse(core.run_ens(args, emission=None, alpha=0.0, n_seeds=N_SEEDS), true)
    out['cnn_s8_sse'] = _sse(core.run_ens(args, emission=emi, alpha=1.0, sigma_sdf=8.0, n_seeds=N_SEEDS), true)
    out['cnn_s15_sse'] = _sse(core.run_ens(args, emission=emi, alpha=1.0, sigma_sdf=15.0, n_seeds=N_SEEDS), true)
    out['mix05_sse'] = _sse(core.run_ens(args, emission=emi, alpha=0.5, sigma_sdf=8.0, n_seeds=N_SEEDS), true)
    return out


def run_chunk():
    chunk = int(os.environ.get('CHUNK', 0)); nch = int(os.environ.get('NCHUNK', 1))
    mine = WELLS[chunk::nch]
    part = os.path.join(HERE, f'p2_part{chunk}.csv'); done = set()
    if os.path.exists(part):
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
            f.write(','.join(str(r.get(c, '')) for c in COLS) + '\n'); f.flush(); os.fsync(f.fileno())
        cnt += 1
        if cnt % 5 == 0:
            sys.stderr.write(f'[c{chunk}] {cnt}/{len(mine)-len(done)} {time.time()-t0:.0f}s\n'); sys.stderr.flush()
    f.close(); sys.stderr.write(f'[c{chunk}] DONE {cnt} {time.time()-t0:.0f}s\n')


def combine():
    parts = sorted(glob.glob(os.path.join(HERE, 'p2_part*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates('wid')
    df.to_csv(os.path.join(HERE, 'phase2a_pf_per_well.csv'), index=False)
    N = df.n.sum()
    def po(c): return float(np.sqrt(df[c].sum() / N))
    def me(c): return float(np.median(np.sqrt(df[c] / df.n)))
    print(f'=== exp139 Phase2a-PF | {len(df)} wells | {N_SEEDS} seeds | mean cov={df["cov"].mean():.3f} ===')
    print(f'[sanity] persist {po("persist_sse"):.4f} (15.9099) | gr/deployed {po("gr_sse"):.4f} (~11.08)')
    print('--- pooled RMSE (ft) ---')
    for nm, c in [('persist', 'persist_sse'), ('deployed PF (GR)', 'gr_sse'),
                  ('PF on CNN decode s8', 'cnn_s8_sse'), ('PF on CNN decode s15', 'cnn_s15_sse'),
                  ('PF mix GR+CNN a0.5', 'mix05_sse')]:
        print(f'  {nm:24s} {po(c):7.3f}   (per-well median {me(c):.3f})')
    print(f'  CNN decode raw (exp063 OOF)   15.026')
    print('--- 判定 ---')
    print(f'  mix05 − deployed = {po("mix05_sse")-po("gr_sse"):+.3f} ft  (≤0で改善, >0でCNNは害)')


if __name__ == '__main__':
    if '--combine' in sys.argv: combine()
    elif 'smoke' in sys.argv:
        rows = [process_well(w) for w in WELLS[:6]]; df = pd.DataFrame([r for r in rows if r])
        N = df.n.sum()
        for c in COLS[2:-1]: print(c, round(float(np.sqrt(df[c].sum()/N)), 3))
    else: run_chunk()
