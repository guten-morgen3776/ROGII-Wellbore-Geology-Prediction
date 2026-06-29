"""
exp159 — LIVE PF, 尤度(照合)を多角化した版の honest 773 CV。

mechanism screen(v2/v3)は「窓/多チャネルはレベル同定を鋭くしない」(漏れ無し上界NO-GO)を示した。
だが静的screenが測れない DYNAMICS(粒子発散の制御)効果は別。ここは LIVE PF で直接測る。
exp149 の baseline PF を BIT-EXACT 継承し、likelihood(=照合)だけを差し替える:

  baseline : exp149 と同一 (gaussian 1点)  -> sanity: pooled≈11.08, persist=15.9099
  t3/t5/t8 : Student-t emission  lk=(1+d^2/nu)^(-(nu+1)/2)  (滑らかな重テール=自信過剰な誤modeへの
             collapse を抑える, exp096/097が指摘した発散の唯一未検証kernel)
  multichan: 同一点で raw GR と 平滑GR(>32ft) の2ch  lk=exp(-0.5*(d_raw^2+d_sm^2)/2)
  window   : 直近Wステップの「粒子自身の軌跡」に沿った平均二乗残差(=プロファイル照合).
             mean を使い1点尤度とスケール一致(過剰計数しない). 多角化=照合点を増やす, の素直な実装。

per-well に sse / sumerr / persist_sse / n を保存 → pooled, between/within, thin-tail(dSSE) 全部後段で。
chunked / BLAS-pinned / 増分fsync (exp149流).  env: CHUNK NCHUNK NSEEDS NWELLS MOTIONS WIN
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import glob, sys, time
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))
N_SEEDS = int(os.environ.get('NSEEDS', '128'))
SCALE   = 5.0
WIN     = int(os.environ.get('WIN', '20'))
MOTIONS = os.environ.get('MOTIONS', 'baseline,t5,t3,multichan,window').split(',')
_VERSION = 'v1'

MOM = 0.998; VN = 0.002; PN = 0.005; RP = 0.1; RR = 0.001; RESAMP = 0.5


def run_pf(motion, md_v, z_v, gr_v, gr_sm, tw_tvt, tw_gr, tw_gr_sm, gs,
           last_tvt, last_Z, last_MD, ir, n_particles=500, seed=42):
    """exp149 baseline と完全一致(motion='baseline')。他は likelihood だけ差し替え。"""
    N = n_particles; rng = np.random.default_rng(seed)
    pos = last_tvt + last_Z + 2.0 * rng.standard_normal(N)
    rate = ir + 0.01 * rng.standard_normal(N); w = np.ones(N) / N
    lo_c, hi_c = tw_tvt[0] - 100, tw_tvt[-1] + 100
    n = len(md_v); res = np.empty(n); prev = last_MD; ll = 0.0
    nu = {'t3': 3.0, 't5': 5.0, 't8': 8.0}.get(motion, None)
    use_win = (motion == 'window')
    if use_win:
        pos_hist = np.tile(pos, (WIN, 1))                 # (WIN, N) recent particle pos (newest at idx -1)
        gr_hist = np.full(WIN, gr_v[0]); z_hist = np.full(WIN, z_v[0]); filled = 0
    for i in range(n):
        dm = max(md_v[i] - prev, 1.0)
        rate = MOM * rate + VN * rng.standard_normal(N)
        pos = pos + rate * dm + PN * rng.standard_normal(N)
        tvt_p = np.clip(pos - z_v[i], lo_c, hi_c); pos = tvt_p + z_v[i]
        eg = np.interp(tvt_p, tw_tvt, tw_gr)
        d = (gr_v[i] - eg) / gs
        if nu is not None:                                # Student-t emission
            lk = (1.0 + d * d / nu) ** (-(nu + 1.0) / 2.0)
        elif motion == 'multichan':                       # raw + smoothed(>32ft) channel at same point
            eg_sm = np.interp(tvt_p, tw_tvt, tw_gr_sm)
            d_sm = (gr_sm[i] - eg_sm) / gs
            lk = np.exp(-0.5 * (np.minimum(d * d, 600.) + np.minimum(d_sm * d_sm, 600.)) / 2.0)
        elif use_win:                                     # trailing-window profile match (mean over recent lags)
            acc = np.minimum(d * d, 600.); cnt = 1.0
            if filled > 0:
                lags = min(filled, WIN)
                for j in range(1, lags + 1):
                    tvt_l = pos_hist[-j] - z_hist[-j]
                    eg_l = np.interp(tvt_l, tw_tvt, tw_gr)
                    dl = (gr_hist[-j] - eg_l) / gs
                    acc = acc + np.minimum(dl * dl, 600.); cnt += 1.0
            lk = np.exp(-0.5 * acc / cnt)                 # MEAN over window -> scale ~ one point
        else:                                             # baseline gaussian (exp149 bit-exact)
            lk = np.exp(-0.5 * np.minimum(d * d, 600.))
        lk = np.maximum(lk, 1e-300)
        ll += np.log(max(float((w * lk).sum()), 1e-300))
        w = w * lk; ws = w.sum(); w = w / ws if ws > 0 else np.ones(N) / N
        if 1.0 / (w ** 2).sum() < RESAMP * N:
            cum = np.cumsum(w); u0 = rng.uniform(0, 1.0 / N)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(N) / N), 0, N - 1)
            pos = pos[idx] + RP * rng.standard_normal(N); rate = rate[idx] + RR * rng.standard_normal(N)
            w = np.ones(N) / N
            if use_win:
                pos_hist = pos_hist[:, idx]
        if use_win:                                       # push current into ring buffer
            pos_hist = np.roll(pos_hist, -1, axis=0); pos_hist[-1] = pos
            gr_hist = np.roll(gr_hist, -1); gr_hist[-1] = gr_v[i]
            z_hist = np.roll(z_hist, -1); z_hist[-1] = z_v[i]; filled += 1
        res[i] = float(np.dot(w, pos - z_v[i])); prev = md_v[i]
    return res, ll


def ens(motion, args, n_seeds=N_SEEDS, scale=SCALE):
    preds = []; liks = []
    for s in range(n_seeds):
        p, l = run_pf(motion, *args, seed=s); preds.append(p); liks.append(l)
    liks = np.array(liks); wts = np.exp((liks - liks.max()) / scale); wts /= wts.sum()
    return (wts[:, None] * np.stack(preds, 0)).sum(0)


def process_well(wid):
    try:
        hw = pd.read_csv(f'{BASE}/{wid}__horizontal_well.csv')
        tw = pd.read_csv(f'{BASE}/{wid}__typewell.csv').sort_values('TVT')
        tw_tvt = tw.TVT.values.astype(float); tw_gr = tw.GR.fillna(tw.GR.mean()).values.astype(float)
        kn = hw[hw.TVT_input.notna()]; ev = hw[hw.TVT_input.isna()]
        if len(ev) == 0 or len(kn) < 5:
            return None
        last = kn.iloc[-1]; last_tvt = float(last.TVT_input); last_Z = float(last.Z); last_MD = float(last.MD)
        tw_at_k = np.interp(kn.TVT_input.values, tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(kn.GR.fillna(0).values - tw_at_k), 10., 60.))
        tail = kn.tail(30); dt = np.diff(tail.TVT_input.values); dz = np.diff(tail.Z.values); dm = np.diff(tail.MD.values)
        m = dm > 0
        ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
        md_v = ev.MD.values.astype(float); z_v = ev.Z.values.astype(float)
        gr_v = hw.GR.interpolate(limit_direction='both').fillna(tw_gr.mean()).values.astype(float)[ev.index]
        dmd = np.median(np.diff(md_v)); dmd = dmd if dmd > 1e-3 else 1.0
        gr_sm = gaussian_filter1d(gr_v, max(32.0 / 2.0 / dmd, 1.0), mode='nearest')
        tw_gr_sm = gaussian_filter1d(tw_gr, max(32.0 / 2.0 / (np.median(np.diff(tw_tvt)) or 0.5), 1.0), mode='nearest')
        true = ev.TVT.values.astype(float); n = len(true)
        args = (md_v, z_v, gr_v, gr_sm, tw_tvt, tw_gr, tw_gr_sm, gs, last_tvt, last_Z, last_MD, ir)
        rec = dict(wid=wid, n=n, persist_sse=float(np.sum((true - last_tvt) ** 2)), gs=gs)
        for mo in MOTIONS:
            pred = ens(mo, args)
            err = true - pred
            rec[f'sse_{mo}'] = float(np.sum(err ** 2)); rec[f'sumerr_{mo}'] = float(np.sum(err))
        return rec
    except Exception as e:
        return dict(wid=wid, n=0, error=repr(e))


def cols():
    base = ['wid', 'n', 'persist_sse', 'gs']
    for mo in MOTIONS:
        base += [f'sse_{mo}', f'sumerr_{mo}']
    return base


def main_chunk():
    chunk = int(os.environ.get('CHUNK', '0')); nch = int(os.environ.get('NCHUNK', '1'))
    wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(f'{BASE}/*__horizontal_well.csv'))
    nw = int(os.environ.get('NWELLS', '0'))
    if nw > 0:
        wells = wells[:nw]
    mine = wells[chunk::nch]
    part = f'{HERE}/pw_part{chunk}.csv'; done = set()
    if os.path.exists(part):
        try: done = set(pd.read_csv(part).wid.unique())
        except Exception: pass
    C = cols(); new = not os.path.exists(part) or os.path.getsize(part) == 0
    f = open(part, 'a')
    if new: f.write(','.join(C) + '\n')
    t0 = time.time(); cnt = 0
    for wid in mine:
        if wid in done: continue
        r = process_well(wid)
        if r and r.get('n', 0) > 0:
            f.write(','.join(str(r.get(c, '')) for c in C) + '\n'); f.flush(); os.fsync(f.fileno())
        cnt += 1
        if cnt % 5 == 0:
            sys.stderr.write(f'[c{chunk}] {cnt}/{len(mine)-len(done)} {time.time()-t0:.0f}s\n'); sys.stderr.flush()
    f.close(); sys.stderr.write(f'[c{chunk}] DONE {cnt} {time.time()-t0:.0f}s\n')


def combine():
    parts = sorted(glob.glob(f'{HERE}/pw_part*.csv'))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates('wid')
    sse_cols = [c for c in df.columns if c.startswith('sse_') or c.startswith('sumerr_')] + ['persist_sse', 'n']
    bad = df[sse_cols].isna().any(axis=1)
    if bad.any():
        sys.stderr.write(f'WARNING dropping {int(bad.sum())} NaN wells\n'); df = df[~bad].reset_index(drop=True)
    df.to_csv(f'{HERE}/pf_likelihood_per_well.csv', index=False)
    NN = df.n.sum()
    pooled = lambda c: np.sqrt(df[c].sum() / NN)

    def bw(mo):
        sse = df[f'sse_{mo}'].values; se = df[f'sumerr_{mo}'].values; nn = df.n.values
        between = np.sqrt(np.sum(se ** 2 / nn) / NN); within = np.sqrt(np.sum(sse - se ** 2 / nn) / NN)
        return between, within
    present = [m for m in MOTIONS if f'sse_{m}' in df.columns]
    pp = pooled('persist_sse')
    flag = '' if (abs(pp - 15.9099) < 0.01 or len(df) < 770) else '  <-- MISMATCH'
    print(f'=== exp159 likelihood PF | {len(df)} wells | {N_SEEDS} seeds | WIN={WIN} | {present} ===')
    print(f'sanity persist pooled = {pp:.4f} (expect 15.9099 @773){flag}\n')
    base = pooled('sse_baseline') if 'sse_baseline' in df.columns else None
    hdr = f'{"motion":10s} {"pooled":>8s} {"between":>8s} {"within":>8s} {"vsBase":>8s}'
    print(hdr); print('-' * len(hdr))
    for mo in present:
        b, wi = bw(mo); p = pooled(f'sse_{mo}')
        dd = f'{p-base:+.4f}' if base is not None else ''
        print(f'{mo:10s} {p:8.4f} {b:8.4f} {wi:8.4f} {dd:>8s}')

    # thin-tail / transfer screen vs baseline (dSSE-tail + excl-divergent)
    if base is not None:
        print('\n=== transfer screen (per-well, vs baseline) ===')
        for mo in present:
            if mo == 'baseline': continue
            dsse = df[f'sse_{mo}'].values - df['sse_baseline'].values   # neg = improved
            order = np.argsort(dsse)                                    # most-improved first
            tot = dsse.sum()
            top10 = dsse[order[:10]].sum()
            frac_top10 = (top10 / tot * 100) if abs(tot) > 1e-9 else 0.0
            base_rmse_w = np.sqrt(df['sse_baseline'].values / df.n.values)
            keep = base_rmse_w <= 30.0
            p_all = np.sqrt(df[f'sse_{mo}'].sum() / NN)
            p_excl = np.sqrt(df[f'sse_{mo}'].values[keep].sum() / df.n.values[keep].sum())
            base_excl = np.sqrt(df['sse_baseline'].values[keep].sum() / df.n.values[keep].sum())
            med_delta = np.median(np.sqrt(df[f'sse_{mo}'].values / df.n.values) - base_rmse_w)
            print(f'{mo:10s} pooledΔ={p_all-base:+.4f} | top10wells={frac_top10:5.1f}% of Δ | '
                  f'medWellΔ={med_delta:+.3f} | excl-div(>30): {base_excl:.3f}->{p_excl:.3f} ({p_excl-base_excl:+.4f})')
        print('読み: top10wells%が高+medWellΔ≈0 = thin-tail(LB非転移, exp132型). excl-divで利得消失も同様.')


if __name__ == '__main__':
    combine() if '--combine' in sys.argv else main_chunk()
