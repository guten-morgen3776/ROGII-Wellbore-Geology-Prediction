"""
exp159 blend — baseline/t5/t8 PF の per-point 予測を保存(ブレンド評価用)。

ユーザ仮説: 「良い井/悪い井が手法ごとに異なるなら全部採用してアンサンブルすべき」。
凸ブレンドは [[exp152]] で「誤差≤max(arm)・破滅井を新生しない」と確認済 → t8 standalone の
downside(易井の税+良好井の破壊)を構造的に消し、発散井だけ部分救済できる可能性。
これを測るには SSE でなく各点予測が要る(blendのSSE≠SSEのblend)ので予測を保存する。

run_pf / ens は検証済 run_pf_likelihood.py から import(Pass Aと同一ロジック)。
env: CHUNK NCHUNK NSEEDS(既定64) NWELLS
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import glob, sys, time
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pf_likelihood as R          # run_pf, ens (validated)
BASE = R.BASE
MOTIONS = ['baseline', 't5', 't8']


def process_well(wid):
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
    true = ev.TVT.values.astype(float)
    args = (md_v, z_v, gr_v, gr_sm, tw_tvt, tw_gr, tw_gr_sm, gs, last_tvt, last_Z, last_MD, ir)
    preds = {mo: R.ens(mo, args).astype(np.float32) for mo in MOTIONS}
    return wid, true.astype(np.float32), float(last_tvt), preds


def main():
    chunk = int(os.environ.get('CHUNK', '0')); nch = int(os.environ.get('NCHUNK', '1'))
    wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(f'{BASE}/*__horizontal_well.csv'))
    nw = int(os.environ.get('NWELLS', '0'))
    if nw > 0:
        wells = wells[:nw]
    mine = wells[chunk::nch]
    outp = f'{HERE}/blend_pred_c{chunk}.npz'
    if os.path.exists(outp):
        print(f'c{chunk} exists, skip'); return
    wids = []; trues = []; persist = []; P = {mo: [] for mo in MOTIONS}
    t0 = time.time()
    for k, wid in enumerate(mine):
        r = process_well(wid)
        if r is None:
            continue
        w, tr, lt, pr = r
        wids.append(w); trues.append(tr); persist.append(lt)
        for mo in MOTIONS:
            P[mo].append(pr[mo])
        if (k + 1) % 5 == 0:
            sys.stderr.write(f'[c{chunk}] {k+1}/{len(mine)} {time.time()-t0:.0f}s\n'); sys.stderr.flush()
    obj = dict(wids=np.array(wids), trues=np.array(trues, dtype=object), persist=np.array(persist))
    for mo in MOTIONS:
        obj[f'pred_{mo}'] = np.array(P[mo], dtype=object)
    np.savez(outp, **obj)
    sys.stderr.write(f'[c{chunk}] DONE {len(wids)} wells {time.time()-t0:.0f}s\n')


if __name__ == '__main__':
    main()
