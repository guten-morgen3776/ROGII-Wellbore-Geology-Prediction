"""
exp159 v3 — 多角的GR照合の MECHANISM SCREEN (PF忠実版: 局所×持続事前, leak-free, full 773).

v2(全帯域・事前なし)は「GR単独の絶対位置同定」を測り、NCC=ランダム(rank0.505)を確認した。
だが PF は持続事前で局所(±数十ft)に張り付いて動く。本v3はその PF の動作レジームで
「LEVEL保存の窓照合(プロファイル)が1点照合よりレベルを良く推定するか」を直接測る。

  オフセット δ (真値=0) の格子 [-40,+40]ft。 r[k,δ]=(gr_obs[k]-gr_tw(tvt_true[k]+δ))/gs。
  窓(causal, W点)の二乗残差和 → 尤度 exp(-0.5 Σ r^2)。 窓形状は真TVT軌跡=ORACLE上界。
  事前: 持続予測のオフセット δ_prior[i]=Lp-tvt_true[i] を中心とする N(δ_prior, σp)。
        ★中心が真値(0)でない=漏れ無し。事後平均 δ̂=Σδ·post が PF のレベル推定の proxy。
        σp=∞(平坦,純GR)は argmax を用いる(事後平均は対称格子で0に漏れるため不可)。
  指標: pooled RMSE of δ̂ (=PFのレベル誤差proxy). single vs win* vs comb をσp横断で。
  決定: single の RMSE が最小となる σp(=PFの実効動作点)で win/comb が single を有意に下回れば
        多角化に機構的根拠あり→full PF。下回らねば NO-GO(=1点で既に十分/窓は効かない)。
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import glob, sys, time, json
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from multiprocessing import Pool
import warnings; warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', 'input', 'train'))

DGRID = np.arange(-40.0, 40.0001, 0.5)
NSTR  = 25
LP_FT = 32.0
SIGMAS = [('flat', np.inf), ('sp24', 24.0), ('sp12', 12.0), ('sp6', 6.0)]
# variant -> (W, channels)   channels in {raw, lp}
VARIANTS = {
    'single':      (1,   ('raw',)),
    'win21':       (21,  ('raw',)),
    'win61':       (61,  ('raw',)),
    'win201':      (201, ('raw',)),
    'win61_lp':    (61,  ('lp',)),
    'win61_comb':  (61,  ('raw', 'lp')),
}


def process_well(wid):
    try:
        hw = pd.read_csv(f'{BASE}/{wid}__horizontal_well.csv')
        tw = pd.read_csv(f'{BASE}/{wid}__typewell.csv').sort_values('TVT')
        tw_tvt = tw.TVT.values.astype(float); tw_gr = tw.GR.fillna(tw.GR.mean()).values.astype(float)
        kn = hw[hw.TVT_input.notna()]; ev = hw[hw.TVT_input.isna()]
        if len(ev) < 100 or len(kn) < 5:
            return None
        tw_at_k = np.interp(kn.TVT_input.values, tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(kn.GR.fillna(0).values - tw_at_k), 10., 60.))
        Lp = float(kn.iloc[-1].TVT_input)                     # persistence level (last known)

        tvt_true = ev.TVT.values.astype(float)
        md = ev.MD.values.astype(float)
        gr_obs = hw.GR.interpolate(limit_direction='both').fillna(np.nanmean(tw_gr)).values.astype(float)[ev.index]
        n = len(ev)
        dmd = np.median(np.diff(md)); dmd = dmd if dmd > 1e-3 else 1.0

        cand = tvt_true[:, None] + DGRID[None, :]
        eg = np.interp(cand.ravel(), tw_tvt, tw_gr).reshape(n, len(DGRID))
        r2 = {'raw': ((gr_obs[:, None] - eg) / gs) ** 2}
        lp_s = max(LP_FT / 2.0 / dmd, 1.0)
        obs_lp = gaussian_filter1d(gr_obs, lp_s, mode='nearest')
        eg_lp = gaussian_filter1d(eg, lp_s, axis=0, mode='nearest')
        r2['lp'] = ((obs_lp[:, None] - eg_lp) / gs) ** 2

        idx = np.arange(0, n, NSTR)
        dprior = Lp - tvt_true                                # (n,) persistence offset from truth (truth=0)
        out = {'wid': wid, 'n': n, 'gs': gs}
        # persistence baseline RMSE proxy (per-step dprior^2 at evaluated idx)
        out['persist__sse'] = float(np.sum(dprior[idx] ** 2)); out['cnt'] = int(len(idx))
        for name, (W, chans) in VARIANTS.items():
            ssq = sum(r2[c] for c in chans)
            C = np.vstack([np.zeros((1, ssq.shape[1])), np.cumsum(ssq, axis=0)])
            ie = idx[idx >= (W - 1)]
            if len(ie) == 0:
                ie = idx[-1:]
            win = C[ie + 1] - C[ie + 1 - W]                  # (m, nd) SUM of sq resid over causal window
            llg = -0.5 * win                                 # GR loglik (m, nd)
            for sname, sp in SIGMAS:
                if not np.isfinite(sp):
                    darg = DGRID[np.argmax(llg, axis=1)]      # flat -> argmax (no leak)
                    est = darg
                else:
                    pri = -0.5 * ((DGRID[None, :] - dprior[ie][:, None]) / sp) ** 2
                    ll = llg + pri
                    ll = ll - ll.max(axis=1, keepdims=True)
                    post = np.exp(ll); post /= post.sum(axis=1, keepdims=True)
                    est = post @ DGRID                        # posterior mean (no leak: prior off-center)
                out[f'{name}__{sname}__sse'] = float(np.sum(est ** 2))
                out[f'{name}__{sname}__cnt'] = int(len(ie))
        return out
    except Exception as e:
        return {'wid': wid, 'n': 0, 'error': repr(e)}


def main():
    wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(f'{BASE}/*__horizontal_well.csv'))
    nw = int(os.environ.get('NWELLS', '0'))
    if nw > 0:
        wells = wells[:nw]
    t0 = time.time()
    with Pool(int(os.environ.get('NPROC', '8'))) as p:
        recs = p.map(process_well, wells)
    errs = [r for r in recs if r and r.get('n', 0) == 0 and 'error' in r]
    if errs:
        print('ERRORS sample:', errs[0])
    recs = [r for r in recs if r and r.get('n', 0) > 0]
    df = pd.DataFrame(recs); df.to_csv(f'{HERE}/mechanism_v3_per_well.csv', index=False)
    pp = np.sqrt(df['persist__sse'].sum() / df['cnt'].sum())
    print(f'wells={len(df)} elapsed={time.time()-t0:.0f}s  persist-proxy pooledRMSE={pp:.3f} (cf 15.91)\n')

    print(f'{"variant":12s}' + ''.join(f'{s[0]:>10s}' for s in SIGMAS))
    print('-' * 56)
    table = {}
    for name in VARIANTS:
        row = {}
        line = f'{name:12s}'
        for sname, _ in SIGMAS:
            sse = df[f'{name}__{sname}__sse'].sum(); cnt = df[f'{name}__{sname}__cnt'].sum()
            rmse = np.sqrt(sse / cnt); row[sname] = rmse
            line += f'{rmse:10.3f}'
        table[name] = row
        print(line)

    # decisive: at each sigma, win61/comb minus single
    print('\n=== Δ vs single (negが改善) ===')
    print(f'{"variant":12s}' + ''.join(f'{s[0]:>10s}' for s in SIGMAS))
    for name in ['win61', 'win201', 'win61_lp', 'win61_comb']:
        line = f'{name:12s}'
        for sname, _ in SIGMAS:
            line += f'{table[name][sname]-table["single"][sname]:+10.3f}'
        print(line)
    # operating point = sigma minimizing single
    best_sp = min(SIGMAS, key=lambda s: table['single'][s[0]])[0]
    print(f'\nsingle最小 = σp={best_sp} (RMSE {table["single"][best_sp]:.3f}) = PF実効動作点')
    for name in ['win61', 'win61_comb']:
        d = table[name][best_sp] - table['single'][best_sp]
        print(f'  {name} @ {best_sp}: {table[name][best_sp]:.3f}  Δ={d:+.3f}  -> {"GAIN" if d<-0.05 else "no gain"}')
    json.dump(table, open(f'{HERE}/mechanism_v3_summary.json', 'w'), indent=2, default=float)
    print('saved mechanism_v3_summary.json / mechanism_v3_per_well.csv')


if __name__ == '__main__':
    main()
