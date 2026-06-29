"""
exp159 — 多角的(multi-faceted)GR照合の MECHANISM SCREEN v2 (leak-free, full 773).

仮説(user): 現状PFの尤度は「1点GR照合」のみ。WINDOW(プロファイル)/SMOOTH(多尺度)/それらの
COMBINED(結合) に多角化すれば、より鋭く一意な位置決め(=より適したマッチング)ができるのでは。

設計(漏れ無し, exp074 dominance / exp101 / exp122 oracle-valley と同系):
  各well各評価点 i で、候補TVT t を 型井TVTの全帯域 [tw.min, tw.max] (0.5-1ft刻み) に張る
  (真値で帯域を制限しない=漏れ無し)。各チャネルの対数尤度 L_x(t) をグリッド上で評価:
    point  : L_p(t)  = -0.5*((gr_obs[i] - gr_tw(t))/gs)^2                      (= 現状PFの1点照合)
    smooth : L_s(t)  = -0.5*((sm(gr_obs)[i] - sm(gr_tw)(t))/gs)^2             (低域>~32ft, exp092)
    ncc    : L_n(t)  = beta * NCC( 直近Wftの HW-GR窓 , 型井をtに錨した窓 )     (level不変の形状照合)
    comb   : L_c(t)  = zscore(L_p)+zscore(L_n)+zscore(L_s)                     (★多角化=結合, 新規)
  窓の相対形状は真TVT軌跡を用いる ORACLE(上界). 真PFはこれより悪い → 必要条件 screen.

  3指標(全て leak-free), step毎→well毎→pooled:
    loc_err   = |argmax_t L(t) - t_true|   (★exp091の罠検出: dominance上昇でもlocが悪化=却下)
    rank_truth= 真値の順位 = mean(L(t) <= L(t_true))  (0.5=ランダム, →1.0が理想)
    dom_z     = (L_max - L_2nd>5ft) / std_grid(L)      (尖り/一意性, チャネル横断比較用に正規化)

  GATE(PFへ進む条件): COMBINED が同時に (i) rank_truth を point より有意に上げ,
    (ii) loc_err を point より悪化させず, (iii) 利得が<20井集中でない(per-well delta中央値<0).
  → 満たせば full PF へ。満たさねば「多角化に機構的根拠なし」を自前で実測 NO-GO。

  注: 単純化のため Student-t kernel はここで測れない(d^2に単調=argmax/rank不変). PFで直接.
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

GSTEP   = 1.0        # candidate grid step (ft)
NSTR    = 50         # step stride for estimator evaluation (cost control)
W_FT    = 90.0       # trailing window length (ft) for NCC
LP_FT   = 32.0       # low-pass smoothing scale (ft) -> sigma=LP_FT/2 (exp092: info in >32ft band)
BETA    = 4.0        # NCC -> loglik temperature
SEP     = 5.0        # min separation (ft) for 2nd-best peak (dominance)
CHANS   = ['point', 'smooth', 'ncc', 'comb']


def metrics(ll, grid, t_true):
    """leak-free: loc_err, rank_truth, dom_z for one ll(t) profile."""
    j = int(np.argmin(np.abs(grid - t_true)))           # nearest grid node to truth
    rank = float(np.mean(ll <= ll[j]))                  # quantile of truth (1.0 = truth is best)
    amax = int(np.argmax(ll))
    loc = float(abs(grid[amax] - t_true))
    # 2nd-best peak >SEP ft from global max
    far = np.abs(grid - grid[amax]) > SEP
    second = np.max(ll[far]) if far.any() else ll[amax]
    sd = float(np.std(ll)) or 1.0
    dom = float((ll[amax] - second) / sd)
    return loc, rank, dom


def process_well(wid):
    try:
        hw = pd.read_csv(f'{BASE}/{wid}__horizontal_well.csv')
        tw = pd.read_csv(f'{BASE}/{wid}__typewell.csv').sort_values('TVT')
        tw_tvt = tw.TVT.values.astype(float); tw_gr = tw.GR.fillna(tw.GR.mean()).values.astype(float)
        if len(tw_tvt) < 10 or (tw_tvt[-1] - tw_tvt[0]) < 20:
            return None
        kn = hw[hw.TVT_input.notna()]; ev = hw[hw.TVT_input.isna()]
        if len(ev) < 100 or len(kn) < 5:
            return None
        tw_at_k = np.interp(kn.TVT_input.values, tw_tvt, tw_gr)
        gs = float(np.clip(np.nanstd(kn.GR.fillna(0).values - tw_at_k), 10., 60.))

        tvt_true = ev.TVT.values.astype(float)
        md = ev.MD.values.astype(float)
        gr_obs = hw.GR.interpolate(limit_direction='both').fillna(np.nanmean(tw_gr)).values.astype(float)[ev.index]
        n = len(ev)
        dmd = np.median(np.diff(md)); dmd = dmd if dmd > 1e-3 else 1.0
        W = max(int(round(W_FT / dmd)), 5)
        lp_sig_s = max(LP_FT / 2.0 / dmd, 1.0)            # samples
        # smoothed obs (along steps) and smoothed typewell (along its own axis, sample-approx)
        gr_obs_sm = gaussian_filter1d(gr_obs, lp_sig_s, mode='nearest')
        tw_dt = np.median(np.diff(tw_tvt)); tw_dt = tw_dt if tw_dt > 1e-3 else 0.5
        tw_gr_sm = gaussian_filter1d(tw_gr, max(LP_FT / 2.0 / tw_dt, 1.0), mode='nearest')

        grid = np.arange(tw_tvt[0], tw_tvt[-1] + 1e-6, GSTEP)
        eg_grid    = np.interp(grid, tw_tvt, tw_gr)        # typewell GR on grid
        eg_grid_sm = np.interp(grid, tw_tvt, tw_gr_sm)

        idx = np.arange(W - 1, n, NSTR)
        if len(idx) == 0:
            return None
        agg = {c: dict(loc=0.0, rank=0.0, dom=0.0, sse=0.0) for c in CHANS}
        cnt = 0
        for i in idx:
            tt = tvt_true[i]
            # point
            llp = -0.5 * ((gr_obs[i] - eg_grid) / gs) ** 2
            lls = -0.5 * ((gr_obs_sm[i] - eg_grid_sm) / gs) ** 2
            # ncc over trailing window (oracle relative shape)
            ksl = slice(i - W + 1, i + 1)
            off = tvt_true[ksl] - tt                       # (W,) relative TVT shape
            ghw = gr_obs_sm[ksl]                            # broadband/LP window
            ghw = ghw - ghw.mean(); nrm = np.linalg.norm(ghw)
            if nrm < 1e-8:
                lln = np.zeros_like(grid)
            else:
                ghw_u = ghw / nrm
                cand = grid[:, None] + off[None, :]         # (G, W)
                gtw = np.interp(cand.ravel(), tw_tvt, tw_gr_sm).reshape(len(grid), W)
                gtw = gtw - gtw.mean(axis=1, keepdims=True)
                gn = np.linalg.norm(gtw, axis=1); gn[gn < 1e-8] = 1.0
                ncc = (gtw @ ghw_u) / gn
                lln = BETA * ncc
            # combined = z-normalized sum (parameter-free equal-weight)
            def z(a):
                s = np.std(a); return (a - a.mean()) / (s if s > 1e-9 else 1.0)
            llc = z(llp) + z(lln) + z(lls)
            for c, ll in (('point', llp), ('smooth', lls), ('ncc', lln), ('comb', llc)):
                loc, rank, dom = metrics(ll, grid, tt)
                agg[c]['loc'] += loc; agg[c]['rank'] += rank; agg[c]['dom'] += dom
                agg[c]['sse'] += loc * loc
            cnt += 1
        out = {'wid': wid, 'n': n, 'cnt': cnt, 'gs': gs, 'W': W}
        for c in CHANS:
            out[f'{c}__loc'] = agg[c]['loc'] / cnt
            out[f'{c}__rank'] = agg[c]['rank'] / cnt
            out[f'{c}__dom'] = agg[c]['dom'] / cnt
            out[f'{c}__locrmse'] = float(np.sqrt(agg[c]['sse'] / cnt))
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
    df = pd.DataFrame(recs); df.to_csv(f'{HERE}/mechanism_per_well.csv', index=False)
    print(f'wells={len(df)}  elapsed={time.time()-t0:.0f}s   (W_median={int(df.W.median())} samples ~{W_FT:.0f}ft)\n')

    print(f'{"channel":8s} {"locRMSE":>8s} {"meanLoc":>8s} {"rankTruth":>9s} {"dom_z":>7s}   (point=現状PF)')
    print('-' * 60)
    summ = {}
    for c in CHANS:
        locrmse = np.sqrt((df[f'{c}__locrmse'] ** 2 * df['cnt']).sum() / df['cnt'].sum())
        loc = (df[f'{c}__loc'] * df['cnt']).sum() / df['cnt'].sum()
        rank = (df[f'{c}__rank'] * df['cnt']).sum() / df['cnt'].sum()
        dom = (df[f'{c}__dom'] * df['cnt']).sum() / df['cnt'].sum()
        summ[c] = dict(locRMSE=locrmse, meanLoc=loc, rankTruth=rank, dom_z=dom)
        print(f'{c:8s} {locrmse:8.3f} {loc:8.3f} {rank:9.3f} {dom:7.3f}')

    # GATE vs point (per-well delta distribution for thin-tail check)
    print('\n=== GATE: comb vs point (per-well) ===')
    d_loc = df['comb__loc'] - df['point__loc']            # negative = comb better localization
    d_rank = df['comb__rank'] - df['point__rank']         # positive = comb better rank
    print(f'rankTruth: point={summ["point"]["rankTruth"]:.3f}  comb={summ["comb"]["rankTruth"]:.3f}  Δ={summ["comb"]["rankTruth"]-summ["point"]["rankTruth"]:+.3f}')
    print(f'locRMSE  : point={summ["point"]["locRMSE"]:.3f}  comb={summ["comb"]["locRMSE"]:.3f}  Δ={summ["comb"]["locRMSE"]-summ["point"]["locRMSE"]:+.3f} (negが良)')
    print(f'per-well Δloc(comb-point): median={d_loc.median():+.3f} mean={d_loc.mean():+.3f}  frac improved={float((d_loc<0).mean()):.2f}')
    print(f'per-well Δrank(comb-point): median={d_rank.median():+.3f}  frac improved={float((d_rank>0).mean()):.2f}')
    gate = (summ['comb']['rankTruth'] > summ['point']['rankTruth'] + 0.01) and \
           (summ['comb']['locRMSE'] <= summ['point']['locRMSE'] + 0.1) and \
           (d_loc.median() < -0.05)
    print(f'\nGATE (rank↑ & loc not worse & broad-based) = {"PASS -> run full PF" if gate else "FAIL -> NO-GO mechanism (multi-faceting does not sharpen)"}')
    json.dump({'summary': summ, 'gate': bool(gate),
               'delta_loc_median': float(d_loc.median()), 'delta_rank_median': float(d_rank.median())},
              open(f'{HERE}/mechanism_summary.json', 'w'), indent=2, default=float)
    print('saved mechanism_summary.json / mechanism_per_well.csv')


if __name__ == '__main__':
    main()
