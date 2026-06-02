"""
exp019 step0 — persistence/PF/KNN の per-point 予測をキャッシュ + per-well 十分統計を作る。

3手法の eval帯予測(= TVT_input.isna(), diagnostics/exp018 と同一集合):
  persistence_i = last_val            (= 最後の既知 TVT_input, 井内定数)
  PF_i          = exp011 lik-ensemble (128 seed, exp012 run_particle_filter を byte 同一移植)
  KNN_i         = exp004 offset 空間予測 (build_reference + predict_well, leak-free)

偏差空間で扱う(井ごとオフセット除去, スケールフリー):
  d_pf = PF - last_val,  d_knn = KNN - last_val,  d_true = TVT_true - last_val,  e = last_val - TVT_true (= -d_true)

per-well 十分統計(任意の per-well 線形ブレンド pred=last_val+a*d_pf+b*d_knn の pooled SSE を per-point 配列なしで厳密化):
  Saa=Σd_pf²  Sbb=Σd_knn²  Sab=Σd_pf·d_knn  Sae=Σd_pf·e  Sbe=Σd_knn·e  See=Σe²  n
  → SSE(a,b)=a²Saa+b²Sbb+2ab Sab+2a Sae+2b Sbe+See。(Saa/Sae/See は diagnostics と一致するはず=検算)

per-well ゲート特徴(観測可能, test時計算可): seed_std_max, knn_known_rmse(KNN既知帯fit), nbr_dist_meanK(K近傍距離),
  + gs_clean(coarse), n_eval, last_tvt。さらに true_drift_max(ラベル)を解析用に併記。

出力:
  cache_well_stats.csv  : per-well 十分統計 + ゲート特徴 + typewell_group/well fold
  cache_points.parquet  : per-point [wid, d_pf, d_knn, d_true, md_since] (GBDT メタスタッカ用)
"""
import os, sys, glob, warnings
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN = os.path.join(ROOT, 'input', 'train')
COARSE = os.path.join(ROOT, 'EXP', 'exp015', 'coarseness_master.csv')
TWGROUPS = os.path.join(ROOT, 'EDA', 'typewell_groups.csv')

sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp012'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp004'))
from predict_min_gated import run_particle_filter, load_well          # exp011-identical PF
from exp004_offset_spatial import build_reference, predict_well, FORMS, K, BLEND_L  # KNN

_REF = None
_CLOUD = None
N_SEEDS = 128


def _init(ref, cloud, n_seeds):
    global _REF, _CLOUD, N_SEEDS
    _REF = ref; _CLOUD = cloud; N_SEEDS = n_seeds


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def process(wid):
    try:
        hw, tw = load_well(wid, TRAIN)
        ev = hw['TVT_input'].isna().values & hw['TVT'].notna().values
        kn = hw['TVT_input'].notna().values
        if ev.sum() == 0 or kn.sum() == 0:
            return None
        last_val = float(hw['TVT_input'].values[kn][-1])
        last_MD = float(hw['MD'].values[kn][-1])
        true = hw['TVT'].values[ev].astype(float)

        # ---- PF 128-seed lik ensemble (exp011 identical) ----
        preds, liks = [], []
        for s in range(N_SEEDS):
            p, ll = run_particle_filter(hw, tw, n_particles=500, seed=s)
            preds.append(p); liks.append(ll)
        liks = np.array(liks); wts = np.exp((liks - liks.max()) / 5.0); wts /= wts.sum()
        stack = np.stack(preds, 0)
        raw_pf = (wts[:, None] * stack).sum(0)
        pf_ev = raw_pf[ev]
        # seed_std per eval point -> max/mean
        ev_stack = stack[:, ev]
        wmean = (wts[:, None] * ev_stack).sum(0)
        wvar = (wts[:, None] * (ev_stack - wmean) ** 2).sum(0)
        seed_std = np.sqrt(np.maximum(wvar, 0.0))
        seed_std_max = float(seed_std.max()); seed_std_mean = float(seed_std.mean())

        # ---- KNN offset (leak-free) ----
        out = predict_well(hw, wid, _REF, _CLOUD)
        if out is None:
            return None
        knn_full, anchor, _ = out
        knn_ev = np.where(np.isfinite(knn_full[ev]), knn_full[ev], last_val)
        knn_kn = np.where(np.isfinite(knn_full[kn]), knn_full[kn], last_val)
        knn_known_rmse = rmse(knn_kn, hw['TVT_input'].values[kn])

        # nbr distance (K nearest other wells)
        tx, ty = hw['X'].median(), hw['Y'].median()
        d = np.hypot(_REF.mx.values - tx, _REF.my.values - ty)
        d = d[_REF.index.values != wid]
        nbrK = np.sort(d)[:K]
        nbr_dist_meanK = float(nbrK.mean())

        # ---- deviation-space sufficient stats ----
        d_pf = pf_ev - last_val
        d_knn = knn_ev - last_val
        d_true = true - last_val
        e = -d_true
        md_since = hw['MD'].values[ev].astype(float) - last_MD
        n = int(ev.sum())
        stats = dict(
            wid=wid, n=n, last_tvt=last_val,
            Saa=float(d_pf @ d_pf), Sbb=float(d_knn @ d_knn), Sab=float(d_pf @ d_knn),
            Sae=float(d_pf @ e), Sbe=float(d_knn @ e), See=float(e @ e),
            seed_std_max=seed_std_max, seed_std_mean=seed_std_mean,
            knn_known_rmse=knn_known_rmse, nbr_dist_meanK=nbr_dist_meanK,
        )
        pts = dict(d_pf=d_pf.astype(np.float32), d_knn=d_knn.astype(np.float32),
                   d_true=d_true.astype(np.float32), md_since=md_since.astype(np.float32))
        return stats, pts
    except Exception as ex:
        return ('ERR', wid, str(ex))


def main():
    n_proc = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    files = sorted(glob.glob(os.path.join(TRAIN, '*__horizontal_well.csv')))
    wids = [os.path.basename(f).split('__')[0] for f in files]
    print(f'[cfg] wells={len(wids)} seeds={N_SEEDS} proc={n_proc}  building offset reference ...', flush=True)
    ref, cloud = build_reference(files)

    stats_rows, errs = [], []
    P = {k: [] for k in ['well_idx', 'd_pf', 'd_knn', 'd_true', 'md_since']}
    with ProcessPoolExecutor(max_workers=n_proc, initializer=_init, initargs=(ref, cloud, N_SEEDS)) as ex:
        for i, r in enumerate(ex.map(process, wids), 1):
            if r is None:
                continue
            if isinstance(r, tuple) and r and r[0] == 'ERR':
                errs.append(r); continue
            st, pts = r
            widx = len(stats_rows)              # row index in cache_well_stats == well_idx in npz
            stats_rows.append(st)
            P['well_idx'].append(np.full(len(pts['d_pf']), widx, dtype=np.int32))
            for k in ['d_pf', 'd_knn', 'd_true', 'md_since']:
                P[k].append(pts[k])
            if i % 50 == 0:
                print(f'  ...{i}/{len(wids)}', flush=True)

    sw = pd.DataFrame(stats_rows)
    # join gate/label extras
    coarse = pd.read_csv(COARSE)[['wid', 'gs_clean', 'true_drift_max', 'gr_nan_frac']]
    sw = sw.merge(coarse, on='wid', how='left')
    # typewell group + well fold
    if os.path.isfile(TWGROUPS):
        tg = pd.read_csv(TWGROUPS)
        tg = tg[tg['split'] == 'train'] if 'split' in tg.columns else tg
        idcol = 'case' if 'case' in tg.columns else tg.columns[0]
        sw = sw.merge(tg[[idcol, 'typewell_group']].rename(columns={idcol: 'wid'}), on='wid', how='left')
    sw.to_csv(os.path.join(HERE, 'cache_well_stats.csv'), index=False)
    pack = {k: np.concatenate(v) for k, v in P.items()}
    np.savez_compressed(os.path.join(HERE, 'cache_points.npz'), **pack)
    n_points = len(pack['well_idx'])

    # ---- grounding ----
    def pooled(num): return float(np.sqrt(num.sum() / sw['n'].sum()))
    sse_pers = sw['See']
    sse_pf = sw['Saa'] + 2 * sw['Sae'] + sw['See']
    sse_knn = sw['Sbb'] + 2 * sw['Sbe'] + sw['See']
    print(f'\nsaved {len(sw)} wells, {n_points} points.')
    print(f'pooled persistence={pooled(sse_pers):.4f} (exp001 15.9099)')
    print(f'pooled PF         ={pooled(sse_pf):.4f} (exp011 11.0791)')
    print(f'pooled KNN        ={pooled(sse_knn):.4f} (exp004 12.2919)')
    if 'typewell_group' in sw.columns:
        print(f'typewell_group coverage: {sw.typewell_group.notna().sum()}/{len(sw)} groups={sw.typewell_group.nunique()}')
    if errs:
        print(f'errors: {len(errs)}'); [print(' ', e[1], e[2]) for e in errs[:5]]


if __name__ == '__main__':
    main()
