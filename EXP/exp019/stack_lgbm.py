"""
exp019 — LightGBM per-point meta-stacker, FINAL isolated run.

Authoritative single-process run. Writes to results_final.txt only.
Tests three feature sets to locate any per-well memorization (in << OOF):
  FULL   : d_pf,d_knn,md,log_md,disagree,|.|,gate(4)
  NOMEM  : d_pf,d_knn,disagree,|d_pf|,|d_knn|,|disagree|  (NO md, NO gate) -> pooled-invariant
  PLUSGATE: NOMEM + gate(4)   (gate but no md)
Eval: GroupKFold well (PRIMARY) + typewell (CONSERVATIVE). well<<tw => tw leak;
      in<<OOF => per-well memorization.
BAR = global PF+KNN blend ~9.50 (well 9.51 / tw 9.50).
"""
import os, sys, time
import numpy as np
import lightgbm as lgb
sys.path.insert(0, '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019')
import stacklib as S

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = ['seed_std_max', 'knn_known_rmse', 'nbr_dist_meanK', 'gs_clean']
RES = open(os.path.join(HERE, 'results_final.txt'), 'w', buffering=1)


def log(*a):
    m = ' '.join(str(x) for x in a); print(m, flush=True); RES.write(m + '\n')


def feats(pts, sw, kind):
    d_pf = pts['d_pf'].astype(np.float32); d_knn = pts['d_knn'].astype(np.float32)
    disagree = (d_pf - d_knn).astype(np.float32)
    cols = {'d_pf': d_pf, 'd_knn': d_knn, 'disagree': disagree,
            'abs_d_pf': np.abs(d_pf), 'abs_d_knn': np.abs(d_knn), 'abs_disagree': np.abs(disagree)}
    if kind in ('FULL',):
        md = pts['md_since'].astype(np.float32)
        cols['md_since'] = md; cols['log_md'] = np.log1p(md).astype(np.float32)
    if kind in ('FULL', 'PLUSGATE'):
        wi = pts['well_idx']
        for c in GATE:
            cols[c] = sw[c].values.astype(np.float32)[wi]
    names = list(cols.keys())
    X = np.column_stack([cols[c] for c in names]).astype(np.float32)
    return X, names


def oof(X, y, fids, p, nr, k=5):
    o = np.empty(len(y), np.float64)
    for f in range(k):
        v = fids == f
        b = lgb.train(p, lgb.Dataset(X[~v], label=y[~v]), num_boost_round=nr)
        o[v] = b.predict(X[v])
    return o


def main():
    t0 = time.time()
    sw = S.assign_folds(S.load_stats()); pts = S.load_points()
    y = pts['d_true'].astype(np.float64)
    fw = S.fold_of_points(pts, sw, 'fold_well'); ft = S.fold_of_points(pts, sw, 'fold_tw')
    gb_w, _ = S.honest_cv(sw, S.fit_global, lambda s, q: (np.full(len(s), q[0]), np.full(len(s), q[1])), 'fold_well')
    gb_t, _ = S.honest_cv(sw, S.fit_global, lambda s, q: (np.full(len(s), q[0]), np.full(len(s), q[1])), 'fold_tw')
    log(f"BAR global blend honest well={gb_w:.4f} tw={gb_t:.4f}")

    p = dict(objective='regression', metric='l2', verbosity=-1,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             num_threads=10, force_row_wise=True, deterministic=True,
             bagging_seed=0, feature_fraction_seed=0, seed=0,
             num_leaves=31, learning_rate=0.05, min_child_samples=5000, lambda_l2=5.0)
    nr = 400

    best = None
    for kind in ('FULL', 'NOMEM', 'PLUSGATE'):
        X, names = feats(pts, sw, kind)
        bi = lgb.train(p, lgb.Dataset(X, label=y), num_boost_round=nr)
        r_in = S.eval_oof_points(pts, bi.predict(X)); del bi
        ow = oof(X, y, fw, p, nr); r_w = S.eval_oof_points(pts, ow)
        pf = [float(np.sqrt(np.mean((ow[fw == f] - y[fw == f]) ** 2))) for f in range(5)]
        ot = oof(X, y, ft, p, nr); r_t = S.eval_oof_points(pts, ot)
        log(f"{kind} feats={names}")
        log(f"{kind} in={r_in:.4f} well={r_w:.4f} tw={r_t:.4f} gap_tw_well={r_t-r_w:+.4f} "
            f"overfit_in_vs_well={r_w-r_in:+.4f} perfold_w={[round(x,3) for x in pf]} ({time.time()-t0:.0f}s)")
        if best is None or r_t < best['tw']:
            best = dict(kind=kind, r_in=r_in, well=r_w, tw=r_t, pf=pf, ow=ow, ot=ot)

    log(f"BEST_by_tw kind={best['kind']} in={best['r_in']:.4f} well={best['well']:.4f} tw={best['tw']:.4f} "
        f"pf={[round(x,4) for x in best['pf']]}")
    np.savez(os.path.join(HERE, 'oof_stack_lgbm.npz'),
             oof_well=best['ow'].astype(np.float32), oof_tw=best['ot'].astype(np.float32),
             well_idx=pts['well_idx'], kind=np.array(best['kind']))
    log(f"SAVED oof_stack_lgbm.npz total {time.time()-t0:.0f}s")
    RES.close()


if __name__ == '__main__':
    main()
