"""
exp019 — CatBoost per-point meta-stacker for persistence/PF/KNN honest stack.

Predicts d_true (deviation = TVT_true - last_val) per point from:
  d_pf, d_knn, md_since  +  per-well gate feats broadcast to points
  (seed_std_max, knn_known_rmse, nbr_dist_meanK, gs_clean)
  + engineered (d_pf - d_knn) disagreement, |d_pf|, |d_knn|.

Honest GroupKFold-by-well: for each val fold f, train on points whose well's fold != f,
predict fold == f, accumulate OOF over all 5 folds, then S.eval_oof_points (pooled RMSE on TVT).
Repeat with fold_tw (conservative, blocks typewell leakage).

EARLY STOPPING: a holdout fold chosen FROM THE TRAIN folds (never the val fold) supplies the
eval set for od_type=Iter; the actual gradient steps see only the remaining train folds.

The BAR to beat: global PF+KNN linear blend honest OOF ~9.51 (well) / ~9.50 (tw).
INTERESTING only if well_oof < 9.50 AND tw_oof < 9.50 (BOTH).
"""
import os, sys, time
import numpy as np

HERE = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019'
sys.path.insert(0, HERE)
import stacklib as S
from catboost import CatBoostRegressor, Pool

GATE = ['seed_std_max', 'knn_known_rmse', 'nbr_dist_meanK', 'gs_clean']
RNG = np.random.RandomState(0)


def build_matrix(pts, sw, gate_cols=GATE):
    """per-point feature matrix X (float32) + target y (=d_true). Joins per-well gate cols by well_idx."""
    wi = pts['well_idx']
    d_pf = pts['d_pf'].astype(np.float32)
    d_knn = pts['d_knn'].astype(np.float32)
    md = pts['md_since'].astype(np.float32)
    cols = [d_pf, d_knn, md,
            (d_pf - d_knn).astype(np.float32),
            np.abs(d_pf).astype(np.float32),
            np.abs(d_knn).astype(np.float32)]
    names = ['d_pf', 'd_knn', 'md_since', 'pf_minus_knn', 'abs_pf', 'abs_knn']
    for c in gate_cols:
        arr = sw[c].values.astype(np.float32)          # indexed by well_idx (row order of stats)
        cols.append(arr[wi])
        names.append(c)
    X = np.column_stack(cols).astype(np.float32)
    y = pts['d_true'].astype(np.float32)
    return X, y, names


def run_oof(X, y, pfold, depth, lr, iters, l2, sub_train, gate_cols, tag, k=5):
    """Honest GroupKFold OOF. pfold = per-point fold id (well or tw based).
       For val fold f: eval/early-stop fold = (f+1)%k (a TRAIN fold, never f);
       train = remaining folds (exclude f and the eval fold) subsampled to sub_train."""
    d_pred = np.empty(len(y), dtype=np.float64)
    n_used = []
    for f in range(k):
        ef = (f + 1) % k                      # early-stop fold, drawn from train side
        val_mask = pfold == f
        eval_mask = pfold == ef
        tr_mask = (~val_mask) & (~eval_mask)
        tr_idx = np.where(tr_mask)[0]
        if sub_train and len(tr_idx) > sub_train:
            tr_idx = RNG.choice(tr_idx, sub_train, replace=False)
        ev_idx = np.where(eval_mask)[0]
        if sub_train and len(ev_idx) > sub_train // 4:
            ev_idx = RNG.choice(ev_idx, sub_train // 4, replace=False)
        n_used.append(len(tr_idx))
        tr_pool = Pool(X[tr_idx], y[tr_idx])
        ev_pool = Pool(X[ev_idx], y[ev_idx])
        m = CatBoostRegressor(loss_function='RMSE', depth=depth, learning_rate=lr,
                              iterations=iters, l2_leaf_reg=l2, random_seed=42,
                              od_type='Iter', od_wait=60, thread_count=-1, verbose=False)
        m.fit(tr_pool, eval_set=ev_pool, use_best_model=True)
        d_pred[val_mask] = m.predict(X[val_mask])
    return d_pred, int(np.mean(n_used))


def main():
    t0 = time.time()
    sw = S.assign_folds(S.load_stats())
    pts = S.load_points()
    # reproduce the bar
    gw, gw_pf = S.honest_cv(sw, S.fit_global,
                            lambda s, ab: (np.full(len(s), ab[0]), np.full(len(s), ab[1])), 'fold_well')
    gt, _ = S.honest_cv(sw, S.fit_global,
                        lambda s, ab: (np.full(len(s), ab[0]), np.full(len(s), ab[1])), 'fold_tw')
    print(f"[bar] global blend honest OOF  well={gw:.4f}  tw={gt:.4f}  (per-fold well={['%.3f'%x for x in gw_pf]})")
    print(f"[bar] PF={S.eval_oof_points(pts, pts['d_pf']):.4f}  KNN={S.eval_oof_points(pts, pts['d_knn']):.4f}")

    X_full, y, names = build_matrix(pts, sw, GATE)
    pf_well = S.fold_of_points(pts, sw, 'fold_well')
    pf_tw = S.fold_of_points(pts, sw, 'fold_tw')
    print(f"[data] X {X_full.shape} feats={names}  built in {time.time()-t0:.0f}s")

    # ---- small grid, selected by tw_oof (conservative) on a subsample budget ----
    SUB = 600_000  # train cap per fold (keeps CatBoost fast; ample for 9-feat meta model)
    grid = [
        dict(depth=4, lr=0.05, iters=800, l2=6.0),
        dict(depth=6, lr=0.04, iters=800, l2=6.0),
        dict(depth=6, lr=0.04, iters=800, l2=20.0),
        dict(depth=8, lr=0.03, iters=1000, l2=10.0),
    ]
    results = []
    for cfg in grid:
        tag = f"d{cfg['depth']}_lr{cfg['lr']}_l2{cfg['l2']}"
        ta = time.time()
        dp_w, ntr = run_oof(X_full, y, pf_well, cfg['depth'], cfg['lr'], cfg['iters'], cfg['l2'],
                            SUB, GATE, tag)
        w_oof = S.eval_oof_points(pts, dp_w)
        # per-well per-fold
        perfold = []
        for f in range(5):
            m = pf_well == f
            perfold.append(float(np.sqrt(np.mean((dp_w[m] - y[m]) ** 2))))
        dp_t, _ = run_oof(X_full, y, pf_tw, cfg['depth'], cfg['lr'], cfg['iters'], cfg['l2'],
                          SUB, GATE, tag)
        t_oof = S.eval_oof_points(pts, dp_t)
        print(f"[grid] {tag:20s} ntr~{ntr}  well_oof={w_oof:.4f}  tw_oof={t_oof:.4f}  "
              f"gap={t_oof-w_oof:+.3f}  ({time.time()-ta:.0f}s)")
        results.append((cfg, tag, w_oof, t_oof, perfold, dp_w))

    # pick best by tw_oof (conservative)
    best = min(results, key=lambda r: r[3])
    cfg, tag, w_oof, t_oof, perfold, dp_w = best
    print(f"\n[best by tw_oof] {tag}  well_oof={w_oof:.4f}  tw_oof={t_oof:.4f}")

    # in-sample (full-train, no holdout) for the best config — diagnostic only
    tr_pool = Pool(X_full if len(y) <= 800_000 else X_full[RNG.choice(len(y), 800_000, replace=False)],
                   y if len(y) <= 800_000 else None)
    isub = RNG.choice(len(y), 800_000, replace=False)
    m_is = CatBoostRegressor(loss_function='RMSE', depth=cfg['depth'], learning_rate=cfg['lr'],
                             iterations=cfg['iters'], l2_leaf_reg=cfg['l2'], random_seed=42,
                             thread_count=-1, verbose=False)
    m_is.fit(Pool(X_full[isub], y[isub]))
    pred_is = m_is.predict(X_full[isub])
    in_sample = float(np.sqrt(np.mean((pred_is - y[isub]) ** 2)))
    fi = dict(zip(names, m_is.get_feature_importance()))
    print(f"[in-sample](800k subsample, no holdout) RMSE={in_sample:.4f}")
    print("[importance]", {k: round(v, 2) for k, v in sorted(fi.items(), key=lambda x: -x[1])})

    # ---- gate ablation on best config: drop gate feats (keep d_pf,d_knn,md,engineered) ----
    print("\n[ablation] drop all gate feats (keep d_pf,d_knn,md,engineered):")
    X_no_gate, _, names_ng = build_matrix(pts, sw, [])
    dp_w2, _ = run_oof(X_no_gate, y, pf_well, cfg['depth'], cfg['lr'], cfg['iters'], cfg['l2'], SUB, [], 'nogate')
    dp_t2, _ = run_oof(X_no_gate, y, pf_tw, cfg['depth'], cfg['lr'], cfg['iters'], cfg['l2'], SUB, [], 'nogate')
    w_ng = S.eval_oof_points(pts, dp_w2); t_ng = S.eval_oof_points(pts, dp_t2)
    print(f"[ablation] NO-GATE  well_oof={w_ng:.4f}  tw_oof={t_ng:.4f}  "
          f"(gate delta well={w_oof-w_ng:+.3f} tw={t_oof-t_ng:+.3f}; negative => gates help)")

    np.save(os.path.join(HERE, 'oof_catboost_well.npy'), dp_w)
    beats = (w_oof < 9.50) and (t_oof < 9.50)
    print(f"\n[RESULT] well_oof={w_oof:.4f} tw_oof={t_oof:.4f} beats_global={beats} "
          f"in_sample={in_sample:.4f} total={time.time()-t0:.0f}s")
    return dict(cfg=cfg, tag=tag, w_oof=w_oof, t_oof=t_oof, perfold=perfold,
                in_sample=in_sample, gw=gw, gt=gt, w_ng=w_ng, t_ng=t_ng, fi=fi, beats=beats)


if __name__ == '__main__':
    main()
