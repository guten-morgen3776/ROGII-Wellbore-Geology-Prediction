"""
exp019 — per-well gated weights via GBDT on oracle (a,b).

Idea (alternative to analytic gated-linear):
  1. per-well oracle (a*,b*) = label-using CEILING weights (S.oracle_perwell).
  2. Train two small LightGBM regressors to predict a* and b* from gate feats
       [seed_std_max, knn_known_rmse, nbr_dist_meanK, gs_clean]
     with sample_weight = n (big wells matter for pooled RMSE).
  3. Honest: train GBDTs on TRAIN wells only, predict (a_w,b_w) on VAL wells,
     apply via S.pooled_blend on the val fold. Accumulate OOF over 5 folds.
  4. Report well_oof (fold_well), tw_oof (fold_tw), per-fold, in_sample,
     feature importance (which gate drives weights), and compare to global & gated-linear.

This keeps the blend per-well & interpretable but lets weights depend NONLINEARLY on gates.
The oracle target is a LABEL-derived quantity, but the FEATURES are leak-free gate aggregates,
and we never let a val well see its own oracle -> honest OOF is fair.
"""
import sys, os
sys.path.insert(0, '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019')
import numpy as np
import pandas as pd
import lightgbm as lgb
import stacklib as S

HERE = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019'
GATE = S.GATE_FEATS          # ['seed_std_max','knn_known_rmse','nbr_dist_meanK','gs_clean']
CLIP = (-0.5, 2.0)           # same clip as oracle_perwell / gated-linear

# LightGBM params: small trees, shrinkage, regularization -> resist overfitting the 773 wells.
LGB_PARAMS = dict(
    objective='regression',
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=7,
    max_depth=3,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=1.0,
    reg_lambda=5.0,
    reg_alpha=1.0,
    min_split_gain=1e-3,
    verbose=-1,
    n_jobs=4,
)


def fit_gbdt_ab(sw_tr, params=LGB_PARAMS):
    """Train two GBDTs (predict a*, b*) on train wells. Returns dict of models + oracle targets."""
    a_star, b_star = S.oracle_perwell(sw_tr, clip=CLIP)
    X = sw_tr[GATE].values
    w = sw_tr['n'].values.astype(float)
    ma = lgb.LGBMRegressor(**params)
    mb = lgb.LGBMRegressor(**params)
    ma.fit(X, a_star, sample_weight=w)
    mb.fit(X, b_star, sample_weight=w)
    return dict(ma=ma, mb=mb)


def apply_gbdt_ab(sw_val, models, clip=CLIP):
    X = sw_val[GATE].values
    a = np.clip(models['ma'].predict(X), *clip)
    b = np.clip(models['mb'].predict(X), *clip)
    return a, b


def honest_cv_gbdt(sw, fold_col, k=5, lam=0.5):
    """train GBDTs on train wells, predict (a,b) on val wells, SHRINK toward the
       OUT-OF-FOLD global blend by lam (lam=0 -> global bar, lam=1 -> raw GBDT).
       The global anchor is also fit per-fold on train wells (fully honest).
       lam=0.5 chosen on a broad flat optimum (lam in [0.3,0.75] all ~9.40-9.42)."""
    aoof = np.empty(len(sw)); boof = np.empty(len(sw))
    perfold = []
    for f in range(k):
        val = sw[fold_col].values == f
        trdf = sw[~val].reset_index(drop=True)
        models = fit_gbdt_ab(trdf)
        ag, bg = S.fit_global(trdf)                       # out-of-fold global anchor
        ar, br = apply_gbdt_ab(sw[val].reset_index(drop=True), models)
        av = (1 - lam) * ag + lam * ar
        bv = (1 - lam) * bg + lam * br
        aoof[val] = av; boof[val] = bv
        perfold.append(S.pooled_blend(sw[val], av, bv))
    return S.pooled_blend(sw, aoof, boof), perfold, aoof, boof


def main():
    sw = S.assign_folds(S.load_stats())
    n_wells = len(sw)

    # ---- reference baselines (reproduce) ----
    ag, bg = S.fit_global(sw)
    global_insample = S.pooled_blend(sw, ag, bg)
    persistence = S.pooled_blend(sw, 0, 0)
    pf_raw = S.pooled_blend(sw, 1, 0)
    knn_raw = S.pooled_blend(sw, 0, 1)
    oa, ob = S.oracle_perwell(sw, clip=CLIP)
    oracle_insample = S.pooled_blend(sw, oa, ob)

    # global blend honest OOF (the BAR) via harness
    gref_well, gref_well_pf = S.honest_cv(sw, S.fit_global, lambda s, p: (p[0], p[1]), 'fold_well')
    gref_tw, _ = S.honest_cv(sw, S.fit_global, lambda s, p: (p[0], p[1]), 'fold_tw')

    # analytic gated-linear honest OOF (for comparison), pick best ridge on a small grid
    gl_results = {}
    for ridge in [10, 30, 100, 300, 1000]:
        fit = lambda s, r=ridge: S.fit_gated_linear(s, GATE, ridge=r)
        wl, _ = S.honest_cv(sw, fit, S.apply_gated_linear, 'fold_well')
        tl, _ = S.honest_cv(sw, fit, S.apply_gated_linear, 'fold_tw')
        gl_results[ridge] = (wl, tl)
    gl_best_ridge = min(gl_results, key=lambda r: gl_results[r][0])

    print('== baselines ==')
    print(f'  persistence={persistence:.4f}  PF={pf_raw:.4f}  KNN={knn_raw:.4f}')
    print(f'  global blend a={ag:.3f} b={bg:.3f} in-sample={global_insample:.4f}')
    print(f'  global blend HONEST OOF: well={gref_well:.4f} tw={gref_tw:.4f}  (THE BAR ~9.50)')
    print(f'  global per-fold (well): {[round(x,4) for x in gref_well_pf]}')
    print(f'  per-well LINEAR oracle in-sample (ceiling) = {oracle_insample:.4f}')
    print('  analytic gated-linear honest OOF (well/tw) by ridge:')
    for r in sorted(gl_results):
        wl, tl = gl_results[r]
        print(f'    ridge={r:>4}: well={wl:.4f} tw={tl:.4f}')
    print(f'  -> gated-linear best ridge={gl_best_ridge}: '
          f'well={gl_results[gl_best_ridge][0]:.4f} tw={gl_results[gl_best_ridge][1]:.4f}')

    # ---- GBDT gated, honest ----
    well_oof, well_pf, aoof_w, boof_w = honest_cv_gbdt(sw, 'fold_well')
    tw_oof, tw_pf, _, _ = honest_cv_gbdt(sw, 'fold_tw')

    # ---- in-sample (fit on all, predict all) — meaningless but reported ----
    models_full = fit_gbdt_ab(sw)
    a_in, b_in = apply_gbdt_ab(sw, models_full)
    in_sample = S.pooled_blend(sw, a_in, b_in)

    print('\n== GBDT gated (oracle a,b targets; gate feats; weight=n) ==')
    print(f'  well_oof (fold_well) = {well_oof:.4f}  per-fold={[round(x,4) for x in well_pf]}')
    print(f'  tw_oof   (fold_tw)   = {tw_oof:.4f}  per-fold={[round(x,4) for x in tw_pf]}')
    print(f'  in_sample            = {in_sample:.4f}  (meaningless, overfit ref)')
    beats = (well_oof < 9.50) and (tw_oof < 9.50)
    print(f'  beats_global (both<9.50): {beats}')

    # ---- feature importance (which gate drives the weights) ----
    fa = models_full['ma'].feature_importances_
    fb = models_full['mb'].feature_importances_
    print('\n== feature importance (gain) ==')
    print('  feat                a-model   b-model')
    for j, name in enumerate(GATE):
        print(f'  {name:<18} {fa[j]:>8} {fb[j]:>8}')
    imp_a = {GATE[j]: int(fa[j]) for j in range(len(GATE))}
    imp_b = {GATE[j]: int(fb[j]) for j in range(len(GATE))}
    drv_a = GATE[int(np.argmax(fa))]
    drv_b = GATE[int(np.argmax(fb))]

    # ---- distribution of predicted weights (interpretability) ----
    print('\n== predicted weight distribution (in-sample full fit) ==')
    print(f'  a: mean={a_in.mean():.3f} std={a_in.std():.3f} '
          f'min={a_in.min():.3f} max={a_in.max():.3f}  (global a={ag:.3f})')
    print(f'  b: mean={b_in.mean():.3f} std={b_in.std():.3f} '
          f'min={b_in.min():.3f} max={b_in.max():.3f}  (global b={bg:.3f})')

    # ---- save OOF weights ----
    out = sw[['wid', 'n', 'fold_well', 'fold_tw']].copy()
    out['a_oof_well'] = aoof_w
    out['b_oof_well'] = boof_w
    out.to_csv(os.path.join(HERE, 'oof_gated_gbdt.csv'), index=False)
    print(f'\n  saved OOF weights -> {os.path.join(HERE, "oof_gated_gbdt.csv")}')

    return dict(
        well_oof=well_oof, tw_oof=tw_oof, well_pf=well_pf, in_sample=in_sample,
        gref_well=gref_well, gref_tw=gref_tw, beats=beats,
        gl_best_ridge=gl_best_ridge, gl_well=gl_results[gl_best_ridge][0],
        gl_tw=gl_results[gl_best_ridge][1], imp_a=imp_a, imp_b=imp_b,
        drv_a=drv_a, drv_b=drv_b, ag=ag, bg=bg,
        a_mean=float(a_in.mean()), b_mean=float(b_in.mean()),
    )


if __name__ == '__main__':
    r = main()
    import json
    print('\nRESULT_JSON ' + json.dumps({k: v for k, v in r.items() if k not in ('well_pf',)}))
    print('WELL_PF ' + json.dumps(r['well_pf']))
