"""
exp019 — FULLY HONEST gated-GBDT with OOF global anchor.

Fix vs grid: the shrink-to-global anchor must ALSO be fit out-of-fold, else lam=0
reproduces the in-sample global (9.4635) not the honest bar (9.51/9.50), making
everything look optimistic. Here both the GBDT (a,b) AND the global (a,b) anchor are
fit on TRAIN wells per fold and applied to VAL wells. lam=0 -> exactly the global OOF bar.

Final model = shrink of GBDT-predicted per-well weights toward the (out-of-fold) global blend:
    a_w = (1-lam)*a_global_oof + lam*a_gbdt_oof ,  b_w analogous.
"""
import sys, warnings, os, json
sys.path.insert(0, '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019')
warnings.filterwarnings('ignore')
import numpy as np
import lightgbm as lgb
import stacklib as S

HERE = '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019'
GATE = S.GATE_FEATS
CLIP = (-0.5, 2.0)

PARAMS = dict(n_estimators=200, learning_rate=0.02, num_leaves=4, max_depth=2,
              min_child_samples=60, subsample=0.7, subsample_freq=1,
              reg_lambda=20.0, reg_alpha=5.0, min_split_gain=0.01, verbose=-1, n_jobs=4)


def fit_models(sw_tr, params):
    a_star, b_star = S.oracle_perwell(sw_tr, clip=CLIP)
    X = sw_tr[GATE].values
    w = sw_tr['n'].values.astype(float)
    ma = lgb.LGBMRegressor(**params).fit(X, a_star, sample_weight=w)
    mb = lgb.LGBMRegressor(**params).fit(X, b_star, sample_weight=w)
    return ma, mb


def oof_all(sw, fold_col, params, k=5):
    """OOF for GBDT (a,b) AND global anchor (a,b), both fit on train wells per fold."""
    aG = np.empty(len(sw)); bG = np.empty(len(sw))          # gbdt
    aH = np.empty(len(sw)); bH = np.empty(len(sw))          # honest global anchor
    for f in range(k):
        val = sw[fold_col].values == f
        tr = sw[~val].reset_index(drop=True)
        ma, mb = fit_models(tr, params)
        Xv = sw[val][GATE].values
        aG[val] = np.clip(ma.predict(Xv), *CLIP); bG[val] = np.clip(mb.predict(Xv), *CLIP)
        ag, bg = S.fit_global(tr)
        aH[val] = ag; bH[val] = bg
    return aG, bG, aH, bH


def main():
    sw = S.assign_folds(S.load_stats())
    ag_full, bg_full = S.fit_global(sw)
    gref_well, gref_well_pf = S.honest_cv(sw, S.fit_global, lambda s, p: (p[0], p[1]), 'fold_well')
    gref_tw, _ = S.honest_cv(sw, S.fit_global, lambda s, p: (p[0], p[1]), 'fold_tw')
    print(f'global blend in-sample a={ag_full:.3f} b={bg_full:.3f}')
    print(f'BAR (honest OOF global): well={gref_well:.4f} tw={gref_tw:.4f}\n')

    aGw, bGw, aHw, bHw = oof_all(sw, 'fold_well', PARAMS)
    aGt, bGt, aHt, bHt = oof_all(sw, 'fold_tw', PARAMS)

    print('lam sweep (anchor = OUT-OF-FOLD global; lam=0 == honest bar):')
    rows = []
    for lam in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]:
        a_w = (1 - lam) * aHw + lam * aGw
        b_w = (1 - lam) * bHw + lam * bGw
        a_t = (1 - lam) * aHt + lam * aGt
        b_t = (1 - lam) * bHt + lam * bGt
        rw = S.pooled_blend(sw, a_w, b_w)
        rt = S.pooled_blend(sw, a_t, b_t)
        beats = (rw < gref_well) and (rt < gref_tw)
        beats_hard = (rw < 9.50) and (rt < 9.50)
        flag = ''
        if beats_hard: flag = ' <== BEATS 9.50 (both)'
        elif beats: flag = ' (beats OOF bar both)'
        print(f'   lam={lam:.2f}: well={rw:.4f} tw={rt:.4f}{flag}')
        rows.append((lam, rw, rt))

    # pick lam minimizing MAX(well,tw) honest (robust to typewell leakage)
    best = min(rows, key=lambda r: max(r[1], r[2]))
    lam = best[0]
    print(f'\n   chosen lam={lam:.2f} (min of max(well,tw)): well={best[1]:.4f} tw={best[2]:.4f}')

    # per-fold (well) at chosen lam
    a_w = (1 - lam) * aHw + lam * aGw; b_w = (1 - lam) * bHw + lam * bGw
    perfold = [S.pooled_blend(sw[sw.fold_well == f], a_w[sw.fold_well.values == f],
                              b_w[sw.fold_well.values == f]) for f in range(5)]
    print(f'   per-fold (well) at lam={lam}: {[round(x,4) for x in perfold]}')

    # in-sample (full fit, lam applied to in-sample anchor) — meaningless ref
    ma, mb = fit_models(sw, PARAMS)
    a_is = (1 - lam) * ag_full + lam * np.clip(ma.predict(sw[GATE].values), *CLIP)
    b_is = (1 - lam) * bg_full + lam * np.clip(mb.predict(sw[GATE].values), *CLIP)
    in_sample = S.pooled_blend(sw, a_is, b_is)
    print(f'   in_sample (lam={lam}) = {in_sample:.4f}')

    # feature importance from full-fit models
    fa = ma.feature_importances_; fb = mb.feature_importances_
    imp_a = {GATE[j]: int(fa[j]) for j in range(len(GATE))}
    imp_b = {GATE[j]: int(fb[j]) for j in range(len(GATE))}
    print('\nfeature importance (gain): a-model', imp_a)
    print('                           b-model', imp_b)

    # save OOF weights at chosen lam (fold_well)
    import pandas as pd
    out = sw[['wid', 'n', 'fold_well', 'fold_tw']].copy()
    out['a_oof_well'] = a_w; out['b_oof_well'] = b_w
    out.to_csv(os.path.join(HERE, 'oof_gated_gbdt.csv'), index=False)

    res = dict(lam=lam, well_oof=best[1], tw_oof=best[2], in_sample=in_sample,
               gref_well=gref_well, gref_tw=gref_tw, perfold=perfold,
               beats=(best[1] < 9.50 and best[2] < 9.50),
               beats_oof_bar=(best[1] < gref_well and best[2] < gref_tw),
               imp_a=imp_a, imp_b=imp_b)
    print('\nRESULT_JSON ' + json.dumps(res))
    return res


if __name__ == '__main__':
    main()
