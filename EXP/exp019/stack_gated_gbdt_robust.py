"""
exp019 — robustness + gate-value isolation for the honest gated-GBDT.
(1) Fixed lam=0.5 (no tuning on report) across 2 param configs -> both folds.
(2) PERMUTATION test: shuffle gate features (break feat->oracle link). If a permuted-feature
    GBDT does AS WELL, then gates add nothing and the gain is just a constant a/b adjustment.
    If permuted is clearly worse, the GATE FEATURES carry real per-well signal.
(3) Single-feature ablation: which gate alone recovers most of the gain.
"""
import sys, warnings, json
sys.path.insert(0, '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019')
warnings.filterwarnings('ignore')
import numpy as np
import lightgbm as lgb
import stacklib as S

GATE = S.GATE_FEATS
CLIP = (-0.5, 2.0)
LAM = 0.5
P = dict(n_estimators=200, learning_rate=0.02, num_leaves=4, max_depth=2,
         min_child_samples=60, subsample=0.7, subsample_freq=1,
         reg_lambda=20.0, reg_alpha=5.0, min_split_gain=0.01, verbose=-1, n_jobs=4)


def oof_shrunk(sw, fold_col, feats, params, lam=LAM, permute=False, seed=0, k=5):
    rng = np.random.RandomState(seed)
    a_w = np.empty(len(sw)); b_w = np.empty(len(sw))
    for f in range(k):
        val = sw[fold_col].values == f
        tr = sw[~val].reset_index(drop=True)
        a_star, b_star = S.oracle_perwell(tr, clip=CLIP)
        Xtr = tr[feats].values.copy()
        if permute:
            for j in range(Xtr.shape[1]):
                Xtr[:, j] = Xtr[rng.permutation(len(Xtr)), j]
        w = tr['n'].values.astype(float)
        ma = lgb.LGBMRegressor(**params).fit(Xtr, a_star, sample_weight=w)
        mb = lgb.LGBMRegressor(**params).fit(Xtr, b_star, sample_weight=w)
        ag, bg = S.fit_global(tr)
        Xv = sw[val][feats].values
        a_w[val] = (1 - lam) * ag + lam * np.clip(ma.predict(Xv), *CLIP)
        b_w[val] = (1 - lam) * bg + lam * np.clip(mb.predict(Xv), *CLIP)
    return S.pooled_blend(sw, a_w, b_w)


def main():
    sw = S.assign_folds(S.load_stats())
    gw, _ = S.honest_cv(sw, S.fit_global, lambda s, p: (p[0], p[1]), 'fold_well')
    gt, _ = S.honest_cv(sw, S.fit_global, lambda s, p: (p[0], p[1]), 'fold_tw')
    print(f'BAR honest OOF: well={gw:.4f} tw={gt:.4f}\n')

    print('(1) FIXED lam=0.5, full gate set, 2 param configs:')
    for nm, pp in [('main', P),
                   ('alt', dict(P, num_leaves=7, max_depth=3, n_estimators=300,
                                learning_rate=0.03, min_child_samples=30,
                                reg_lambda=5.0, reg_alpha=1.0))]:
        rw = oof_shrunk(sw, 'fold_well', GATE, pp)
        rt = oof_shrunk(sw, 'fold_tw', GATE, pp)
        print(f'   {nm:<5}: well={rw:.4f} tw={rt:.4f} beats={rw<9.50 and rt<9.50}')

    print('\n(2) PERMUTATION test (gates shuffled -> link broken), lam=0.5, main params:')
    pw = np.mean([oof_shrunk(sw, 'fold_well', GATE, P, permute=True, seed=s) for s in range(4)])
    pt = np.mean([oof_shrunk(sw, 'fold_tw', GATE, P, permute=True, seed=s) for s in range(4)])
    print(f'   permuted-gates: well={pw:.4f} tw={pt:.4f}  (avg of 4 seeds)')
    rw = oof_shrunk(sw, 'fold_well', GATE, P); rt = oof_shrunk(sw, 'fold_tw', GATE, P)
    print(f'   real-gates    : well={rw:.4f} tw={rt:.4f}')
    print(f'   gate gain (perm-real): well={pw-rw:+.4f} tw={pt-rt:+.4f}  '
          f'(positive => real gates help)')

    print('\n(3) single-feature ablation (lam=0.5, main params):')
    for feat in GATE:
        rw = oof_shrunk(sw, 'fold_well', [feat], P)
        rt = oof_shrunk(sw, 'fold_tw', [feat], P)
        print(f'   {feat:<18}: well={rw:.4f} tw={rt:.4f}')

    print('\nRESULT_JSON ' + json.dumps(dict(
        well_oof=rw, tw_oof=rt, perm_well=float(pw), perm_tw=float(pt),
        real_well=float(oof_shrunk(sw, 'fold_well', GATE, P)),
        real_tw=float(oof_shrunk(sw, 'fold_tw', GATE, P)))))


if __name__ == '__main__':
    main()
