"""
exp019 — sweep GBDT regularization for the gated-GBDT stacker.
Goal: see if ANY honest config of GBDT-on-oracle(a,b) beats the global blend (9.51 well / 9.50 tw).
We sweep strength (n_estimators, leaves, lr, reg, min_child) and also a 'shrink-to-global'
blend factor lambda in [0,1]: a_w = (1-lam)*a_global + lam*a_pred (so lam=0 == global blend).
"""
import sys, warnings
sys.path.insert(0, '/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp019')
warnings.filterwarnings('ignore')
import numpy as np
import lightgbm as lgb
import stacklib as S

GATE = S.GATE_FEATS
CLIP = (-0.5, 2.0)


def fit_models(sw_tr, params):
    a_star, b_star = S.oracle_perwell(sw_tr, clip=CLIP)
    X = sw_tr[GATE].values
    w = sw_tr['n'].values.astype(float)
    ma = lgb.LGBMRegressor(**params).fit(X, a_star, sample_weight=w)
    mb = lgb.LGBMRegressor(**params).fit(X, b_star, sample_weight=w)
    return ma, mb


def oof_ab(sw, fold_col, params, k=5):
    aoof = np.empty(len(sw)); boof = np.empty(len(sw))
    for f in range(k):
        val = sw[fold_col].values == f
        ma, mb = fit_models(sw[~val].reset_index(drop=True), params)
        Xv = sw[val][GATE].values
        aoof[val] = ma.predict(Xv); boof[val] = mb.predict(Xv)
    return aoof, boof


def main():
    sw = S.assign_folds(S.load_stats())
    ag, bg = S.fit_global(sw)
    print(f'global blend a={ag:.3f} b={bg:.3f}')
    print('BAR: global honest OOF well=9.5119 tw=9.4988\n')

    configs = {
        'default'      : dict(n_estimators=300, learning_rate=0.03, num_leaves=7, max_depth=3,
                              min_child_samples=30, subsample=0.8, subsample_freq=1,
                              reg_lambda=5.0, reg_alpha=1.0, min_split_gain=1e-3, verbose=-1, n_jobs=4),
        'strong_reg'   : dict(n_estimators=200, learning_rate=0.02, num_leaves=4, max_depth=2,
                              min_child_samples=60, subsample=0.7, subsample_freq=1,
                              reg_lambda=20.0, reg_alpha=5.0, min_split_gain=0.01, verbose=-1, n_jobs=4),
        'stumps'       : dict(n_estimators=150, learning_rate=0.02, num_leaves=3, max_depth=1,
                              min_child_samples=80, subsample=0.7, subsample_freq=1,
                              reg_lambda=50.0, reg_alpha=10.0, min_split_gain=0.05, verbose=-1, n_jobs=4),
        'tiny'         : dict(n_estimators=80, learning_rate=0.02, num_leaves=3, max_depth=2,
                              min_child_samples=100, subsample=0.6, subsample_freq=1,
                              reg_lambda=100.0, reg_alpha=20.0, min_split_gain=0.1, verbose=-1, n_jobs=4),
    }

    for name, params in configs.items():
        aw, bw = oof_ab(sw, 'fold_well', params)
        at, bt = oof_ab(sw, 'fold_tw', params)
        # raw (lam=1) then shrink-to-global sweep
        print(f'== {name} ==')
        best = None
        for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
            a_w = (1 - lam) * ag + lam * np.clip(aw, *CLIP)
            b_w = (1 - lam) * bg + lam * np.clip(bw, *CLIP)
            a_t = (1 - lam) * ag + lam * np.clip(at, *CLIP)
            b_t = (1 - lam) * bg + lam * np.clip(bt, *CLIP)
            rw = S.pooled_blend(sw, a_w, b_w)
            rt = S.pooled_blend(sw, a_t, b_t)
            flag = ' <== BEATS BAR' if (rw < 9.50 and rt < 9.50) else ''
            print(f'   lam={lam:.2f}: well={rw:.4f} tw={rt:.4f}{flag}')
            if best is None or rw < best[1]:
                best = (lam, rw, rt)
        print(f'   best-by-well lam={best[0]:.2f}: well={best[1]:.4f} tw={best[2]:.4f}\n')


if __name__ == '__main__':
    main()
