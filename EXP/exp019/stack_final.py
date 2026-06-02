"""
exp019 — 正準 honest スタック評価(Claude 自前実装, bake-off の数値は信用せず再確定)。

偏差空間 pred = last_val + a*d_pf + b*d_knn。十分統計で per-well 線形ブレンドの pooled SSE を厳密化。
モデル:
  (0) baselines: persistence/PF/KNN, global blend(2スカラ最適), per-well 線形オラクル(天井)
  (1) gated-GBDT weights: per-well オラクル(a*,b*)を gate 特徴で GBDT 回帰 -> OOF global へ lam=0.5 縮小
      gates4 = [seed_std_max, gs_clean, nbr_dist_meanK, knn_known_rmse]
      gates3 = 上記から knn_known_rmse を除外(検証で dead weight 判明)
honest CV: well 5-fold(主) と typewell_group 5-fold(保守, リーク遮断)を併記。GBDT/global とも fold 内学習。
全て leak-free: オラクル目標は train 井のみで算出、val 井は自分のオラクルを見ない。true_drift_max(ラベル)は不使用。
"""
import os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stacklib as S

GATES4 = ['seed_std_max', 'gs_clean', 'nbr_dist_meanK', 'knn_known_rmse']
GATES3 = ['seed_std_max', 'gs_clean', 'nbr_dist_meanK']
LGB_PARAMS = dict(n_estimators=200, learning_rate=0.02, num_leaves=4, max_depth=2,
                  min_child_samples=60, subsample=0.7, subsample_freq=1,
                  reg_lambda=20.0, reg_alpha=5.0, random_state=0, n_jobs=4, verbosity=-1)


def fit_weight_gbdt(tr, gates):
    a_star, b_star = S.oracle_perwell(tr)
    Xa = tr[gates].values
    ma = lgb.LGBMRegressor(**LGB_PARAMS).fit(Xa, a_star, sample_weight=tr['n'].values)
    mb = lgb.LGBMRegressor(**LGB_PARAMS).fit(Xa, b_star, sample_weight=tr['n'].values)
    return ma, mb


def honest_gated(sw, gates, lam=0.5, fold_col='fold_well', k=5):
    aoof = np.empty(len(sw)); boof = np.empty(len(sw)); perfold = []
    glob_pf = []
    for f in range(k):
        val = sw[fold_col].values == f
        tr = sw[~val].reset_index(drop=True)
        vl = sw[val].reset_index(drop=True)
        a_g, b_g = S.fit_global(tr)                         # OOF global anchor
        ma, mb = fit_weight_gbdt(tr, gates)
        a_gb = ma.predict(vl[gates].values); b_gb = mb.predict(vl[gates].values)
        a_w = (1 - lam) * a_g + lam * a_gb
        b_w = (1 - lam) * b_g + lam * b_gb
        a_w = np.clip(a_w, -0.5, 2.0); b_w = np.clip(b_w, -0.5, 2.0)
        aoof[val] = a_w; boof[val] = b_w
        perfold.append(S.pooled_blend(vl, a_w, b_w))
        glob_pf.append(S.pooled_blend(vl, a_g, b_g))        # global on same val fold
    return S.pooled_blend(sw, aoof, boof), perfold, glob_pf, aoof, boof


def main():
    sw = S.assign_folds(S.load_stats())
    print(f'wells={len(sw)}  fold_well={np.bincount(sw.fold_well)}  fold_tw={np.bincount(sw.fold_tw)}')
    print('\n== baselines (in-sample) ==')
    print(f"  persistence={S.pooled_blend(sw,0,0):.4f}  PF={S.pooled_blend(sw,1,0):.4f}  KNN={S.pooled_blend(sw,0,1):.4f}")
    a, b = S.fit_global(sw); print(f"  global blend a={a:.3f} b={b:.3f} in-sample={S.pooled_blend(sw,a,b):.4f}")
    ao, bo = S.oracle_perwell(sw); print(f"  per-well LINEAR oracle (ceiling)={S.pooled_blend(sw,ao,bo):.4f}")

    def apply_glob(s, ab): return np.full(len(s), ab[0]), np.full(len(s), ab[1])
    print('\n== honest OOF: GLOBAL blend (the robust headline) ==')
    for fc in ['fold_well', 'fold_tw']:
        p, pf = S.honest_cv(sw, S.fit_global, apply_glob, fold_col=fc)
        print(f"  {fc}: OOF={p:.4f}  perfold={[round(x,3) for x in pf]}")

    for gates, tag in [(GATES4, 'gates4 (with knn_known_rmse)'), (GATES3, 'gates3 (drop knn_known_rmse)')]:
        print(f'\n== honest OOF: GATED-GBDT weights, lam=0.5, {tag} ==')
        for fc in ['fold_well', 'fold_tw']:
            p, pf, gpf, _, _ = honest_gated(sw, gates, lam=0.5, fold_col=fc)
            wins = sum(x < y for x, y in zip(pf, gpf))
            print(f"  {fc}: OOF={p:.4f}  (global same-fold OOF={S.pooled_blend(sw, *[np.full(len(sw),0)]*2) if False else ''}"
                  f")  beats-global folds={wins}/5")
            print(f"       gated perfold ={[round(x,3) for x in pf]}")
            print(f"       global perfold={[round(x,3) for x in gpf]}")

    # save canonical OOF weights for gates3 (production reference)
    p_w, _, _, aw, bw = honest_gated(sw, GATES3, lam=0.5, fold_col='fold_well')
    out = sw[['wid', 'n', 'fold_well', 'fold_tw']].copy(); out['a_oof'] = aw; out['b_oof'] = bw
    out.to_csv(os.path.join(os.path.dirname(__file__), 'oof_stack_final.csv'), index=False)
    print(f'\nsaved oof_stack_final.csv  (gates3 fold_well OOF pooled={p_w:.4f})')


if __name__ == '__main__':
    main()
