"""
exp185 — UK抜きGBDT アーム構築(特徴洗練 + 軽チューニング)。robust fixed-iter tw-fold OOF。

exp170 aug_top50 − uk117_d(49特徴, 全て PF/parquet/e70 = favorable)。uk117 除去後は importance 再ランク
(pf_combined_d が rank1 になる)→ top-K 刈込 + HGB 軽tune。early-stop の runaway 回避のため **固定 max_iter**
(ballpark 300iter で aug49=8.98 実測)。各config OOF を逐次保存(crash耐性)。

  EXP/exp008/.venv/bin/python EXP/exp185/build_gbdt_nouk.py   (alone, ~15min)
出力: gbdt_nouk_oof.npz(best), gbdt_nouk_configs.csv
"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp071'))
import exp071_run as E   # HGB_KW, PP, apply_pp, build_exp041_oof

PARQUET = os.path.join(ROOT, 'EXP', 'exp170', 'exp170_train_aug50.parquet')
MAXIT = 300


def oof_fixed(X, y, fold, hgb, maxit=MAXIT):
    """tw-fold 固定iter honest OOF(test fold は学習に含めない)。"""
    oof = np.zeros(len(y))
    for f in range(5):
        tr = fold != f; te = fold == f
        m = HistGradientBoostingRegressor(max_iter=maxit, **hgb).fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return oof


def main():
    t0 = time.time()
    df = pd.read_parquet(PARQUET)
    y = df['target'].to_numpy(np.float64); well = df['well'].to_numpy().astype(str)
    md = df['md_since'].to_numpy(np.float64); pfd = df['pf_ancc_delta'].to_numpy(np.float64)
    _, _, group_map, fmap_tw, _ = E.build_exp041_oof()
    fold = np.array([fmap_tw[w] for w in well])
    feats49 = [c for c in df.columns if c not in ('well', 'id', 'target', 'last_known_tvt', 'uk117_d')]
    print(f'[setup] {len(df)} pts, 49 UK-free feats ({time.time()-t0:.0f}s)', flush=True)

    # perm importance re-rank (uk117 除去後)
    rng = np.random.default_rng(0)
    tr0 = rng.choice(np.where(fold != 0)[0], 800_000, replace=False)
    ev0 = rng.choice(np.where(fold == 0)[0], 150_000, replace=False)
    Xall = df[feats49].to_numpy(np.float32)
    m0 = HistGradientBoostingRegressor(max_iter=MAXIT, **E.HGB_KW).fit(Xall[tr0], y[tr0])
    r = permutation_importance(m0, Xall[ev0], y[ev0], n_repeats=5, random_state=0, n_jobs=4)
    order = np.argsort(r.importances_mean)[::-1]
    ranked = [feats49[i] for i in order]
    print(f'[perm] top8: {[(f, round(float(r.importances_mean[order][k]),4)) for k,f in enumerate(ranked[:8])]} ({time.time()-t0:.0f}s)', flush=True)

    HGB_A = dict(E.HGB_KW)
    HGB_B = dict(E.HGB_KW); HGB_B.update(max_leaf_nodes=127, min_samples_leaf=20)
    configs = [('aug49_default', feats49, HGB_A), ('top40', ranked[:40], HGB_A),
               ('top30', ranked[:30], HGB_A), ('aug49_richer', feats49, HGB_B)]
    rows = []; best = None
    for name, feats, hgb in configs:
        tc = time.time()
        raw = oof_fixed(df[feats].to_numpy(np.float32), y, fold, hgb)
        d = E.apply_pp(md, raw, pfd, **E.PP)
        rmse = float(np.sqrt(np.mean((d - y) ** 2)))
        rows.append(dict(config=name, nfeat=len(feats), rmse_pp=rmse, rmse_raw=float(np.sqrt(np.mean((raw - y) ** 2)))))
        pd.DataFrame(rows).to_csv(os.path.join(HERE, 'gbdt_nouk_configs.csv'), index=False)
        print(f'[cfg] {name:14s} nf={len(feats)} pooled(pp)={rmse:.4f} ({time.time()-tc:.0f}s)', flush=True)
        if best is None or rmse < best[1]:
            best = (name, rmse, d, feats)
            np.savez(os.path.join(HERE, 'gbdt_nouk_oof.npz'),
                     d_gbdt=best[2].astype(np.float32), well=well, target=y.astype(np.float32),
                     config=best[0], feats=np.array(best[3]))
    print(f'\n=== BEST: {best[0]} pooled(pp)={best[1]:.4f} ({len(best[3])} feats) === ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
