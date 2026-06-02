"""
exp019 — persistence/PF/KNN honest スタックの共通ハーネス。
キャッシュ(cache_preds.py 生成)を使い、固定 fold で全モデルを同一土俵で honest 評価する。

偏差空間: pred_TVT = last_val + a*d_pf + b*d_knn  (a=PF重み, b=KNN重み; a=1,b=0 は生PF, a=b=0 は persistence)
per-well 十分統計で任意の per-well 線形ブレンドの pooled SSE を厳密化:
  SSE_w(a_w,b_w) = a_w²Saa + b_w²Sbb + 2 a_w b_w Sab + 2 a_w Sae + 2 b_w Sbe + See

fold: 主指標 = well 5-fold(各井1グループ)、保守 = typewell_group 5-fold(同型井を同 fold に=リーク遮断,
  [[typewell dedup]] の鉄則)。両方を必ず併記する。

GBDT メタスタッカ(per-point)用: eval_oof_points で OOF d_pred -> pooled。fold は well_idx 経由で同一を使う。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WELL_STATS = os.path.join(HERE, 'cache_well_stats.csv')
POINTS = os.path.join(HERE, 'cache_points.npz')

GATE_FEATS = ['seed_std_max', 'knn_known_rmse', 'nbr_dist_meanK', 'gs_clean']
BASELINES = dict(persistence=15.9099, PF=11.0791, KNN=12.2919, global_shrink=10.5518,
                 oracle_best_of_3=7.5735, cloud_plane=9.98)


# ---------------- IO ----------------
def load_stats():
    return pd.read_csv(WELL_STATS)


def load_points():
    d = np.load(POINTS)
    return {k: d[k] for k in d.files}   # well_idx, d_pf, d_knn, d_true, md_since


# ---------------- folds (reproducible, no RNG) ----------------
def assign_folds(sw, k=5):
    """well fold: 各井を wid 昇順 rank の modulo で k 分割。
       typewell fold: typewell_group を group-rank modulo で k 分割し井が継承(同型井は同 fold)。"""
    sw = sw.copy()
    order = sw['wid'].rank(method='first').astype(int) - 1
    sw['fold_well'] = (order % k).values
    if 'typewell_group' in sw.columns and sw['typewell_group'].notna().any():
        g = sw['typewell_group'].fillna(-1)
        uniq = {v: i for i, v in enumerate(sorted(g.unique()))}
        grank = g.map(uniq)
        sw['fold_tw'] = (grank % k).values
    else:
        sw['fold_tw'] = sw['fold_well']
    return sw


# ---------------- pooled SSE for per-well linear blend ----------------
def pooled_blend(sw, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    sse = (a * a * sw['Saa'].values + b * b * sw['Sbb'].values + 2 * a * b * sw['Sab'].values
           + 2 * a * sw['Sae'].values + 2 * b * sw['Sbe'].values + sw['See'].values)
    return float(np.sqrt(sse.sum() / sw['n'].values.sum()))


def fit_global(sw):
    """最適スカラ (a,b): solve [ΣSaa ΣSab; ΣSab ΣSbb][a;b] = -[ΣSae; ΣSbe]."""
    A = np.array([[sw.Saa.sum(), sw.Sab.sum()], [sw.Sab.sum(), sw.Sbb.sum()]])
    c = -np.array([sw.Sae.sum(), sw.Sbe.sum()])
    ab = np.linalg.solve(A + 1e-6 * np.eye(2), c)
    return float(ab[0]), float(ab[1])


def oracle_perwell(sw, clip=(-0.5, 2.0)):
    """各井で自分の SSE 最小の (a_w,b_w)(per-well 線形ブレンドの天井, ラベル使用)。"""
    a = np.empty(len(sw)); b = np.empty(len(sw))
    for i in range(len(sw)):
        M = np.array([[sw.Saa.iloc[i], sw.Sab.iloc[i]], [sw.Sab.iloc[i], sw.Sbb.iloc[i]]])
        c = -np.array([sw.Sae.iloc[i], sw.Sbe.iloc[i]])
        try:
            ab = np.linalg.solve(M + 1e-3 * np.eye(2), c)
        except np.linalg.LinAlgError:
            ab = np.array([fit_global(sw)])
        a[i], b[i] = ab
    a = np.clip(a, *clip); b = np.clip(b, *clip)
    return a, b


# ---------------- gated linear blend (analytic, ridge) ----------------
def _phi(sw, feat_cols, mu, sd):
    Z = (sw[feat_cols].values - mu) / sd
    Z = np.nan_to_num(Z, nan=0.0)
    return np.column_stack([np.ones(len(sw)), Z])   # (n, d)


def fit_gated_linear(sw, feat_cols=GATE_FEATS, ridge=10.0):
    """a_w=θa·φ_w, b_w=θb·φ_w を pooled SSE 最小化(2d×2d 線形系, ridge 正則化)。
       φ は [1, standardized feats]。返り値 (params dict)。"""
    mu = sw[feat_cols].mean().values; sd = sw[feat_cols].std().values + 1e-9
    phi = _phi(sw, feat_cols, mu, sd)            # (n,d)
    d = phi.shape[1]
    Saa, Sbb, Sab = sw.Saa.values, sw.Sbb.values, sw.Sab.values
    Sae, Sbe = sw.Sae.values, sw.Sbe.values
    A = (phi.T * Saa) @ phi          # Σ Saa φφ^T
    B = (phi.T * Sab) @ phi
    C = (phi.T * Sbb) @ phi
    M = np.block([[A, B], [B, C]]) + ridge * np.eye(2 * d)
    rhs = -np.concatenate([(phi.T * Sae).sum(1) if False else phi.T @ Sae, phi.T @ Sbe])
    theta = np.linalg.solve(M, rhs)
    return dict(theta=theta, mu=mu, sd=sd, feat_cols=feat_cols, d=d)


def apply_gated_linear(sw, params, clip=(-0.5, 2.0)):
    phi = _phi(sw, params['feat_cols'], params['mu'], params['sd'])
    d = params['d']; theta = params['theta']
    a = phi @ theta[:d]; b = phi @ theta[d:]
    return np.clip(a, *clip), np.clip(b, *clip)


# ---------------- honest CV wrapper (sufficient-stats models) ----------------
def honest_cv(sw, fit_fn, apply_fn, fold_col='fold_well', k=5):
    """fit on train folds, predict (a,b) on val fold via sufficient stats. returns pooled OOF + per-fold."""
    aoof = np.empty(len(sw)); boof = np.empty(len(sw))
    perfold = []
    for f in range(k):
        val = sw[fold_col].values == f
        tr = ~val
        params = fit_fn(sw[tr].reset_index(drop=True))
        av, bv = apply_fn(sw[val].reset_index(drop=True), params)
        aoof[val] = av; boof[val] = bv
        perfold.append(pooled_blend(sw[val], av, bv))
    return pooled_blend(sw, aoof, boof), perfold


# ---------------- GBDT per-point OOF -> pooled ----------------
def eval_oof_points(pts, d_pred):
    """pts['d_true'] vs d_pred (per-point). pooled RMSE on TVT = sqrt(mean((d_pred-d_true)^2))."""
    e = d_pred - pts['d_true']
    return float(np.sqrt(np.mean(e * e)))


def fold_of_points(pts, sw, fold_col='fold_well'):
    """map each point's well_idx -> its fold."""
    fmap = sw[fold_col].values   # indexed by well_idx (== row order of cache_well_stats)
    return fmap[pts['well_idx']]


def print_baselines(sw):
    print('== baselines (pooled, 773) ==')
    print(f"  persistence={pooled_blend(sw,0,0):.4f}  PF(a1b0)={pooled_blend(sw,1,0):.4f}  "
          f"KNN(a0b1)={pooled_blend(sw,0,1):.4f}")
    a, b = fit_global(sw)
    print(f"  global linear blend a={a:.3f} b={b:.3f} -> {pooled_blend(sw,a,b):.4f}")
    ao, bo = oracle_perwell(sw)
    print(f"  per-well LINEAR oracle (a,b) -> {pooled_blend(sw,ao,bo):.4f}  (linear-blend ceiling)")
    print(f"  ref: oracle_best_of_3={BASELINES['oracle_best_of_3']}  cloud_plane={BASELINES['cloud_plane']}")


if __name__ == '__main__':
    sw = assign_folds(load_stats())
    print(f"wells={len(sw)}  cols ok. fold_well sizes={np.bincount(sw.fold_well)}  "
          f"fold_tw sizes={np.bincount(sw.fold_tw)}")
    print_baselines(sw)
