"""
exp194 — per-well ブレンド解析の土台ライブラリ。

土台 = exp178 の 3アーム(pf/hgb/cnn)+pers を per-well 残差 Gram G(W,4,4) に集約
(blend178.assemble_arms / build_gram を再利用, exp034 canonical 3,783,989点/773井)。
per-well 重み w(W,4) の honest CV は wᵀG_well w の pooled RMSE で **PF/CNN 再実行ゼロ**で出る
(exp168 と同じ leak-free Gram トリック)。

ここで足すもの:
  - fold(exp166 typewell 5-fold, wid keyed)= gate を nested OOF で honest 評価するため。
  - geometry(exp119 baseline_cache: md_since / dz / group)= projection と gate 特徴。
  - leak-free per-well 特徴(arm 不一致 dis_ab, spread, 幾何)= 真値非依存 → gate に使える。
  - affine QP(Σw=1, 任意 box)= per-well oracle と global 最適の解。

ARM index: 0 pf(exp169C) / 1 hgb(exp170) / 2 cnn(exp176) / 3 pers(delta=0, de-shrink 用ダミー)
  pers arm の delta は 0 なので予測には効かないが、residual = -target なので Σw=1 を保ちつつ
  pf/hgb/cnn の重み和を >1(de-shrink)にできる bookkeeping arm。
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp178'))
sys.path.insert(0, os.path.join(ROOT, 'EXP', 'exp094'))
import blend178 as BL
import postproc  # exp094 projection

ARM = BL.ARM_NAMES          # ['pf','hgb','cnn','pers']
K = len(ARM)
REAL = [0, 1, 2]            # 実アーム(pers 除く)
# exp178 balanced deploy weights(README 操作点表)
W_BALANCED = np.array([0.374, 0.418, 0.308, -0.10])
PROJ_DEG, PROJ_RAW_W = 4, 0.30   # exp178 最終 projection


# --------------------------------------------------------------------------- load
def load(force=False):
    """全データを1つの dict に。arms / Gram / fold / geom / features。"""
    A = BL.assemble_arms(force=force)
    well = A['well']; target = A['target']
    G, n, wid = BL.build_gram(A)               # (W,4,4),(W,),(W,)
    W = len(wid)

    # fold(exp166 per_well.csv, typewell 5-fold)を wid 順に整列
    pw = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp166', 'per_well.csv'))
    pw['wid'] = pw['wid'].astype(str)
    fmap = dict(zip(pw['wid'], pw['fold'].astype(int)))
    fold = np.array([fmap[w] for w in wid], dtype=int)

    # geometry(exp119 baseline_cache)は arms178 と同一 point 順
    bc = np.load(os.path.join(ROOT, 'EXP', 'exp119', 'baseline_cache.npz'), allow_pickle=True)
    assert np.array_equal(bc['well'].astype(str), well), 'baseline_cache misaligned'
    geom = dict(well=well, md_since=bc['md_since'].astype(np.float64),
                dz=bc['dz'].astype(np.float64), group=bc['group'].astype(str))
    # per-well group(typewell 参照井 id)
    gmap = pd.DataFrame({'wid': well, 'grp': geom['group']}).drop_duplicates('wid').set_index('wid')['grp']
    grp = np.array([gmap[w] for w in wid])

    feats = leakfree_features(G, n, wid, geom, well)
    return dict(A=A, well=well, target=target, G=G, n=n, wid=wid, W=W,
                fold=fold, geom=geom, grp=grp, feats=feats, Ntot=int(n.sum()))


# ------------------------------------------------------------------ leak-free 特徴
def leakfree_features(G, n, wid, geom, well):
    """per-well 真値非依存の特徴 dict(W,)。gate の入力に使える。

    dis_ab  = sqrt((g_aa+g_bb-2g_ab)/n) = arm a,b の RMS 不一致(真値相殺=leak-free)。
    spread3 = 3実アームの総合不一致。
    幾何    = n(eval点数), z_span, md_span, |dz| 統計(PS からの経路長・傾き)。
    """
    nn = np.maximum(n, 1.0)
    f = {}
    pairs = [(0, 1), (0, 2), (1, 2)]   # pf-hgb, pf-cnn, hgb-cnn
    tot = np.zeros(len(nn))
    for a, b in pairs:
        Dab = np.maximum(G[:, a, a] + G[:, b, b] - 2 * G[:, a, b], 0.0)
        f[f'dis_{ARM[a]}_{ARM[b]}'] = np.sqrt(Dab / nn)
        tot += Dab
    f['spread3'] = np.sqrt(tot / (3 * nn))
    # 各実アームの self-RMS(=√(g_aa/n)。真値含むが「その井でどの arm が荒れるか」= gate 入力可否は
    #   議論あり → 既定は使わない。leak監査で明示的に分ける)
    for a in REAL:
        f[f'rms_{ARM[a]}'] = np.sqrt(G[:, a, a] / nn)

    # 幾何(per-well)
    dfg = pd.DataFrame({'wid': well, 'md': geom['md_since'], 'dz': geom['dz']})
    g = dfg.groupby('wid', sort=False)
    md_span = g['md'].max() - g['md'].min()
    absdz_mean = g['dz'].apply(lambda x: np.abs(x).mean())
    dz_std = g['dz'].std()
    idx = pd.Index(wid)
    f['n_eval'] = n.astype(np.float64)
    f['md_span'] = md_span.reindex(idx).values
    f['absdz_mean'] = absdz_mean.reindex(idx).values
    f['dz_std'] = dz_std.reindex(idx).fillna(0.0).values
    return f


# ------------------------------------------------------------------------- 評価
def pooled_rmse(G, n, w):
    """w: (K,) 共通 or (W,K) per-well。honest pooled RMSE(raw, projection 前)。"""
    w = np.asarray(w, float)
    if w.ndim == 1:
        sse = np.einsum('a,wab,b->w', w, G, w)
    else:
        sse = np.einsum('wa,wab,wb->w', w, G, w)
    return float(np.sqrt(sse.sum() / n.sum())), sse


def project_cv(D, w):
    """per-well 重み w(K,) or (W,K) を per-point delta に展開 → exp094 projection → 実測 CV。
    projection は非線形なので Gram では測れない。ブレンド後 delta に1回だけ適用(exp178 手順)。"""
    A = D['A']; arms = A['arms']; target = A['target']; well = A['well']
    w = np.asarray(w, float)
    if w.ndim == 1:
        blend = sum(w[i] * arms[a] for i, a in enumerate(ARM))
    else:
        # per-well 重みを point に broadcast
        wmap = {D['wid'][j]: w[j] for j in range(D['W'])}
        Wp = np.array([wmap[x] for x in well])          # (N,K)
        blend = sum(Wp[:, i] * arms[a] for i, a in enumerate(ARM))
    bl = postproc.projection(blend, D['geom']['well'], D['geom']['md_since'],
                             D['geom']['dz'], deg=PROJ_DEG, raw_w=PROJ_RAW_W)
    resid = bl - target
    cv = float(np.sqrt((resid ** 2).sum() / len(resid)))
    d = pd.DataFrame({'wid': well, 's': resid ** 2})
    sse = d.groupby('wid', sort=False)['s'].sum().reindex(pd.Index(D['wid'])).values
    return cv, sse


# --------------------------------------------------------------------- QP solvers
def simplex_qp(Gw, ridge=1e-10, n_restart=4):
    """min wᵀGw w s.t. w>=0, Σw=1(凸)。blend_lib と同一(頂点/重心も候補)。"""
    from scipy.optimize import minimize
    k = Gw.shape[0]
    Gr = Gw + ridge * np.eye(k)
    f_true = lambda w: float(w @ Gw @ w)
    f = lambda w: float(w @ Gr @ w); jac = lambda w: 2 * Gr @ w
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0, 'jac': lambda w: np.ones(k)}]
    bnds = [(0.0, 1.0)] * k
    cands, inits = [], [np.full(k, 1.0 / k)]
    for a in range(k):
        e = np.zeros(k); e[a] = 1.0; inits.append(e); cands.append(e)
    cands.append(np.full(k, 1.0 / k))
    for w0 in inits[:1 + n_restart]:
        try:
            r = minimize(f, w0, jac=jac, bounds=bnds, constraints=cons,
                         method='SLSQP', options={'maxiter': 300, 'ftol': 1e-13})
            if r.success:
                w = np.clip(r.x, 0, None); s = w.sum()
                if s > 0:
                    cands.append(w / s)
        except Exception:
            pass
    return min(cands, key=f_true)


def affine_qp(Gw, bounds=None, ridge=1e-9):
    """min wᵀGw w s.t. Σw=1, 任意 box bounds(既定 pers∈[-0.5,0], real∈[-0.2,1.3])。
    bounds なしなら閉形式 w*=G⁻¹1/(1ᵀG⁻¹1)。box ありは SLSQP。"""
    k = Gw.shape[0]
    Gr = Gw + ridge * np.eye(k)
    if bounds is None:
        bounds = [(-0.2, 1.3)] * 3 + [(-0.5, 0.0)]      # real: de-shrink許容 / pers: 非正
    from scipy.optimize import minimize
    f = lambda w: float(w @ Gw @ w); jac = lambda w: 2 * Gr @ w
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0, 'jac': lambda w: np.ones(k)}]
    # 閉形式解を初期値に
    try:
        inv1 = np.linalg.solve(Gr, np.ones(k)); w_cf = inv1 / inv1.sum()
    except Exception:
        w_cf = np.full(k, 1.0 / k)
    best = None
    for w0 in [w_cf, np.array([0.34, 0.38, 0.28, 0.0]), np.full(k, 1.0 / k)]:
        try:
            r = minimize(f, w0, jac=jac, bounds=bounds, constraints=cons,
                         method='SLSQP', options={'maxiter': 500, 'ftol': 1e-14})
            if r.success and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            pass
    return best.x if best is not None else w_cf


if __name__ == '__main__':
    D = load()
    print(f'wells={D["W"]}  pts={D["Ntot"]}  folds={sorted(set(D["fold"].tolist()))}')
    for i, a in enumerate(ARM):
        e = np.zeros(K); e[i] = 1.0
        cv, _ = pooled_rmse(D['G'], D['n'], e)
        print(f'  {a:6s} standalone CV={cv:.4f}')
    cv_bal, _ = pooled_rmse(D['G'], D['n'], W_BALANCED)
    print(f'  exp178 balanced (raw) CV={cv_bal:.4f}')
    print('  feats:', list(D['feats'].keys()))
