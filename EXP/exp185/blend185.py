"""
exp185 — 純favorable 3アーム(pf=exp169C / gbdt=UK抜き / cnn=exp176)の per-well 重み配分ブレンド harness。

全て exp034 canonical 773井/3,783,989点(delta=pred−last)整列。leak-free per-well 特徴で well ごとに
重みを使い分けるゲート(exp041 diffuse / exp168 disagreement / 大域affine / oracle天井)を honest tw-fold CV で評価。

gate は真値を「回帰の target(oracle affine)」にのみ使い、deploy 予測は leak-free 特徴からの GBDT 予測 → λ縮小
(exp041 recipe, [[exp119]] surface リーク回避=CONSIST系のみ)。honest CV は fold-refit。
"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
E178 = os.path.join(ROOT, 'EXP', 'exp178')
ARM_CACHE = os.path.join(E178, 'arm_cache')
ARMS = ['pf', 'gbdt', 'cnn']
GBDT_KW = dict(max_depth=3, max_leaf_nodes=15, learning_rate=0.05, max_iter=250,
               l2_regularization=1.0, min_samples_leaf=25, random_state=0)   # exp041 gate regressor
LAMBDAS = [0.0, 0.2, 0.3, 0.5, 0.7, 1.0]
BOX = (-0.5, 1.5)


def load_arms():
    z = np.load(os.path.join(E178, 'arms178.npz'), allow_pickle=True)
    well = z['well'].astype(str); target = z['target'].astype(np.float64); N = len(well)
    A = {'pf': z['pf'].astype(np.float64), 'cnn': z['cnn'].astype(np.float64)}
    g = os.path.join(HERE, 'gbdt_nouk_aug49.npz')   # best gbdt(aug49_default 9.0401); oof.npz は build で上書きされ得る
    if not os.path.exists(g):
        g = os.path.join(HERE, 'gbdt_nouk_oof.npz')
    if os.path.exists(g):
        zg = np.load(g, allow_pickle=True)
        assert np.array_equal(zg['well'].astype(str), well), 'gbdt well mismatch'
        A['gbdt'] = zg['d_gbdt'].astype(np.float64); src = f"gbdt_nouk({str(zg['config'])})"
    else:
        A['gbdt'] = np.load(os.path.join(ROOT, 'EXP', 'exp170', 'oof_top30+pf.npz'))['d_sub1'].astype(np.float64)
        src = 'PROXY oof_top30+pf(UK抜き)'
    # pf seed_std (leak-free confidence) from arm_cache; z_span per well
    print(f'[arms] pf=exp169C, gbdt={src}, cnn=exp176', flush=True)
    return well, target, A, N


def per_well(well, target, A):
    """per-well: n, Gram(3,3), delta moments(dm/dam/ds), z_span, seedstd → leak-free feats + folds。"""
    df = pd.DataFrame({'wid': well}); codes, uniq = pd.factorize(df['wid'], sort=False)
    W = len(uniq); K = 3
    n = np.zeros(W); np.add.at(n, codes, 1.0)
    R = np.column_stack([A[a] - target for a in ARMS])           # residuals (N,3)
    D = np.column_stack([A[a] for a in ARMS])                    # deltas (pred-last) (N,3)
    G = np.zeros((W, K, K))
    for a in range(K):
        for b in range(a, K):
            acc = np.zeros(W); np.add.at(acc, codes, R[:, a] * R[:, b]); G[:, a, b] = acc; G[:, b, a] = acc
    dm = np.zeros((W, K)); dam = np.zeros((W, K)); dss = np.zeros((W, K))
    for a in range(K):
        s = np.zeros(W); np.add.at(s, codes, D[:, a]); dm[:, a] = s / n
        s2 = np.zeros(W); np.add.at(s2, codes, D[:, a] ** 2); dss[:, a] = np.sqrt(np.maximum(s2 / n - dm[:, a] ** 2, 0))
        sa = np.zeros(W); np.add.at(sa, codes, np.abs(D[:, a])); dam[:, a] = sa / n
    # pf seed_std per well (arm_cache) + z_span
    seedstd = np.zeros(W); zspan = np.zeros(W)
    z34 = np.load(os.path.join(ROOT, 'EXP', 'exp034', 'exp034_components.npz'), allow_pickle=True)
    sss = z34['sel_seed_std'].astype(np.float64)
    ss = np.zeros(W); np.add.at(ss, codes, sss); seedstd = ss / n
    # z_span from baseline_cache dz
    bc = np.load(os.path.join(ROOT, 'EXP', 'exp119', 'baseline_cache.npz'), allow_pickle=True)
    dz = bc['dz'].astype(np.float64)
    zmin = np.full(W, 1e9); zmax = np.full(W, -1e9)
    np.minimum.at(zmin, codes, dz); np.maximum.at(zmax, codes, dz); zspan = zmax - zmin
    return dict(wid=np.asarray(uniq, str), n=n, G=G, dm=dm, dam=dam, ds=dss, seedstd=seedstd, zspan=zspan, W=W)


def leakfree_X(P):
    """per-well leak-free 特徴行列(dis pairs / dm/dam/ds / seedstd / zspan)。"""
    G, n = P['G'], P['n']; feats = []; names = []
    for a in range(3):
        for b in range(a + 1, 3):
            dis = np.sqrt(np.maximum(G[:, a, a] + G[:, b, b] - 2 * G[:, a, b], 0) / n)
            feats.append(dis); names.append(f'dis_{ARMS[a]}_{ARMS[b]}')
    for a in range(3):
        feats += [P['dm'][:, a], P['dam'][:, a], P['ds'][:, a]]
        names += [f'dm_{ARMS[a]}', f'dam_{ARMS[a]}', f'ds_{ARMS[a]}']
    feats += [P['seedstd'], P['zspan']]; names += ['seedstd', 'zspan']
    return np.column_stack(feats), names


def tw_folds(wid, K=5):
    grp = pd.read_csv(os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv'))[['wid', 'typewell_group']]
    grp['wid'] = grp['wid'].astype(str); gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
    g = np.array([gmap.get(w, -1) for w in wid]); groups = sorted(set(int(x) for x in g))
    gf = {gg: i % K for i, gg in enumerate(groups)}
    return np.array([gf[int(x)] for x in g]), g


def sse_w(G, w):
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)


def pooled(G, n, w):
    return float(np.sqrt(max(sse_w(G, w).sum(), 0) / n.sum()))


def global_affine(G, lo=BOX[0], hi=BOX[1]):
    Gs = G.sum(0); k = 3; cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]
    bnds = [(lo, hi)] * k
    try:
        seed = np.linalg.solve(Gs + 1e-8 * np.eye(k), np.ones(k)); seed = seed / seed.sum()
    except Exception:
        seed = np.full(k, 1 / k)
    best = None
    for w0 in [np.clip(seed, lo, hi), np.full(k, 1 / k)]:
        w0 = w0 / w0.sum()
        r = minimize(lambda w: float(w @ Gs @ w), w0, bounds=bnds, constraints=cons, method='SLSQP',
                     options=dict(maxiter=500, ftol=1e-13))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def oracle_w(Gw, lo=BOX[0], hi=BOX[1]):
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]; bnds = [(lo, hi)] * 3
    try:
        seed = np.linalg.solve(Gw + 1e-8 * np.eye(3), np.ones(3)); seed = seed / seed.sum()
    except Exception:
        seed = np.full(3, 1 / 3)
    r = minimize(lambda w: float(w @ Gw @ w), np.clip(seed, lo, hi) / max(np.clip(seed, lo, hi).sum(), 1e-9),
                 bounds=bnds, constraints=cons, method='SLSQP', options=dict(maxiter=500, ftol=1e-13))
    return r.x


def eval_global(P, fold):
    """fold-refit 大域affine honest CV。"""
    W = P['W']; Wt = np.zeros((W, 3)); G = P['G']
    for f in range(5):
        tr = fold != f
        Wt[fold == f] = global_affine(G[tr])
    return pooled(G, P['n'], Wt), Wt


def gate041_weights(P, X, fold, lam, Wor, cols=None):
    """exp041 gate: per-well oracle affine → HGB回帰(leak-free X)→ λ縮小 → **Σw=1 に正規化**。
    ★正規化必須: 各重みを独立回帰すると Σ≠1 になり Gram恒等式(wᵀGw=Σresid²)が破れる(=CV楽観バグ)。
    正規化で proper affine blend(Σ=1)にすると Gram=per-point 一致。fold-refit で honest。"""
    W = P['W']; G, n = P['G'], P['n']
    Xs = X if cols is None else X[:, cols]
    Wp = np.zeros((W, 3))
    for f in range(5):
        tr = fold != f; te = fold == f
        gw = global_affine(G[tr])
        for a in range(3):
            m = HistGradientBoostingRegressor(**GBDT_KW).fit(Xs[tr], Wor[tr, a], sample_weight=n[tr])
            Wp[te, a] = gw[a] + lam * (m.predict(Xs[te]) - gw[a])
    Wp = Wp / Wp.sum(axis=1, keepdims=True)   # ★ Σw=1 に正規化(affine保証)
    return Wp


def eval_gate041(P, X, fold, lam, Wor=None):
    """exp041 gate honest CV(正規化済 Σw=1)。"""
    if Wor is None:
        Wor = np.zeros((P['W'], 3))
        for i in range(P['W']):
            Wor[i] = oracle_w(P['G'][i])
    Wp = gate041_weights(P, X, fold, lam, Wor)
    return pooled(P['G'], P['n'], Wp), Wp


def eval_gate168(P, fold, alpha, tau, a_anchor, a_from, a_to):
    """exp168 disagreement gate: dis(anchor,from)で g=clip(α(z−τ),0,1) → w=(1−g)anchor + g·to。fold-refit標準化。"""
    G, n = P['G'], P['n']; W = P['W']
    dis = np.sqrt(np.maximum(G[:, a_anchor, a_anchor] + G[:, a_from, a_from] - 2 * G[:, a_anchor, a_from], 0) / n)
    Wp = np.zeros((W, 3))
    for f in range(5):
        tr = fold != f; te = fold == f
        mu, sd = dis[tr].mean(), dis[tr].std() + 1e-9
        z = (dis[te] - mu) / sd; g = np.clip(alpha * (z - tau), 0, 1)
        Wp[te, a_anchor] += 1 - g; Wp[te, a_to] += g
    return pooled(G, n, Wp), Wp


if __name__ == '__main__':
    t0 = time.time()
    well, target, A, N = load_arms()
    print('standalone:', {a: round(float(np.sqrt(np.mean((A[a] - target) ** 2))), 4) for a in ARMS}, flush=True)
    P = per_well(well, target, A)
    X, names = leakfree_X(P)
    fold, grp = tw_folds(P['wid'])
    print(f'[per-well] W={P["W"]} feats={len(names)} ({time.time()-t0:.0f}s)', flush=True)

    ga = global_affine(P['G']); print('global affine w=', dict(zip(ARMS, np.round(ga, 3))),
                                       'in-sample=', round(pooled(P['G'], P['n'], ga), 4))
    cvg, _ = eval_global(P, fold); print(f'global affine honest CV = {cvg:.4f}')
    Wor = np.zeros((P['W'], 3))
    for i in range(P['W']):
        Wor[i] = oracle_w(P['G'][i])
    print(f'oracle ceiling (truth) = {pooled(P["G"], P["n"], Wor):.4f}')
    print('\n=== exp041 diffuse gate (λ sweep, honest tw CV) ===')
    for lam in LAMBDAS:
        cv, _ = eval_gate041(P, X, fold, lam)
        print(f'  λ={lam}: honest CV = {cv:.4f}')
    print(f'\ndone ({time.time()-t0:.0f}s)')
