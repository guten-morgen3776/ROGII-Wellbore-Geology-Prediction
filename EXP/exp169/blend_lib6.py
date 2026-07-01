"""
exp169 — 6-arm ブレンド解析ライブラリ(exp168 blend_lib の後継)。

per_well6.csv の per-well 残差 Gram[6,6] を読み、**PF 再実行ゼロ**で
{base, combined, beam, selector, pers, uk} の任意 affine ブレンドの honest pooled RMSE を出す。

affine ブレンド(w: Σw=1, 実数)の残差は Σ_a w_a r_a なので
    SSE_well(w) = wᵀ G_well w        (真値非依存 = leak-free)
これで exp041 型 線形結合(pred=last+a·d_sel+b·d_uk = affine, w_pers=1-a-b)、
per-well oracle affine(Σw=1 制約 QP)、exp168 型 rescue gate が全て解析的に出る。

arm 不一致 dis_ab=√(D_ab/n)(D_ab=g_aa+g_bb-2g_ab=Σ(p_a-p_b)²)も真値相殺で leak-free。

ARM index: 0 base, 1 combined, 2 beam, 3 selector, 4 pers, 5 uk
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PER_WELL = os.path.join(HERE, 'per_well6.csv')
GRP_CSV = os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv')       # typewell_group
KDE_BANK = os.path.join(ROOT, 'EXP', 'exp149', 'dist_banks.npz')            # exp166/168 fold source

ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk']
NA = 6
IDX = {a: i for i, a in enumerate(ARMS)}
K = 5


def load(path=PER_WELL):
    df = pd.read_csv(path)
    W = len(df)
    wid = df['wid'].astype(str).values
    n = df['n'].astype(np.int64).values
    code = df['code'].astype(np.int64).values
    z_span = df['z_span'].astype(np.float64).values
    G = np.zeros((W, NA, NA), np.float64)
    for i in range(NA):
        for j in range(i, NA):
            v = df[f'g_{i}_{j}'].astype(np.float64).values
            G[:, i, j] = v
            G[:, j, i] = v
    se = np.stack([df[f'se_{a}'].astype(np.float64).values for a in ARMS], axis=1)  # (W,6)

    # typewell_group (leak-free, input-derived) for conservative group-fold
    grp = pd.read_csv(GRP_CSV)[['wid', 'typewell_group']]
    grp['wid'] = grp['wid'].astype(str)
    gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
    group = np.array([gmap.get(w, -1) for w in wid])

    # exp149 kde-bank fold (matches exp166/168 'fold' column)
    fold_bank = np.full(W, -1, np.int64)
    if os.path.exists(KDE_BANK):
        B = np.load(KDE_BANK, allow_pickle=True)
        w2f = {str(w): int(f) for w, f in zip(B['wells'], B['folds'])}
        fold_bank = np.array([w2f.get(w, -1) for w in wid], np.int64)

    return dict(wid=wid, n=n, code=code, z_span=z_span, group=group,
                fold_bank=fold_bank, G=G, se=se, W=W, Ntot=int(n.sum()), df=df)


# --------------------------------------------------------------------- folds
def make_folds(D, kind, seed=0):
    """kind: 'well'(seeded perm) / 'tw'(typewell-group rank-mod, conservative) / 'bank'(exp149)."""
    wid = D['wid']; W = len(wid)
    if kind == 'bank':
        return D['fold_bank'].copy()
    if kind == 'well':
        rng = np.random.default_rng(seed)
        perm = rng.permutation(W)
        f = np.zeros(W, np.int64)
        for i in range(W):
            f[perm[i]] = i % K
        return f
    # 'tw': group-rank modulo K (exp034/exp041 protocol)
    g = D['group']
    groups = sorted(set(int(x) for x in g))
    gfold = {gg: i % K for i, gg in enumerate(groups)}
    return np.array([gfold[int(x)] for x in g], np.int64)


# --------------------------------------------------------------------- pooled RMSE (affine)
def well_sse(G, w):
    """affine ブレンド SSE (要 Σw=1)。w:(NA,) 共通 or (W,NA) per-well → (W,)。"""
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)


def pooled(G, n, w):
    return float(np.sqrt(max(well_sse(G, w).sum(), 0.0) / n.sum()))


def arm_pooled(G, n, a):
    return float(np.sqrt(G[:, a, a].sum() / n.sum()))


def arm_well_rmse(G, n, a):
    return np.sqrt(G[:, a, a] / np.maximum(n, 1))


# --------------------------------------------------------------------- leak-free features
def dis(G, n, a, b):
    """arm a,b の per-well RMS 不一致 √(Σ(p_a-p_b)²/n) (leak-free)。(W,)"""
    Dab = G[:, a, a] + G[:, b, b] - 2 * G[:, a, b]
    return np.sqrt(np.maximum(Dab, 0) / np.maximum(n, 1))


def sdis(se, n, a, b):
    """arm a,b の平均符号差 (se_a-se_b)/n (leak-free)。(W,)"""
    return (se[:, a] - se[:, b]) / np.maximum(n, 1)


def leakfree_features(D):
    """全 arm ペアの dis/sdis + 総合 spread を dict で返す(全て leak-free)。"""
    G, n, se = D['G'], D['n'], D['se']
    feats = {}
    tot = np.zeros(len(n))
    for a in range(NA):
        for b in range(a + 1, NA):
            d = dis(G, n, a, b)
            feats[f'dis_{ARMS[a]}_{ARMS[b]}'] = d
            feats[f'sdis_{ARMS[a]}_{ARMS[b]}'] = sdis(se, n, a, b)
            tot += G[:, a, a] + G[:, b, b] - 2 * G[:, a, b]
    feats['spread_all'] = np.sqrt(np.maximum(tot, 0) / (NA * np.maximum(n, 1)))
    return feats


# --------------------------------------------------------------------- affine optimum (global)
def _box_affine_qp(Gs, Gr, k, lo, hi, wk_free):
    """min wᵀGs w s.t. 1ᵀw=1, lo<=w<=hi。multi-start SLSQP, 真の f で最良を選ぶ(robust)。"""
    from scipy.optimize import minimize
    lob = -1e9 if lo is None else lo
    hib = 1e9 if hi is None else hi
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0, 'jac': lambda w: np.ones(k)}]
    bnds = [(lob, hib)] * k

    def ftrue(w):
        return float(w @ Gs @ w)

    # feasible starts: clipped-free(renorm), uniform, 各頂点
    starts = []
    wc = np.clip(wk_free, lob, hib)
    if abs(wc.sum()) > 1e-9:
        starts.append(wc / wc.sum())
    starts.append(np.full(k, 1.0 / k))
    cands = [s for s in starts if lob - 1e-9 <= s.min() and s.max() <= hib + 1e-9]
    for w0 in starts:
        try:
            r = minimize(lambda w: float(w @ Gr @ w), w0, jac=lambda w: 2 * Gr @ w,
                         bounds=bnds, constraints=cons, method='SLSQP',
                         options={'maxiter': 500, 'ftol': 1e-12})
            w = r.x
            if lob - 1e-6 <= w.min() and w.max() <= hib + 1e-6 and abs(w.sum() - 1) < 1e-6:
                cands.append(w)
        except Exception:
            pass
    return min(cands, key=ftrue) if cands else np.full(k, 1.0 / k)


def global_affine(G, subset=None, lo=None, hi=None, ridge=1e-6):
    """全井共通の最適 affine 重み w(Σw=1)。
    subset=None で全 6 arm。box(lo,hi) 指定時は scipy QP、無指定は閉形式。
    返り: w(NA,)。使わない arm は 0。"""
    idx = list(range(NA)) if subset is None else [IDX[a] if isinstance(a, str) else a for a in subset]
    Gs = G[:, idx][:, :, idx].sum(axis=0)      # (k,k)
    k = len(idx)
    Gr = Gs + ridge * np.trace(Gs) / k * np.eye(k)
    one = np.ones(k)
    gi1 = np.linalg.solve(Gr, one)
    wk_free = gi1 / (one @ gi1)                       # 閉形式 free optimum
    if lo is None and hi is None:
        wk = wk_free
    else:
        wk = _box_affine_qp(Gs, Gr, k, lo, hi, wk_free)
    w = np.zeros(NA)
    for c, i in enumerate(idx):
        w[i] = wk[c]
    return w


def oracle_affine_well(Gw, subset_idx, lo=-0.5, hi=1.5, ridge=1e-8):
    """1 井の oracle affine 重み(Σw=1, box)。robust multi-start。"""
    idx = subset_idx
    Gs = Gw[np.ix_(idx, idx)]
    k = len(idx)
    Gr = Gs + ridge * (np.trace(Gs) / k + 1e-12) * np.eye(k)
    one = np.ones(k)
    wk_free = np.linalg.solve(Gr, one)
    wk_free = wk_free / (one @ wk_free)
    best = _box_affine_qp(Gs, Gr, k, lo, hi, wk_free)
    w = np.zeros(NA)
    for c, i in enumerate(idx):
        w[i] = best[c]
    return w


def oracle_affine(D, subset, lo=-0.5, hi=1.5):
    """per-well oracle affine ブレンドの pooled(truth を覗く天井)。返り (W,NA), pooled。"""
    G, n = D['G'], D['n']
    idx = [IDX[a] if isinstance(a, str) else a for a in subset]
    W = np.zeros((D['W'], NA))
    for i in range(D['W']):
        W[i] = oracle_affine_well(G[i], idx, lo, hi)
    return W, pooled(G, n, W)


# --------------------------------------------------------------------- PF-blend (exp168 2-blend)
# deploy 定数(exp168 deploy_params2.json, base+combined gate):
PFBLEND = dict(mu=1.4844, sigma=3.3104, alpha=0.15, tau=1.0)


def pfblend_g(D, p=PFBLEND):
    """exp168 2-blend の per-well ゲート g(base→combined 移行量)。leak-free。(W,)"""
    d = dis(D['G'], D['n'], IDX['base'], IDX['combined'])
    z = (d - p['mu']) / p['sigma']
    return np.clip(p['alpha'] * (z - p['tau']), 0.0, 1.0)


def pfblend_weights(D, p=PFBLEND):
    """PF-blend を atomic 6-arm の per-well affine 重み (W,NA) で表す:
    w = (1-g)*base + g*combined。他 arm 0。"""
    g = pfblend_g(D, p)
    W = np.zeros((D['W'], NA))
    W[:, IDX['base']] = 1.0 - g
    W[:, IDX['combined']] = g
    return W


def pfblend_pooled(D, p=PFBLEND):
    return pooled(D['G'], D['n'], pfblend_weights(D, p))


# --------------------------------------------------------------------- strata report
def strata(D, w_or_W, base_rmse_ref=None):
    """base PF 難易度層別に per-well RMSE を集計。w_or_W: 共通 or per-well 重み。"""
    G, n = D['G'], D['n']
    br = arm_well_rmse(G, n, IDX['base'])   # base per-well RMSE で層を定義
    sse = well_sse(G, w_or_W)
    bins = [(0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)]
    names = ['<8', '8-12', '12-18', '18-30', '>30']
    out = []
    for (lo, hi), nm in zip(bins, names):
        m = (br >= lo) & (br < hi)
        if m.sum() == 0:
            out.append((nm, 0, np.nan)); continue
        out.append((nm, int(m.sum()), float(np.sqrt(sse[m].sum() / n[m].sum()))))
    return out


if __name__ == '__main__':
    D = load()
    print(f'wells={D["W"]}  pts={D["Ntot"]}')
    for a in range(NA):
        print(f'  {ARMS[a]:9s} pooled={arm_pooled(D["G"], D["n"], a):.4f}')
    print(f'PF-blend(exp168 2-blend) pooled = {pfblend_pooled(D):.4f}')
