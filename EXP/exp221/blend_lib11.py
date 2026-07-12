"""
exp221 — 11-arm ブレンド解析ライブラリ(exp219 blend_lib の後継 + k16=exp195 追加)。

per_well11.csv の per-well 残差 Gram[11,11] を読み、PF 再実行ゼロで
{base, combined, beam, selector, pers, uk, stiff, selector_decorr, cseg, selector_cseg, k16}
の任意 affine ブレンドの honest pooled RMSE を出す(SSE_well=wᵀG_well w, Σw=1, 真値相殺=leak-free)。

追加 arm(exp219 の 10 arm に対し):
  10 k16 = exp195 K16-spline+kernel kNN(nested-LOO κ, honest 9.7766)= 崩壊井救済の新候補(UK 差替)。

核心 = exp219 winner の rescue(UK)を k16 に差し替えて honest CV 比較:
  anchor  = 0.65·selector_decorr + 0.35·cseg           (exp219 winner S1, 不変)
  gate    = dis(decorr,combined) = dis_w(0.65base+0.35stiff, combined)  (不変)
  rescue  : onehot('uk')  →  onehot('k16')  or  (1-β)uk + β·k16
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PER_WELL = os.path.join(HERE, 'per_well11.csv')
GRP_CSV = os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv')
KDE_BANK = os.path.join(ROOT, 'EXP', 'exp149', 'dist_banks.npz')

ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff',
        'selector_decorr', 'cseg', 'selector_cseg', 'k16']
NA = len(ARMS)
IDX = {a: i for i, a in enumerate(ARMS)}
DECORR_R = 0.35    # exp211 decorr = 0.65 base + 0.35 stiff
LAM_CSEG = 0.35    # exp219 winner anchor = 0.65 selector_decorr + 0.35 cseg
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
    se = np.stack([df[f'se_{a}'].astype(np.float64).values for a in ARMS], axis=1)

    grp = pd.read_csv(GRP_CSV)[['wid', 'typewell_group']]
    grp['wid'] = grp['wid'].astype(str)
    gmap = dict(zip(grp.wid, grp.typewell_group.fillna(-1).astype(int)))
    group = np.array([gmap.get(w, -1) for w in wid])

    fold_bank = np.full(W, -1, np.int64)
    if os.path.exists(KDE_BANK):
        B = np.load(KDE_BANK, allow_pickle=True)
        w2f = {str(w): int(f) for w, f in zip(B['wells'], B['folds'])}
        fold_bank = np.array([w2f.get(w, -1) for w in wid], np.int64)

    return dict(wid=wid, n=n, code=code, z_span=z_span, group=group,
                fold_bank=fold_bank, G=G, se=se, W=W, Ntot=int(n.sum()), df=df)


# --------------------------------------------------------------------- folds
def make_folds(D, kind, seed=0):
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
    g = D['group']
    groups = sorted(set(int(x) for x in g))
    gfold = {gg: i % K for i, gg in enumerate(groups)}
    return np.array([gfold[int(x)] for x in g], np.int64)


# --------------------------------------------------------------------- pooled RMSE (affine)
def well_sse(G, w):
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)


def pooled(G, n, w):
    return float(np.sqrt(max(well_sse(G, w).sum(), 0.0) / n.sum()))


def arm_pooled(G, n, a):
    return float(np.sqrt(G[:, a, a].sum() / n.sum()))


def arm_well_rmse(G, n, a):
    return np.sqrt(G[:, a, a] / np.maximum(n, 1))


# --------------------------------------------------------------------- arm-vector helpers
def onehot(name):
    w = np.zeros(NA); w[IDX[name]] = 1.0
    return w


def decorr_vec(r_s):
    """decorr blend = (1-r_s)*base + r_s*stiff。"""
    w = np.zeros(NA)
    w[IDX['base']] = 1.0 - r_s
    w[IDX['stiff']] = r_s
    return w


def exp219_anchor(lam=LAM_CSEG):
    """exp219 winner anchor = (1-lam)*selector_decorr + lam*cseg。"""
    return (1.0 - lam) * onehot('selector_decorr') + lam * onehot('cseg')


def winner_sig(D):
    """exp219/exp211 winner の崩壊 gate 信号 = dis(decorr, combined)(leak-free)。"""
    return dis_w(D['G'], D['n'], decorr_vec(DECORR_R), onehot('combined'))


def rescue_mix(beta):
    """rescue = (1-beta)*uk + beta*k16。beta=0=UK(exp219), beta=1=exp195 全面救済。"""
    return (1.0 - beta) * onehot('uk') + beta * onehot('k16')


# --------------------------------------------------------------------- leak-free features
def dis(G, n, a, b):
    Dab = G[:, a, a] + G[:, b, b] - 2 * G[:, a, b]
    return np.sqrt(np.maximum(Dab, 0) / np.maximum(n, 1))


def dis_w(G, n, wa, wb):
    d = wa - wb
    Dab = np.einsum('a,wab,b->w', d, G, d)
    return np.sqrt(np.maximum(Dab, 0) / np.maximum(n, 1))


# --------------------------------------------------------------------- affine optimum (global)
def _box_affine_qp(Gs, Gr, k, lo, hi, wk_free):
    from scipy.optimize import minimize
    lob = -1e9 if lo is None else lo
    hib = 1e9 if hi is None else hi
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0, 'jac': lambda w: np.ones(k)}]
    bnds = [(lob, hib)] * k

    def ftrue(w):
        return float(w @ Gs @ w)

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
    idx = list(range(NA)) if subset is None else [IDX[a] if isinstance(a, str) else a for a in subset]
    Gs = G[:, idx][:, :, idx].sum(axis=0)
    k = len(idx)
    Gr = Gs + ridge * np.trace(Gs) / k * np.eye(k)
    one = np.ones(k)
    gi1 = np.linalg.solve(Gr, one)
    wk_free = gi1 / (one @ gi1)
    if lo is None and hi is None:
        wk = wk_free
    else:
        wk = _box_affine_qp(Gs, Gr, k, lo, hi, wk_free)
    w = np.zeros(NA)
    for c, i in enumerate(idx):
        w[i] = wk[c]
    return w


# --------------------------------------------------------------------- rescue-gate OOF (exp211/exp219 winner 型)
def rescue_oof(D, sig, anchor_w, rescue_w, alpha, folds, tau=1.0):
    """anchor + gate rescue の OOF pooled(exp211/exp219 winner と同一手順)。
    anchor_w/rescue_w: (NA,) 共通 or (W,NA) per-well。返り (pooled, sse(W,), g(W,))。"""
    G, n = D['G'], D['n']
    sse = np.zeros(D['W']); gall = np.zeros(D['W'])
    for te in sorted(set(folds.tolist())):
        tr = folds != te; teM = folds == te
        mu = sig[tr].mean(); sd = sig[tr].std() + 1e-9
        z = (sig[teM] - mu) / sd; g = np.clip(alpha * (z - tau), 0, 1)
        aw = anchor_w[teM] if anchor_w.ndim == 2 else anchor_w[None, :]
        rw = rescue_w[teM] if rescue_w.ndim == 2 else rescue_w[None, :]
        W = (1 - g)[:, None] * aw + g[:, None] * rw
        sse[teM] = well_sse(G[teM], W); gall[teM] = g
    return float(np.sqrt(sse.sum() / n.sum())), sse, gall


# --------------------------------------------------------------------- strata / bootstrap
def strata(D, w_or_W):
    G, n = D['G'], D['n']
    br = arm_well_rmse(G, n, IDX['base'])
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


def boot_transfer(sse_new, sse_ref, n, group=None, B=2000, seed=0):
    """well-iid(group=None)/group-bootstrap で Δpooled=new−ref。P(改善)=P(Δ<0), mean, p95。"""
    rng = np.random.default_rng(seed)
    W = len(n)
    if group is None:
        idx_pool = [np.array([i]) for i in range(W)]
    else:
        gv = np.asarray(group)
        idx_pool = [np.where(gv == g)[0] for g in sorted(set(gv.tolist()))]
    U = len(idx_pool)
    deltas = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, U, U)
        sel = np.concatenate([idx_pool[p] for p in pick])
        nn = n[sel].sum()
        r_new = np.sqrt(sse_new[sel].sum() / nn)
        r_ref = np.sqrt(sse_ref[sel].sum() / nn)
        deltas[b] = r_new - r_ref
    return dict(mean=float(deltas.mean()), p_improve=float((deltas < 0).mean()),
                p95=float(np.percentile(deltas, 95)), p05=float(np.percentile(deltas, 5)),
                ci=[float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))])


if __name__ == '__main__':
    D = load()
    G, n = D['G'], D['n']
    print(f'wells={D["W"]}  pts={D["Ntot"]}')
    for a in range(NA):
        print(f'  {ARMS[a]:16s} pooled={arm_pooled(G, n, a):.4f}')
    folds = make_folds(D, 'tw')
    anchor = exp219_anchor(); sig = winner_sig(D)
    uk_cv, sse_uk, g_uk = rescue_oof(D, sig, anchor, onehot('uk'), 1.0, folds)
    k16_cv, sse_k, g_k = rescue_oof(D, sig, anchor, onehot('k16'), 1.0, folds)
    print(f'\nexp219 winner (UK rescue)  = {uk_cv:.4f}  (target 9.3519, #fire={(g_uk>0).sum()})')
    print(f'exp221 (exp195 rescue)     = {k16_cv:.4f}  Δ={k16_cv-uk_cv:+.4f}')
