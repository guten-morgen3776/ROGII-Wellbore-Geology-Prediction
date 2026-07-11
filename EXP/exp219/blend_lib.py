"""
exp219 — 10-arm ブレンド解析ライブラリ(exp211 blend_lib8 の後継)。

per_well10.csv の per-well 残差 Gram[10,10] を読み、PF 再実行ゼロで
{base, combined, beam, selector, pers, uk, stiff, selector_decorr, cseg, selector_cseg}
の任意 affine ブレンドの honest pooled RMSE を出す(SSE_well=wᵀG_well w, Σw=1, 真値相殺=leak-free)。

追加 arm(exp211 の 8 arm に対し):
  8 cseg          = exp212 C_segment_pf(区分線形セグメント SMC, mean scale5)= exp212 LB 提出アーム(10.68195)
  9 selector_cseg = selector の base_s を Cseg_s に全置換(r=1)= exp211 の selector_decorr の Cseg 版

selector は base slot に対し affine なので、以下が affine 恒等式で成り立つ(全て Σw=1, leak-free):
  selector_stiff = (arm7 − 0.65·arm3)/0.35        # base_s→stiff_s 全置換(selector_decorr から復元)
  tri_anchor(w_b,w_s,w_c) = w_b·selector + w_s·selector_stiff + w_c·selector_cseg
        = selector の base_s を w_b·base + w_s·stiff + w_c·Cseg に置換した anchor(w_b+w_s+w_c=1)
  → exp211 winner の anchor(selector_decorr=selector base→0.65base+0.35stiff)は tri_anchor(0.65,0.35,0)。
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PER_WELL = os.path.join(HERE, 'per_well10.csv')
GRP_CSV = os.path.join(ROOT, 'EXP', 'exp019', 'cache_well_stats.csv')
KDE_BANK = os.path.join(ROOT, 'EXP', 'exp149', 'dist_banks.npz')

ARMS = ['base', 'combined', 'beam', 'selector', 'pers', 'uk', 'stiff',
        'selector_decorr', 'cseg', 'selector_cseg']
NA = len(ARMS)
IDX = {a: i for i, a in enumerate(ARMS)}
K = 5
DECORR_R = 0.35   # exp211 の selector_decorr = selector base→0.65base+0.35stiff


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
    """decorr blend = (1-r_s)*base + r_s*stiff の affine 重み(NA,)。"""
    w = np.zeros(NA)
    w[IDX['base']] = 1.0 - r_s
    w[IDX['stiff']] = r_s
    return w


def decorr_cseg_vec(r_c):
    """base + cseg の decorr blend = (1-r_c)*base + r_c*cseg。"""
    w = np.zeros(NA)
    w[IDX['base']] = 1.0 - r_c
    w[IDX['cseg']] = r_c
    return w


def selector_decorr_vec(r):
    """selector_decorr(r) = (1-r/R0)*selector + (r/R0)*selector_decorr(arm7)。
    r は selector 内 base の stiff 置換比。r=DECORR_R で arm7、r=0 で selector。"""
    t = r / DECORR_R
    w = np.zeros(NA)
    w[IDX['selector']] = 1.0 - t
    w[IDX['selector_decorr']] = t
    return w


def selector_stiff_vec():
    """selector の base_s を stiff_s に全置換した anchor = (arm7 − 0.65·arm3)/0.35。Σw=1。"""
    w = np.zeros(NA)
    w[IDX['selector_decorr']] = 1.0 / DECORR_R
    w[IDX['selector']] = -(1.0 - DECORR_R) / DECORR_R
    return w


def tri_anchor_vec(w_b, w_s, w_c):
    """selector の base_s を w_b·base + w_s·stiff + w_c·Cseg に置換した anchor(w_b+w_s+w_c=1)。
    = w_b·selector + w_s·selector_stiff + w_c·selector_cseg。"""
    assert abs(w_b + w_s + w_c - 1.0) < 1e-9, 'tri weights must sum to 1'
    return w_b * onehot('selector') + w_s * selector_stiff_vec() + w_c * onehot('selector_cseg')


# --------------------------------------------------------------------- leak-free features
def dis(G, n, a, b):
    Dab = G[:, a, a] + G[:, b, b] - 2 * G[:, a, b]
    return np.sqrt(np.maximum(Dab, 0) / np.maximum(n, 1))


def dis_w(G, n, wa, wb):
    """任意 affine アーム wa,wb の per-well RMS 不一致(leak-free)。(W,)"""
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


# --------------------------------------------------------------------- rescue-gate OOF (exp211 winner 型)
def rescue_oof(D, sig, anchor_w, rescue_w, alpha, folds, tau=1.0):
    """anchor + gate rescue の OOF pooled(exp211 winner と同一手順)。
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


# --- exp211 winner reconstruction (baseline to beat) ---
def winner_pieces(D):
    """exp211 winner = anchor selector_decorr(arm7) + gate dis(decorr,combined) + UK rescue(α=1,τ=1)。"""
    G, n = D['G'], D['n']
    anchor = onehot('selector_decorr')
    rescue = onehot('uk')
    sig = dis_w(G, n, decorr_vec(DECORR_R), onehot('combined'))
    return anchor, rescue, sig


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
    print(f'decorr(base+stiff 0.65/0.35) = {pooled(G, n, decorr_vec(DECORR_R)):.4f}  (exp201: 10.5480)')
    print(f'decorr(base+cseg  0.485)     = {pooled(G, n, decorr_cseg_vec(0.515)):.4f}  (exp212: base⊕C w*=0.485)')
    # affine identity checks
    ss = selector_stiff_vec()
    print(f'selector_stiff(recovered)    = {pooled(G, n, ss):.4f}')
    print(f'tri(0.65,0.35,0)==arm7?      = {pooled(G, n, tri_anchor_vec(0.65,0.35,0.0)):.4f} vs {arm_pooled(G,n,IDX["selector_decorr"]):.4f}')
    a, r, s = winner_pieces(D)
    win, _, gW = rescue_oof(D, s, a, r, 1.0, make_folds(D, 'tw'))
    print(f'exp211 winner reproduce      = {win:.4f}  (target 9.5710, #fire={(gW>0).sum()})')
