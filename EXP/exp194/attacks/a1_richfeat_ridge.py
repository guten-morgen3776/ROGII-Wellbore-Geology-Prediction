"""
a1_richfeat main attack — does a RICHER leak-free feature set let a per-well honest-objective
linear model beat the global affine wall (raw OOF 8.1551)?

Honest-objective ridge (directly minimizes holdout-relevant SSE, the OPTIMAL linear gate):
    w_i = wg_train + D @ (M x_i),  min_M  sum_train w_i^T G_i w_i + lam ||M||^2
As lam->inf, M->0, OOF -> wall (sanity). If NO finite lam dips below the wall, linear per-well NO-GO.

Nested typewell 5-fold OOF everywhere. Standardize X on TRAIN fold only.
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import lib194 as L
import a1_richfeat_build as RB

t0 = time.time()
D = L.load()
G, n, wid, fold, W, K = D['G'], D['n'], D['wid'], D['fold'], D['W'], L.K
FOLDS = sorted(set(fold.tolist()))
Ntot = n.sum()

# ---- tangent basis (Sigma=0 subspace, dim K-1) ----
def tangent_basis(k):
    Dm = np.zeros((k, k - 1))
    for j in range(k - 1):
        v = np.zeros(k); v[:j + 1] = 1.0; v[j + 1] = -(j + 1)
        Dm[:, j] = v / np.linalg.norm(v)
    return Dm
DB = tangent_basis(K)   # (K, K-1)

def sse_of(w):
    w = np.asarray(w, float)
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)

def pooled(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum() / Ntot))
    return float(np.sqrt(sse[mask].sum() / n[mask].sum()))

# ---- global affine wall (nested OOF) ----
SSE_GAFF = np.zeros(W); W_GAFF_OOF = np.zeros((W, K)); Wg_fold = {}
for te in FOLDS:
    tr = fold != te
    wg = L.affine_qp(G[tr].sum(axis=0)); Wg_fold[te] = wg
    m = fold == te
    SSE_GAFF[m] = sse_of(wg)[m]; W_GAFF_OOF[m] = wg
WALL = pooled(SSE_GAFF)
print(f'[sanity] global affine wall raw OOF = {WALL:.4f}  (expect 8.1551)')

# difficulty band for easy-harm bookkeeping
Gsum = G.sum(0); W_G_all = L.affine_qp(Gsum)
diff_w = np.sqrt(np.einsum('a,wab,b->w', W_G_all, G, W_G_all) / np.maximum(n, 1))
easy = diff_w < 6.0
WALL_EASY = pooled(SSE_GAFF, easy)

# ============ honest-objective ridge, general feature matrix ============
def honest_ridge_fit(X, tr, lam, mu, sd):
    Xz = (X - mu) / sd
    wg = L.affine_qp(G[tr].sum(axis=0))
    p = X.shape[1]; km1 = K - 1
    Hsum = np.zeros((km1 * p, km1 * p)); bsum = np.zeros(km1 * p)
    for i in np.where(tr)[0]:
        Gi = G[i]
        b_i = DB.T @ (Gi @ wg)
        H_i = DB.T @ Gi @ DB
        x = Xz[i]
        Hsum += np.kron(np.outer(x, x), H_i)
        bsum += np.kron(x, b_i)
    P = np.linalg.solve(Hsum + lam * np.eye(km1 * p), -bsum)
    M = P.reshape(p, km1).T
    return wg, M

def honest_ridge_oof(X, lam, clip=None):
    oof = np.zeros(W); Wout = np.zeros((W, K))
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        wg, M = honest_ridge_fit(X, tr, lam, mu, sd)
        Xz = (X - mu) / sd
        a = (M @ Xz[tem].T).T
        w = wg[None, :] + a @ DB.T
        if clip is not None:
            lo, hi = clip
            w[:, :3] = np.clip(w[:, :3], lo, hi)
            w[:, 3] = 1.0 - w[:, :3].sum(1)
        Wout[tem] = w
        oof[tem] = np.einsum('wa,wab,wb->w', w, G[tem], w)
    return oof, Wout

# ---- feature sets ----
Xrich, keys = RB.build(D, save=False)
base_keys = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3', 'n_eval', 'md_span', 'absdz_mean', 'dz_std']
Xbase = np.column_stack([D['feats'][k] for k in base_keys])

def sweep(name, X, lams, clip=None):
    best = (None, 1e9, None)
    print(f'\n[{name}] p={X.shape[1]}  lam sweep (clip={clip}):')
    for lam in lams:
        oof, Wout = honest_ridge_oof(X, lam, clip=clip)
        cv = pooled(oof); eh = pooled(oof, easy) - WALL_EASY
        flag = '  <-- BEATS WALL' if cv < WALL - 1e-4 else ''
        print(f'   lam={lam:.2e}  rawOOF={cv:.4f}  dVsWall={cv-WALL:+.4f}  easyHarm={eh:+.3f}{flag}')
        if cv < best[1]:
            best = (lam, cv, (oof, Wout))
    print(f'   >> best {name}: lam={best[0]:.2e}  rawOOF={best[1]:.4f}  dVsWall={best[1]-WALL:+.4f}')
    return best

LAMS = [1e13, 1e12, 3e11, 1e11, 3e10, 1e10, 3e9, 1e9, 3e8, 1e8, 3e7, 1e7]
b_base = sweep('base-8 honest-ridge', Xbase, LAMS)
b_rich = sweep('rich-65 honest-ridge', Xrich, LAMS)
b_rich_clip = sweep('rich-65 honest-ridge (clip[-.3,1.4])', Xrich, LAMS, clip=(-0.3, 1.4))

# also try rich with a finer lam grid around the best
allbest = min([b_base, b_rich, b_rich_clip], key=lambda b: b[1])
print(f'\n==== BEST honest linear per-well raw OOF = {allbest[1]:.4f}  (wall {WALL:.4f}) ====')

np.savez(os.path.join(os.path.dirname(__file__), 'a1_ridge_out.npz'),
         wall=WALL, base_cv=b_base[1], rich_cv=b_rich[1], rich_clip_cv=b_rich_clip[1],
         best_cv=allbest[1], best_oof=allbest[2][0], best_W=allbest[2][1],
         W_GAFF_OOF=W_GAFF_OOF, SSE_GAFF=SSE_GAFF)
print(f'\n[time] {time.time()-t0:.1f}s')
