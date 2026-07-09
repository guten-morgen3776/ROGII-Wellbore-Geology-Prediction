"""VERIFIER: independent re-derivation of the global-affine typewell-5fold-OOF wall.

Builds the residual Gram FROM SCRATCH out of arms178.npz (no lib194 helpers for the
Gram or the affine solve), then reproduces the wall two independent ways:
  (a) unconstrained closed-form affine  w* = Ginv 1 / (1' Ginv 1)
  (b) SLSQP box-constrained (same box as lib194) -- to confirm the box is inactive.
Sanity anchors: pers standalone == 15.9099 (== exp001 official CV) proves the
aggregation is the true pooled 773 CV; balanced == 8.2575.
"""
import os, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP194 = os.path.abspath(os.path.join(HERE, '..'))
ROOT = os.path.abspath(os.path.join(EXP194, '..', '..'))
ARMS = os.path.join(ROOT, 'EXP', 'exp178', 'arms178.npz')
ARM_NAMES = ['pf', 'hgb', 'cnn', 'pers']

# ---------- 1. build residual Gram from scratch ----------
z = np.load(ARMS, allow_pickle=True)
well = z['well'].astype(str)
target = z['target'].astype(np.float64)
arms = {a: z[a].astype(np.float64) for a in ARM_NAMES}
N = len(well)
R = np.column_stack([arms[a] - target for a in ARM_NAMES])   # (N,4) residuals

codes, uniq = pd.factorize(pd.Series(well), sort=False)
W = len(uniq); K = 4
G = np.zeros((W, K, K)); n = np.zeros(W)
np.add.at(n, codes, 1.0)
for a in range(K):
    for b in range(a, K):
        acc = np.zeros(W); np.add.at(acc, codes, R[:, a] * R[:, b])
        G[:, a, b] = acc; G[:, b, a] = acc
wid = np.asarray(uniq, dtype=str)
print(f'built Gram: W={W}  N={N}  total_pts={int(n.sum())}')

# compare against cache G
cache = np.load(os.path.join(EXP194, 'cache194.npz'), allow_pickle=True)
Gc = cache['G']; nc = cache['n']; widc = cache['wid'].astype(str)
# align by wid (should already match order)
assert np.array_equal(wid, widc), 'wid order differs from cache'
print(f'  max|G-Gcache| = {np.abs(G-Gc).max():.3e}   max|n-ncache| = {np.abs(n-nc).max():.3e}')

fold = cache['fold'].astype(int)
FOLDS = sorted(set(fold.tolist()))

# ---------- 2. my own affine solvers ----------
def affine_closed(Gw, ridge=1e-12):
    Gr = Gw + ridge * np.eye(K)
    inv1 = np.linalg.solve(Gr, np.ones(K))
    return inv1 / inv1.sum()

def affine_box(Gw, ridge=1e-9):
    from scipy.optimize import minimize
    Gr = Gw + ridge * np.eye(K)
    f = lambda w: float(w @ Gw @ w); jac = lambda w: 2 * Gr @ w
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0, 'jac': lambda w: np.ones(K)}]
    bnds = [(-0.2, 1.3)] * 3 + [(-0.5, 0.0)]
    inv1 = np.linalg.solve(Gr, np.ones(K)); w_cf = inv1 / inv1.sum()
    best = None
    for w0 in [w_cf, np.array([0.34, 0.38, 0.28, 0.0]), np.full(K, .25)]:
        r = minimize(f, w0, jac=jac, bounds=bnds, constraints=cons, method='SLSQP',
                     options={'maxiter': 500, 'ftol': 1e-14})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best.x

def pooled(Gsel, nsel, w):
    if w.ndim == 1:
        sse = np.einsum('a,wab,b->w', w, Gsel, w)
    else:
        sse = np.einsum('wa,wab,wb->w', w, Gsel, w)
    return float(np.sqrt(sse.sum() / nsel.sum())), sse

# in-sample global affine
Gsum = G.sum(axis=0)
w_cf = affine_closed(Gsum)
w_bx = affine_box(Gsum)
print(f'\nglobal affine (closed form) = {w_cf.round(4)}')
print(f'global affine (box SLSQP)   = {w_bx.round(4)}')
print(f'  cache W_GAFF              = {cache["W_GAFF"].round(4)}')

# ---------- 3. 5-fold OOF wall (my own) ----------
def oof_wall(solver):
    Wmat = np.zeros((W, K)); sse = np.zeros(W)
    for te in FOLDS:
        tr = fold != te
        wg = solver(G[tr].sum(axis=0))
        Wmat[fold == te] = wg
        sse[fold == te] = np.einsum('a,wab,b->w', wg, G[fold == te], wg)
    return float(np.sqrt(sse.sum() / n.sum())), Wmat, sse

wall_cf, Wcf, sse_cf = oof_wall(affine_closed)
wall_bx, Wbx, sse_bx = oof_wall(affine_box)
print(f'\n*** WALL (5-fold OOF, closed-form affine) raw = {wall_cf:.4f}')
print(f'*** WALL (5-fold OOF, box SLSQP affine)    raw = {wall_bx:.4f}')
# compare against cache SSE_GAFF_OOF
wall_cache = float(np.sqrt(cache['SSE_GAFF_OOF'].sum() / n.sum()))
print(f'*** WALL (cache SSE_GAFF_OOF)              raw = {wall_cache:.4f}')
print(f'  max|W_GAFF_OOF - my box| = {np.abs(cache["W_GAFF_OOF"]-Wbx).max():.3e}')

# ---------- 4. sanity anchors ----------
print('\n=== sanity anchors ===')
for i, a in enumerate(ARM_NAMES):
    e = np.zeros(K); e[i] = 1.0
    cv, _ = pooled(G, n, e)
    print(f'  {a:6s} standalone CV = {cv:.4f}')
W_BAL = cache['W_BALANCED']
cv_bal, _ = pooled(G, n, W_BAL)
print(f'  balanced {W_BAL.round(3)} CV = {cv_bal:.4f}')
cv_gaff_insample, _ = pooled(G, n, w_cf)
print(f'  global-affine in-sample CV = {cv_gaff_insample:.4f}')

np.savez(os.path.join(HERE, 'vfy_wall_out.npz'),
         wall_cf=wall_cf, wall_bx=wall_bx, wall_cache=wall_cache,
         W_GAFF=w_cf, sse_cf=sse_cf, sse_bx=sse_bx)
