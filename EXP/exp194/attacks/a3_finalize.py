"""a3_deshrink finalize: fine lam sweep, reconstruct per-well weights of best config,
projected CV via lib194, mean weights. Confirm no real margin."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import lib194 as L
C = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
G, n, wid, fold = C['G'], C['n'], C['wid'], C['fold']
W_GAFF_OOF = C['W_GAFF_OOF']
W = len(n); FOLDS = sorted(set(fold.tolist())); NT = n.sum()
FEAT_KEYS = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
             'n_eval', 'md_span', 'absdz_mean', 'dz_std']
Xraw = np.column_stack([C[f'feat_{k}'] for k in FEAT_KEYS]); p = Xraw.shape[1]
rmse = lambda sse: float(np.sqrt(sse.sum() / NT))
R = np.eye(p + 1); R[0, 0] = 0.0


def ridge_weights(lam):
    """returns per-well OOF weight matrix W(773,4) and per-well SSE."""
    Wout = np.zeros((W, 4)); sse = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; hold = fold == te
        c = W_GAFF_OOF[np.where(hold)[0][0]]
        dir = np.array([c[0], c[1], c[2], -(c[0] + c[1] + c[2])])
        a = np.einsum('a,wab,b->w', dir, G, dir); b = 2 * np.einsum('a,wab,b->w', dir, G, c)
        const = np.einsum('a,wab,b->w', c, G, c)
        mu, sd = Xraw[tr].mean(0), Xraw[tr].std(0) + 1e-9
        Xz = (Xraw - mu) / sd
        Xt = np.column_stack([np.ones(tr.sum()), Xz[tr]])
        H = (Xt * a[tr, None]).T @ Xt + lam * R
        g = 0.5 * (Xt * b[tr, None]).sum(0)
        theta = -np.linalg.solve(H, g)
        Xh = np.column_stack([np.ones(hold.sum()), Xz[hold]])
        s_h = Xh @ theta
        Wout[hold] = c[None, :] + s_h[:, None] * dir[None, :]
        sse[hold] = const[hold] + b[hold] * s_h + a[hold] * s_h ** 2
    return Wout, sse


print('fine lam sweep around the noise floor:')
best = (1e99, None, None, None)
for lam in [3e11, 1e11, 5e10, 3e10, 2e10, 1e10, 7e9, 5e9, 3e9, 2e9]:
    Wout, sse = ridge_weights(lam)
    r = rmse(sse)
    print(f'  lam={lam:8.0e}  raw={r:.4f}  Delta={r-8.1551:+.4f}')
    if r < best[0]:
        best = (r, lam, Wout, sse)

r, lam, Wout, sse = best
print(f'\nBEST raw={r:.4f} at lam={lam:.0e}  (wall 8.1551, threshold for real win <8.150)')
print(f'  mean per-well weights [pf,hgb,cnn,pers] = {Wout.mean(0).round(4).tolist()}')
print(f'  per-well weight std                     = {Wout.std(0).round(4).tolist()}')

# projected CV (exp094) for best config and for the wall
D = L.load()
# align Wout to D['wid'] order (should already match wid order)
assert np.array_equal(wid.astype(str), D['wid'].astype(str)), 'wid order mismatch'
cv_best, _ = L.project_cv(D, Wout)
cv_wall, _ = L.project_cv(D, W_GAFF_OOF)
print(f'\n  +exp094 projection:  best={cv_best:.4f}   wall(gaff OOF)={cv_wall:.4f}   '
      f'(proj wall target 7.9938; Delta={cv_best-cv_wall:+.4f})')

# thin-tail vs wall
sse0 = np.einsum('wa,wab,wb->w', W_GAFF_OOF, G, W_GAFF_OOF)
d = sse0 - sse
print(f'\n  vs wall: nimp={int((d>1e-6).sum())} nhurt={int((d<-1e-6).sum())}  net Delta-SSE={d.sum():.0f}')
rng = np.random.default_rng(1); dd = np.empty(30000)
for i in range(30000):
    idx = rng.integers(0, W, 52)
    dd[i] = np.sqrt(sse[idx].sum()/n[idx].sum()) - np.sqrt(sse0[idx].sum()/n[idx].sum())
print(f'  52-well bootstrap vs wall: mean={dd.mean():+.4f} P(improve)={100*(dd<0).mean():.0f}% '
      f'p5={np.quantile(dd,.05):+.3f} p95={np.quantile(dd,.95):+.3f}')
