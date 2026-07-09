"""
a3_deshrink — MAIN attack (FIXED harness). Per-well DE-SHRINK vs the affine wall (8.1551)?

Parameterization (fixed global direction, per-well scalar):
   w_i(s_i) = c + s_i * dir      c=train-fold affine wall, dir = scale-whole-blend direction.
   SSE_i(s) = const_i + b_i s + a_i s^2   (a_i=dir'G_i dir, b_i=2 dir'G_i c, const_i=c'G_i c)
   s=0 == wall.  global-s optimum == 0 == wall (tangent through the wall; verified).

HARNESS (honest, bug-fixed): inside each test fold, center c = train wall (=W_GAFF_OOF[hold]).
   Recompute a_i,b_i,const_i for ALL wells with THIS center. Fit s-predictor on TRAIN wells
   (leak-free features + these consistent coeffs), apply to HOLDOUT, evaluate its SSE via the
   same fold's const/b/a. Standardize features with TRAIN stats. Guardrail: constant global-s
   and max-reg ridge must reproduce 8.1551 exactly.
"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
C = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
G, n, wid, fold, grp = C['G'], C['n'], C['wid'], C['fold'], C['grp']
W_GAFF_OOF = C['W_GAFF_OOF']
W = len(n); FOLDS = sorted(set(fold.tolist())); NT = n.sum()

FEAT_KEYS = ['dis_pf_hgb', 'dis_pf_cnn', 'dis_hgb_cnn', 'spread3',
             'n_eval', 'md_span', 'absdz_mean', 'dz_std']
Xraw = np.column_stack([C[f'feat_{k}'] for k in FEAT_KEYS])   # (W, p)
p = Xraw.shape[1]


def rmse(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum() / NT))
    return float(np.sqrt(sse[mask].sum() / n[mask].sum()))


def fold_coeffs(c):
    """coeffs a,b,const for ALL wells given center c (train wall of the current fold)."""
    dir = np.array([c[0], c[1], c[2], -(c[0] + c[1] + c[2])])
    a = np.einsum('a,wab,b->w', dir, G, dir)
    b = 2 * np.einsum('a,wab,b->w', dir, G, c)
    const = np.einsum('a,wab,b->w', c, G, c)
    return a, b, const


# ---------- predictor factories: return per-holdout s for a given fold ----------
def predict_constant(a, b, const, tr, hold, mu, sd):
    sg = -b[tr].sum() / (2 * a[tr].sum())
    return np.full(hold.sum(), sg)


def make_ridge(lam):
    R = np.eye(p + 1); R[0, 0] = 0.0

    def f(a, b, const, tr, hold, mu, sd):
        Xz = (Xraw - mu) / sd
        Xt = np.column_stack([np.ones(tr.sum()), Xz[tr]])
        H = (Xt * a[tr, None]).T @ Xt + lam * R
        g = 0.5 * (Xt * b[tr, None]).sum(0)
        theta = -np.linalg.solve(H, g)
        Xh = np.column_stack([np.ones(hold.sum()), Xz[hold]])
        return Xh @ theta
    return f


def make_gbdt(md, mi, ml, l2):
    from sklearn.ensemble import HistGradientBoostingRegressor

    def f(a, b, const, tr, hold, mu, sd):
        s_orc = -b / (2 * a)                     # oracle s target (train wells only used)
        m = HistGradientBoostingRegressor(max_depth=md, max_iter=mi, min_samples_leaf=ml,
                                          l2_regularization=l2, learning_rate=0.05, random_state=0)
        m.fit(Xraw[tr], s_orc[tr], sample_weight=a[tr])
        return m.predict(Xraw[hold])
    return f


def make_thresh(j, q=0.5):
    def f(a, b, const, tr, hold, mu, sd):
        thr = np.quantile(Xraw[tr, j], q)
        out = np.zeros(hold.sum()); hidx = np.where(hold)[0]
        for side_all in [Xraw[:, j] <= thr, Xraw[:, j] > thr]:
            m_tr = tr & side_all
            if m_tr.sum() == 0:
                continue
            s_bin = -b[m_tr].sum() / (2 * a[m_tr].sum())
            out[side_all[hidx]] = s_bin
        return out
    return f


def predict_group(a, b, const, tr, hold, mu, sd):
    sg = -b[tr].sum() / (2 * a[tr].sum())
    smap = {}
    for gid in set(grp[tr].tolist()):
        m = tr & (grp == gid)
        smap[gid] = -b[m].sum() / (2 * a[m].sum()) if a[m].sum() > 0 else sg
    return np.array([smap.get(g, sg) for g in grp[hold]])


def run(predictor):
    """honest OOF: returns per-well SSE array under the predictor's per-well s."""
    sse = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; hold = fold == te
        c = W_GAFF_OOF[np.where(hold)[0][0]]      # train wall for this fold
        a, b, const = fold_coeffs(c)
        mu, sd = Xraw[tr].mean(0), Xraw[tr].std(0) + 1e-9
        s_h = predictor(a, b, const, tr, hold, mu, sd)
        sse[hold] = const[hold] + b[hold] * s_h + a[hold] * s_h ** 2
    return sse


# =============================================================== run everything
print('=' * 92)
print('a3_deshrink (fixed harness) — honest 5-fold OOF pooled RMSE. WALL = 8.1551')
print('=' * 92)
res = {}

sse0 = run(lambda a, b, const, tr, hold, mu, sd: np.zeros(hold.sum()))
print(f'\n  GUARDRAIL s=0 (== wall)          raw = {rmse(sse0):.4f}')
sseC = run(predict_constant)
print(f'  GUARDRAIL constant global-s      raw = {rmse(sseC):.4f}  (must be ~8.1551)')

print('\n  P1 honest-objective ridge (lam sweep; max lam -> wall):')
for lam in [1e12, 1e10, 1e9, 3e8, 1e8, 3e7, 1e7, 3e6, 1e6]:
    sse = run(make_ridge(lam)); res[f'ridge lam={lam:.0e}'] = sse
    print(f'    lam={lam:8.0e}  raw={rmse(sse):.4f}  Delta={rmse(sse)-rmse(sse0):+.4f}')

print('\n  P2 GBDT -> oracle s (diffuse -> sharp):')
for md, mi, ml, l2 in [(2, 100, 80, 5.0), (3, 200, 40, 1.0), (3, 400, 20, 0.5), (4, 400, 10, 0.0)]:
    sse = run(make_gbdt(md, mi, ml, l2)); res[f'gbdt d{md}/leaf{ml}'] = sse
    print(f'    d{md}/it{mi}/leaf{ml}/l2{l2}  raw={rmse(sse):.4f}  Delta={rmse(sse)-rmse(sse0):+.4f}')

print('\n  P3 single-feature 2-bin curvature-optimal s:')
for j, k in enumerate(FEAT_KEYS):
    sse = run(make_thresh(j)); res[f'thresh {k}'] = sse
    print(f'    {k:14s} raw={rmse(sse):.4f}  Delta={rmse(sse)-rmse(sse0):+.4f}')

print('\n  P4 group-mean s (typewell group aggregate, leak-free):')
sse = run(predict_group); res['group-mean s'] = sse
print(f'    raw={rmse(sse):.4f}  Delta={rmse(sse)-rmse(sse0):+.4f}')

best = min(res, key=lambda k: rmse(res[k]))
print('\n' + '=' * 92)
print(f'BEST per-well de-shrink predictor: {best}  raw={rmse(res[best]):.4f}  '
      f'(Delta vs wall={rmse(res[best])-8.1551:+.4f})')
print('=' * 92)
sse_best = res[best]
d = sse0 - sse_best; tot = d.sum()
if tot > 0:
    o = np.argsort(d)[::-1]
    print(f'  gain concentration: top10={d[o[:10]].sum()/tot*100:.0f}%  top50={d[o[:50]].sum()/tot*100:.0f}%  '
          f'nimp={int((d>1e-6).sum())} nhurt={int((d<-1e-6).sum())}')
else:
    print(f'  NO net gain over wall (total Delta-SSE = {tot:.1f}, nhurt={int((d<-1e-6).sum())})')
rng = np.random.default_rng(0); dd = np.empty(20000)
for i in range(20000):
    idx = rng.integers(0, W, 52)
    dd[i] = np.sqrt(sse_best[idx].sum()/n[idx].sum()) - np.sqrt(sse0[idx].sum()/n[idx].sum())
print(f'  52-well bootstrap vs wall: mean={dd.mean():+.3f} P(improve)={100*(dd<0).mean():.0f}% '
      f'p5={np.quantile(dd,.05):+.2f} p95={np.quantile(dd,.95):+.2f}')

np.savez(os.path.join(HERE, 'a3_result.npz'), best_name=best, sse_best=sse_best, sse0=sse0)
print('\nsaved a3_result.npz')
