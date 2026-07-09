"""
a4_confweight_honest — close out the tiny gamma=-0.05 dip HONESTLY.
1) per-fold train-SSE selection over a grid INCLUDING negative gammas (does train pick it? does it transfer?)
2) fixed gamma=-0.05 (post-hoc best): bootstrap 52-well draws vs wall to see if -0.0051 is signal or noise.
3) projected CV of the best honest weight matrix.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
import lib194 as L

D = L.load()
G, n, wid, fold, W = D['G'], D['n'], D['wid'], D['fold'], D['W']
FOLDS = sorted(set(fold.tolist()))
f = D['feats']
dph, dpc, dhc = f['dis_pf_hgb'], f['dis_pf_cnn'], f['dis_hgb_cnn']
DIS = np.column_stack([dph + dpc, dph + dhc, dpc + dhc])
WALL = 8.155054274467581
d = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
SSE_WALL = d['SSE_GAFF_OOF']


def rmse(sse):
    return float(np.sqrt(sse.sum() / n.sum()))


def sse_rows(w, rows):
    return np.einsum('wa,wab,wb->w', w, G[rows], w)


def tilt(g4, disz, gamma):
    t = -(disz - disz.mean(1, keepdims=True))
    w = np.tile(g4, (disz.shape[0], 1)).astype(float)
    w[:, :3] += gamma * t
    return w


GRID = [-0.15, -0.1, -0.08, -0.06, -0.05, -0.04, -0.02, 0.0, 0.02, 0.05, 0.1]


def honest_select():
    """inner: pick gamma minimizing TRAIN pooled SSE. outer: apply to holdout."""
    oof = np.zeros(W); Wout = np.zeros((W, 4)); chosen = {}
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        g4 = L.affine_qp(G[tr].sum(0))
        mu, sd = DIS[tr].mean(0), DIS[tr].std(0) + 1e-9
        disz = (DIS - mu) / sd
        best = (0.0, np.inf)
        for gg in GRID:
            w = tilt(g4, disz, gg)
            sc = float(np.sqrt(np.einsum('wa,wab,wb->w', w[tr], G[tr], w[tr]).sum() / n[tr].sum()))
            if sc < best[1]:
                best = (gg, sc)
        chosen[te] = best[0]
        w = tilt(g4, disz, best[0])
        Wout[tem] = w[tem]; oof[tem] = sse_rows(w[tem], np.where(tem)[0])
    return oof, Wout, chosen


def fixed_gamma_W(gamma):
    Wout = np.zeros((W, 4))
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        g4 = L.affine_qp(G[tr].sum(0))
        mu, sd = DIS[tr].mean(0), DIS[tr].std(0) + 1e-9
        disz = (DIS - mu) / sd
        w = tilt(g4, disz, gamma)
        Wout[tem] = w[tem]
    return Wout


def boot(sse_new, sse_ref, ndraw=52, iters=30000):
    rng = np.random.default_rng(0)
    dd = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, W, ndraw)
        dd[i] = np.sqrt(sse_new[idx].sum() / n[idx].sum()) - np.sqrt(sse_ref[idx].sum() / n[idx].sum())
    return dict(mean=float(dd.mean()), p_improve=float((dd < 0).mean()),
                p5=float(np.quantile(dd, .05)), p95=float(np.quantile(dd, .95)))


def main():
    print('=' * 80)
    print('HONEST per-fold train-SSE selection incl NEGATIVE gammas')
    print('=' * 80)
    oof, Wout, ch = honest_select()
    print(f'  OOF raw = {rmse(oof):.4f}   Δwall = {rmse(oof)-WALL:+.4f}')
    print(f'  gamma chosen per fold (by train SSE) = {ch}')

    print('\n' + '=' * 80)
    print('POST-HOC best fixed gamma=-0.05 (found by peeking at OOF) -> bootstrap significance')
    print('=' * 80)
    Wm = fixed_gamma_W(-0.05)
    sse = np.einsum('wa,wab,wb->w', Wm, G, Wm)
    print(f'  fixed gamma=-0.05 OOF raw = {rmse(sse):.4f}   Δwall = {rmse(sse)-WALL:+.4f}')
    bt = boot(sse, SSE_WALL)
    print(f'  52-well bootstrap vs wall: mean Δ={bt["mean"]:+.4f}  P(improve)={bt["p_improve"]*100:.1f}%  '
          f'p5={bt["p5"]:+.3f}  p95={bt["p95"]:+.3f}')
    ni = int((SSE_WALL - sse > 1e-6).sum()); nh = int((SSE_WALL - sse < -1e-6).sum())
    print(f'  wells improved={ni}  hurt={nh}  (net Δpooled tiny -> distributional wash)')

    # projection of the post-hoc gamma=-0.05
    cvp, _ = L.project_cv(D, Wm)
    cvw, _ = L.project_cv(D, d['W_GAFF_OOF'])
    print(f'\n  +projection: gamma=-0.05 = {cvp:.4f}   wall = {cvw:.4f}   (proj wall target 7.9938)')
    print(f'  mean weights gamma=-0.05 = {Wm.mean(0).round(3)}')


if __name__ == '__main__':
    main()
