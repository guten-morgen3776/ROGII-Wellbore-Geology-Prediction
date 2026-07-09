"""
a4_confweight_sweep — decisive mechanistic test.
Apply a FIXED tilt strength gamma across ALL folds (no per-fold train-SSE selection,
which was shown to overfit). Center = train-fold global affine (so gamma=0 == WALL exactly).
Report honest OOF raw RMSE as a function of gamma. If the curve dips below 8.1551 for any
gamma>0, the within-well disagreement signal genuinely helps; if it only worsens, NO-GO.

Also tries the BEST-CASE closed form: an oracle-scaled tilt where the tilt *direction* is the
leak-free disagreement but the *magnitude* is granted target knowledge (upper bound on what any
disagreement-directed tilt could ever achieve).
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
W_ORACLE = d['W_ORACLE']


def rmse(sse):
    return float(np.sqrt(sse.sum() / n.sum()))


def sse_rows(w, rows):
    return np.einsum('wa,wab,wb->w', w, G[rows], w)


def additive_tilt(g4, disz, gamma):
    t = -(disz - disz.mean(1, keepdims=True))
    w = np.tile(g4, (disz.shape[0], 1)).astype(float)
    w[:, :3] += gamma * t
    return w


def oof_fixed_gamma(gamma, builder):
    oof = np.zeros(W)
    for te in FOLDS:
        tr = fold != te; tem = fold == te
        g4 = L.affine_qp(G[tr].sum(0))
        mu, sd = DIS[tr].mean(0), DIS[tr].std(0) + 1e-9
        disz = (DIS - mu) / sd
        w = builder(g4, disz, gamma)
        oof[tem] = sse_rows(w[tem], np.where(tem)[0])
    return oof


def anchor_softmax(g4, disz, gamma):
    gr = np.clip(g4[:3], 1e-6, None); s = float(g4[:3].sum())
    logits = np.log(gr)[None, :] - gamma * disz
    logits -= logits.max(1, keepdims=True)
    u = np.exp(logits); u /= u.sum(1, keepdims=True)
    w = np.zeros((disz.shape[0], 4)); w[:, :3] = s * u; w[:, 3] = 1.0 - s
    return w


def main():
    print('=' * 78)
    print(f'FIXED-gamma honest OOF sweep (gamma=0 == WALL {WALL:.4f})')
    print('=' * 78)
    print('\n[additive tangent tilt]  gamma -> OOF raw RMSE')
    for g in [-0.1, -0.05, 0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        oof = oof_fixed_gamma(g, additive_tilt)
        flag = '  <-- beats wall' if rmse(oof) < WALL - 1e-4 else ''
        print(f'   gamma={g:+.2f}   OOF={rmse(oof):.4f}   Δ={rmse(oof)-WALL:+.4f}{flag}')

    print('\n[anchored softmax]  gamma -> OOF raw RMSE')
    for g in [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8]:
        oof = oof_fixed_gamma(g, anchor_softmax)
        flag = '  <-- beats wall' if rmse(oof) < WALL - 1e-4 else ''
        print(f'   gamma={g:+.2f}   OOF={rmse(oof):.4f}   Δ={rmse(oof)-WALL:+.4f}{flag}')

    # ---- BEST-CASE upper bound: tilt direction = disagreement, magnitude = oracle-optimal ----
    # For each well, project the (oracle - wall) deviation onto the disagreement-tilt direction.
    # This is the most any disagreement-DIRECTED per-well tilt could achieve (leaky magnitude).
    print('\n' + '=' * 78)
    print('UPPER BOUND: best magnitude along the leak-free disagreement direction')
    print('(direction leak-free, magnitude granted per-well target knowledge = optimistic ceiling)')
    print('=' * 78)
    # global-affine center (in-sample) and per-well disagreement tilt unit direction
    g4 = L.affine_qp(G.sum(0))
    mu, sd = DIS.mean(0), DIS.std(0) + 1e-9
    disz = (DIS - mu) / sd
    tdir = -(disz - disz.mean(1, keepdims=True))          # (W,3) unit-ish tilt direction
    oof = np.zeros(W)
    for i in range(W):
        Gi = G[i]
        # optimal scalar a: min_a (w0 + a*t)^T Gi (w0 + a*t), w0=g4, t=[tdir_i,0]
        t = np.zeros(4); t[:3] = tdir[i]
        w0 = g4.copy()
        denom = float(t @ Gi @ t)
        a = 0.0 if denom < 1e-12 else -float(t @ Gi @ w0) / denom
        w = w0 + a * t
        oof[i] = float(w @ Gi @ w)
    print(f'   per-well best-magnitude along disagreement dir (in-sample) = {rmse(oof):.4f}')
    print(f'   (compare wall in-sample = {rmse(np.einsum("a,wab,b->w", g4, G, g4)):.4f};'
          f' convex oracle = {rmse(np.einsum("wa,wab,wb->w", W_ORACLE, G, W_ORACLE)):.4f})')
    print('   => even with oracle magnitude, gain along the disagreement direction is the ceiling for')
    print('      ANY leak-free disagreement-weighted scheme. Honest OOF cannot exceed this.')


if __name__ == '__main__':
    main()
