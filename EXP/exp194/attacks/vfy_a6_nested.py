"""VERIFIER: honest nested inner-CV lambda selection for a6 routerA2.

a6 reports 8.1474 at lam=3000, but lam=3000 is the MIN over the OUTER OOF frontier
(holdout tuning). The honest protocol must pick lambda WITHOUT seeing the outer holdout.
Here: for each outer test fold te, do leave-one-fold-out inner CV over the 4 train folds
to pick lambda by inner-OOF pooled SSE, refit at that lambda on all 4 train folds, apply
to outer holdout. If honest selection does NOT reproduce 8.1474 (< wall), the beat is a
holdout-tuning artifact.
"""
import os, sys, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a6_softroute as A

G, n, fold, Wn, X = A.G, A.n, A.fold, A.Wn, A.X
SSE_W = A.SSE_GAFF_OOF
wall = A.pooled(SSE_W)
FOLDS = A.FOLDS

LAMS = [3e3, 2e3, 1e3, 7e2, 5e2, 3e2, 2e2, 1e2, 3e1, 1e1]

def fit_apply(tr_idx, te_idx, lam):
    """fit router on tr_idx, return per-well weights on te_idx."""
    mdl = A.fit_router(tr_idx, lam, per_well=True, seed=0)
    Xz = torch.tensor((X[te_idx] - mdl['mu']) / mdl['sd'])
    return A.router_predict(mdl['b'], mdl['Wc'], mdl['s'], Xz, mdl['pwd'])

# ---------------- honest nested selection ----------------
Wout = np.zeros((Wn, 4))
chosen = []
for te in FOLDS:
    inner_folds = [f for f in FOLDS if f != te]      # 4 folds form the train pool
    tr_pool = np.where(fold != te)[0]
    # inner CV: leave-one-inner-fold-out, pick lambda by inner-OOF pooled SSE
    inner_sse = {lam: 0.0 for lam in LAMS}
    inner_nn = {lam: 0.0 for lam in LAMS}
    for vf in inner_folds:
        itr = np.where((fold != te) & (fold != vf))[0]   # 3 folds
        iva = np.where(fold == vf)[0]                    # 1 inner-holdout fold
        for lam in LAMS:
            w = fit_apply(itr, iva, lam)
            inner_sse[lam] += float(np.einsum('wa,wab,wb->w', w, G[iva], w).sum())
            inner_nn[lam] += float(n[iva].sum())
    best_lam = min(LAMS, key=lambda L: inner_sse[L] / inner_nn[L])
    chosen.append(best_lam)
    # refit on all 4 train folds, apply to outer holdout
    te_idx = np.where(fold == te)[0]
    Wout[te_idx] = fit_apply(tr_pool, te_idx, best_lam)

sse = A.sse_rows(Wout)
oof = A.pooled(sse)
print('=' * 80)
print('HONEST NESTED inner-CV lambda selection (routerA2)')
print('=' * 80)
print(f'  per-outer-fold chosen lambda = {chosen}')
print(f'  honest nested OOF raw = {oof:.4f}   wall = {wall:.4f}   Δwall = {oof-wall:+.4f}')
print(f'  (contrast: holdout-tuned lam=3000 fixed = 8.1474, Δ=-0.0077)')

# also: what if we fix a single lambda but it must be chosen from FULL nested (not outer)?
# report the frontier honest picks
print(json.dumps(dict(nested_oof=float(oof), wall=float(wall), delta=float(oof-wall),
                      chosen=[float(c) for c in chosen])))
