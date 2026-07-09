"""
a1_richfeat HONEST evaluation of the apparent rich-feature win.

The lam=1e9 dip (8.1183) was picked by scanning the OUTER OOF = holdout tuning. Here we:
  (1) NESTED lam selection: for each outer fold, pick lam by inner 4-fold CV on TRAIN wells only,
      then apply to holdout. Fully honest, no holdout tuning.  <-- the number that counts.
  (2) thin-tail decomposition: what % of the gain comes from the top-10 / top-50 wells.
  (3) 52-well bootstrap (LB-like) P(improve) vs wall.
  (4) easy-well (<6ft) harm.
  (5) projection CV of the winner.
  (6) per-well weight spread (is the beat genuinely per-well, or a disguised global shift?).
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

def tangent_basis(k):
    Dm = np.zeros((k, k - 1))
    for j in range(k - 1):
        v = np.zeros(k); v[:j + 1] = 1.0; v[j + 1] = -(j + 1)
        Dm[:, j] = v / np.linalg.norm(v)
    return Dm
DB = tangent_basis(K)

def sse_of(w):
    w = np.asarray(w, float)
    return np.einsum('a,wab,b->w', w, G, w) if w.ndim == 1 else np.einsum('wa,wab,wb->w', w, G, w)
def pooled(sse, mask=None):
    return float(np.sqrt((sse.sum() if mask is None else sse[mask].sum()) / (Ntot if mask is None else n[mask].sum())))

# wall
SSE_GAFF = np.zeros(W)
for te in FOLDS:
    tr = fold != te; m = fold == te
    SSE_GAFF[m] = sse_of(L.affine_qp(G[tr].sum(0)))[m]
WALL = pooled(SSE_GAFF)
Gsum = G.sum(0); W_G_all = L.affine_qp(Gsum)
diff_w = np.sqrt(np.einsum('a,wab,b->w', W_G_all, G, W_G_all) / np.maximum(n, 1))
easy = diff_w < 6.0

Xrich, keys = RB.build(D, save=False)

def honest_ridge_fit(X, tr_idx, lam, mu, sd):
    Xz = (X - mu) / sd
    wg = L.affine_qp(G[tr_idx].sum(axis=0))
    p = X.shape[1]; km1 = K - 1
    Hsum = np.zeros((km1 * p, km1 * p)); bsum = np.zeros(km1 * p)
    for i in tr_idx:
        Gi = G[i]
        Hsum += np.kron(np.outer(Xz[i], Xz[i]), DB.T @ Gi @ DB)
        bsum += np.kron(Xz[i], DB.T @ (Gi @ wg))
    P = np.linalg.solve(Hsum + lam * np.eye(km1 * p), -bsum)
    return wg, P.reshape(p, km1).T

def apply_w(X, wg, M, mu, sd, rows, clip=None):
    Xz = (X - mu) / sd
    a = (M @ Xz[rows].T).T
    w = wg[None, :] + a @ DB.T
    if clip is not None:
        w[:, :3] = np.clip(w[:, :3], clip[0], clip[1]); w[:, 3] = 1.0 - w[:, :3].sum(1)
    return w

LAMS = [3e10, 1e10, 3e9, 1e9, 3e8, 1e8]

# ---------- (1) NESTED lam selection ----------
def nested_oof(X, clip=None):
    oof = np.zeros(W); Wout = np.zeros((W, K)); chosen = {}
    for te in FOLDS:
        tr_mask = fold != te
        inner_folds = [f for f in FOLDS if f != te]
        # inner CV: score each lam by pooled OOF over inner holdouts (all within train)
        best_lam, best_cv = None, 1e9
        for lam in LAMS:
            sse_in = []
            n_in = []
            for iv in inner_folds:
                itr = np.where(tr_mask & (fold != iv))[0]
                iva = np.where(fold == iv)[0]
                mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-9
                wg, M = honest_ridge_fit(X, itr, lam, mu, sd)
                w = apply_w(X, wg, M, mu, sd, iva, clip=clip)
                sse_in.append(np.einsum('wa,wab,wb->w', w, G[iva], w).sum())
                n_in.append(n[iva].sum())
            cv = np.sqrt(sum(sse_in) / sum(n_in))
            if cv < best_cv:
                best_cv, best_lam = cv, lam
        chosen[te] = best_lam
        # refit on full train, apply to outer holdout
        tr_idx = np.where(tr_mask)[0]; tem = np.where(fold == te)[0]
        mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0) + 1e-9
        wg, M = honest_ridge_fit(X, tr_idx, best_lam, mu, sd)
        w = apply_w(X, wg, M, mu, sd, tem, clip=clip)
        Wout[tem] = w; oof[tem] = np.einsum('wa,wab,wb->w', w, G[tem], w)
    return oof, Wout, chosen

oof_n, W_n, chosen = nested_oof(Xrich)
cv_n = pooled(oof_n)
print(f'wall raw OOF                    = {WALL:.4f}')
print(f'(1) NESTED-lam rich honest OOF  = {cv_n:.4f}   dVsWall={cv_n-WALL:+.4f}   chosen lam/fold={ {k:f"{v:.0e}" for k,v in chosen.items()} }')

# also the oracle-lam (best outer, optimistic) for reference
best_outer = (None, 1e9, None)
for lam in LAMS:
    oof = np.zeros(W); Wo = np.zeros((W, K))
    for te in FOLDS:
        tr = np.where(fold != te)[0]; tem = np.where(fold == te)[0]
        mu, sd = Xrich[tr].mean(0), Xrich[tr].std(0) + 1e-9
        wg, M = honest_ridge_fit(Xrich, tr, lam, mu, sd)
        w = apply_w(Xrich, wg, M, mu, sd, tem)
        Wo[tem] = w; oof[tem] = np.einsum('wa,wab,wb->w', w, G[tem], w)
    cv = pooled(oof)
    if cv < best_outer[1]:
        best_outer = (lam, cv, (oof, Wo))
print(f'    (ref) oracle-lam best outer = {best_outer[1]:.4f} at lam={best_outer[0]:.0e}  (OPTIMISTIC: lam tuned on holdout)')

# ---------- pick the honest winner for downstream analysis ----------
oof_win, W_win = oof_n, W_n
cv_win = cv_n

# ---------- (2) thin-tail decomposition (per-well gain vs wall) ----------
dsse = SSE_GAFF - oof_win           # + = win at that well
tot = dsse.sum()
o = np.argsort(dsse)[::-1]
top10 = dsse[o[:10]].sum() / tot * 100 if tot > 0 else np.nan
top50 = dsse[o[:50]].sum() / tot * 100 if tot > 0 else np.nan
nimp = int((dsse > 1e-6).sum()); nhurt = int((dsse < -1e-6).sum())
print(f'\n(2) thin-tail: total gain SSE={tot:.1f}  top10={top10:.0f}%  top50={top50:.0f}%  improved={nimp} hurt={nhurt}')
print('    top-10 winning wells (wid, dSSE, diff_band):')
for i in o[:10]:
    print(f'      {wid[i]}  dSSE={dsse[i]:8.1f}  wallRMSE={np.sqrt(SSE_GAFF[i]/max(n[i],1)):6.2f}  neval={int(n[i])}')

# ---------- (3) 52-well bootstrap vs wall ----------
rng = np.random.default_rng(0); it = 20000
dd = np.empty(it)
for i in range(it):
    idx = rng.integers(0, W, 52)
    dd[i] = np.sqrt(oof_win[idx].sum() / n[idx].sum()) - np.sqrt(SSE_GAFF[idx].sum() / n[idx].sum())
print(f'\n(3) 52-well bootstrap vs wall: mean={dd.mean():+.4f}  P(improve)={100*(dd<0).mean():.0f}%  p5={np.quantile(dd,.05):+.3f} p95={np.quantile(dd,.95):+.3f}')

# ---------- (4) easy harm ----------
eh = pooled(oof_win, easy) - pooled(SSE_GAFF, easy)
print(f'(4) easy-well(<6ft) OOF harm = {eh:+.4f}  (wall easy={pooled(SSE_GAFF, easy):.4f}, win easy={pooled(oof_win, easy):.4f})')

# ---------- (5) projection CV ----------
cvp_win, _ = L.project_cv(D, W_win)
cvp_wall, _ = L.project_cv(D, np.tile(W_G_all, (W, 1)))
# proper wall projection uses per-fold wg; rebuild
W_GAFF_OOF = np.zeros((W, K))
for te in FOLDS:
    tr = fold != te; m = fold == te
    W_GAFF_OOF[m] = L.affine_qp(G[tr].sum(0))
cvp_wall_oof, _ = L.project_cv(D, W_GAFF_OOF)
print(f'\n(5) projection CV: winner={cvp_win:.4f}   wall(OOF affine)={cvp_wall_oof:.4f}   dVsWall={cvp_win-cvp_wall_oof:+.4f}   (proj wall target 7.9938)')

# ---------- (6) per-well weight spread ----------
sd_w = W_win[:, :3].std(0)
print(f'\n(6) per-well weight std (pf,hgb,cnn) = {sd_w.round(3)}   mean weights={W_win.mean(0).round(3)}')
print(f'    wall mean weights                 = {W_GAFF_OOF.mean(0).round(3)}')

np.savez(os.path.join(os.path.dirname(__file__), 'a1_honest_out.npz'),
         wall=WALL, cv_nested=cv_n, cv_oracle_lam=best_outer[1],
         oof_win=oof_win, W_win=W_win, cvp_win=cvp_win, cvp_wall=cvp_wall_oof,
         top10=top10, top50=top50, easy_harm=eh, boot_mean=dd.mean(), boot_pimp=(dd<0).mean())
print(f'\n[time] {time.time()-t0:.1f}s')
