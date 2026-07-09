"""
a1_richfeat — exhaust the "features/model too weak" hypothesis with two more honest attempts:
  (A) honest-SSE tiny MLP with heavy weight decay: w_i = wg + D @ g_theta(x_i), minimize
      sum_train w_i^T G_i w_i + wd||theta||. Nonlinear, strongest honest gate. Nested wd selection.
  (B) ElasticNet on the per-well ORACLE convex-weight tangent deviation (target fit on TRAIN only),
      honest OOF. Sparse selection may generalize better than dense ridge. Nested alpha selection.
  (C) focused feature subsets (novel outlier-fraction / ratio features only) honest ridge.
All report honest nested OOF. Any that beats the wall gets thin-tail + bootstrap + projection.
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

SSE_GAFF = np.zeros(W)
for te in FOLDS:
    tr = fold != te; m = fold == te
    SSE_GAFF[m] = sse_of(L.affine_qp(G[tr].sum(0)))[m]
WALL = pooled(SSE_GAFF)
Gsum = G.sum(0); W_G_all = L.affine_qp(Gsum)
diff_w = np.sqrt(np.einsum('a,wab,b->w', W_G_all, G, W_G_all) / np.maximum(n, 1))
easy = diff_w < 6.0
print(f'wall raw OOF = {WALL:.4f}')

Xrich, keys = RB.build(D, save=False)
kidx = {k: i for i, k in enumerate(keys)}

def thin_and_boot(oof_win, tag):
    dsse = SSE_GAFF - oof_win; tot = dsse.sum()
    o = np.argsort(dsse)[::-1]
    t10 = dsse[o[:10]].sum()/tot*100 if tot > 0 else float('nan')
    rng = np.random.default_rng(0); dd = np.empty(20000)
    for i in range(20000):
        idx = rng.integers(0, W, 52)
        dd[i] = np.sqrt(oof_win[idx].sum()/n[idx].sum()) - np.sqrt(SSE_GAFF[idx].sum()/n[idx].sum())
    eh = pooled(oof_win, easy) - pooled(SSE_GAFF, easy)
    print(f'    [{tag}] top10gain={t10:.0f}%  boot mean={dd.mean():+.4f} P(imp)={100*(dd<0).mean():.0f}%  easyHarm={eh:+.4f}')

# ===================== (A) honest-SSE tiny MLP =====================
def mlp_run():
    import torch
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    Gt = torch.tensor(G, dtype=torch.float32, device=dev)
    DBt = torch.tensor(DB, dtype=torch.float32, device=dev)
    Xt_all = torch.tensor(Xrich, dtype=torch.float32, device=dev)
    foldt = fold

    def build_net(p, h):
        net = torch.nn.Sequential(
            torch.nn.Linear(p, h), torch.nn.Tanh(),
            torch.nn.Linear(h, K - 1))
        # start near zero deviation
        with torch.no_grad():
            net[-1].weight.mul_(0.01); net[-1].bias.mul_(0.0)
        return net.to(dev)

    def fit_predict(tr_idx, ev_idx, wd, mu, sd, h=16, epochs=400, scale=0.3):
        wg = torch.tensor(L.affine_qp(G[tr_idx].sum(0)), dtype=torch.float32, device=dev)
        Xz = (Xt_all - mu) / sd
        net = build_net(Xrich.shape[1], h)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=wd)
        tr_t = torch.tensor(tr_idx, device=dev)
        Gtr = Gt[tr_t]; Xtr = Xz[tr_t]
        for ep in range(epochs):
            opt.zero_grad()
            a = torch.tanh(net(Xtr)) * scale        # bounded tangent coords
            w = wg[None, :] + a @ DBt.T
            sse = torch.einsum('wa,wab,wb->w', w, Gtr, w).sum()
            sse.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            ev_t = torch.tensor(ev_idx, device=dev)
            a = torch.tanh(net(Xz[ev_t])) * scale
            w = wg[None, :] + a @ DBt.T
            return w.cpu().numpy()

    WDS = [1e-1, 3e-2, 1e-2, 3e-3]
    oof = np.zeros(W); Wout = np.zeros((W, K)); chosen = {}
    for te in FOLDS:
        tr_mask = fold != te
        inner = [f for f in FOLDS if f != te]
        best_wd, best_cv = None, 1e9
        for wd in WDS:
            s, nn = 0.0, 0.0
            for iv in inner:
                itr = np.where(tr_mask & (fold != iv))[0]; iva = np.where(fold == iv)[0]
                mu = Xt_all[torch.tensor(itr)].mean(0); sd = Xt_all[torch.tensor(itr)].std(0) + 1e-6
                w = fit_predict(itr, iva, wd, mu, sd)
                s += np.einsum('wa,wab,wb->w', w, G[iva], w).sum(); nn += n[iva].sum()
            cv = np.sqrt(s / nn)
            if cv < best_cv:
                best_cv, best_wd = cv, wd
        chosen[te] = best_wd
        tr_idx = np.where(tr_mask)[0]; tem = np.where(fold == te)[0]
        mu = Xt_all[torch.tensor(tr_idx)].mean(0); sd = Xt_all[torch.tensor(tr_idx)].std(0) + 1e-6
        w = fit_predict(tr_idx, tem, best_wd, mu, sd)
        Wout[tem] = w; oof[tem] = np.einsum('wa,wab,wb->w', w, G[tem], w)
    return oof, Wout, chosen

try:
    oof_mlp, W_mlp, ch = mlp_run()
    cv_mlp = pooled(oof_mlp)
    print(f'\n(A) honest-SSE MLP nested OOF = {cv_mlp:.4f}  dVsWall={cv_mlp-WALL:+.4f}  chosen wd={ {k:f"{v:.0e}" for k,v in ch.items()} }')
    if cv_mlp < WALL - 1e-4:
        thin_and_boot(oof_mlp, 'MLP')
        cvp, _ = L.project_cv(D, W_mlp); print(f'    MLP projection CV={cvp:.4f} (wall proj 7.9938)')
except Exception as e:
    import traceback; traceback.print_exc(); print('MLP failed:', e)

# ===================== (B) ElasticNet on oracle-target tangent =====================
def oracle_convex_weights():
    Wo = np.zeros((W, K))
    for i in range(W):
        Wo[i, :3] = L.simplex_qp(G[i][:3, :3])
    return Wo
W_ORACLE = oracle_convex_weights()

def en_run():
    from sklearn.linear_model import ElasticNet
    ALPHAS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]
    oof = np.zeros(W); Wout = np.zeros((W, K)); chosen = {}
    for te in FOLDS:
        tr_mask = fold != te
        inner = [f for f in FOLDS if f != te]
        best_a, best_cv = None, 1e9
        for al in ALPHAS:
            s, nn = 0.0, 0.0
            for iv in inner:
                itr = np.where(tr_mask & (fold != iv))[0]; iva = np.where(fold == iv)[0]
                mu, sd = Xrich[itr].mean(0), Xrich[itr].std(0) + 1e-9
                wg = L.affine_qp(G[itr].sum(0))
                Atgt = (W_ORACLE - wg[None, :]) @ DB
                w = np.tile(wg, (len(iva), 1)).astype(float)
                for j in range(K - 1):
                    m = ElasticNet(alpha=al, l1_ratio=0.5, max_iter=5000)
                    m.fit((Xrich[itr]-mu)/sd, Atgt[itr, j])
                    w += m.predict((Xrich[iva]-mu)/sd)[:, None] * DB[:, j][None, :]
                s += np.einsum('wa,wab,wb->w', w, G[iva], w).sum(); nn += n[iva].sum()
            cv = np.sqrt(s/nn)
            if cv < best_cv:
                best_cv, best_a = cv, al
        chosen[te] = best_a
        tr_idx = np.where(tr_mask)[0]; tem = np.where(fold == te)[0]
        mu, sd = Xrich[tr_idx].mean(0), Xrich[tr_idx].std(0) + 1e-9
        wg = L.affine_qp(G[tr_idx].sum(0)); Atgt = (W_ORACLE - wg[None, :]) @ DB
        w = np.tile(wg, (len(tem), 1)).astype(float)
        for j in range(K - 1):
            m = ElasticNet(alpha=best_a, l1_ratio=0.5, max_iter=5000)
            m.fit((Xrich[tr_idx]-mu)/sd, Atgt[tr_idx, j])
            w += m.predict((Xrich[tem]-mu)/sd)[:, None] * DB[:, j][None, :]
        Wout[tem] = w; oof[tem] = np.einsum('wa,wab,wb->w', w, G[tem], w)
    return oof, Wout, chosen

oof_en, W_en, che = en_run()
cv_en = pooled(oof_en)
print(f'\n(B) ElasticNet(oracle-target) nested OOF = {cv_en:.4f}  dVsWall={cv_en-WALL:+.4f}  chosen alpha={ {k:f"{v:.0e}" for k,v in che.items()} }')
if cv_en < WALL - 1e-4:
    thin_and_boot(oof_en, 'EN')
    cvp, _ = L.project_cv(D, W_en); print(f'    EN projection CV={cvp:.4f}')

# ===================== (C) focused subsets honest ridge =====================
def honest_ridge_oof_sub(sub_keys, lam):
    idx = [kidx[k] for k in sub_keys]; X = Xrich[:, idx]
    oof = np.zeros(W); Wout = np.zeros((W, K))
    for te in FOLDS:
        tr = np.where(fold != te)[0]; tem = np.where(fold == te)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0)+1e-9; Xz = (X-mu)/sd
        wg = L.affine_qp(G[tr].sum(0)); p = X.shape[1]; km1 = K-1
        Hs = np.zeros((km1*p, km1*p)); bs = np.zeros(km1*p)
        for i in tr:
            Gi = G[i]
            Hs += np.kron(np.outer(Xz[i], Xz[i]), DB.T@Gi@DB); bs += np.kron(Xz[i], DB.T@(Gi@wg))
        P = np.linalg.solve(Hs+lam*np.eye(km1*p), -bs); M = P.reshape(p, km1).T
        a = (M@Xz[tem].T).T; w = wg[None,:] + a@DB.T
        Wout[tem] = w; oof[tem] = np.einsum('wa,wab,wb->w', w, G[tem], w)
    return oof

print('\n(C) focused subsets (best outer-lam, OPTIMISTIC; if these dip they still face thin-tail):')
subsets = {
 'outlier_frac': ['pf_out_frac','hgb_out_frac','cnn_out_frac','pf_out_rel','hgb_out_rel','cnn_out_rel'],
 'ratios': ['r_ab_bc','r_ac_bc','r_ab_ac','r_ab_sp','r_ac_sp','r_bc_sp'],
 'quantiles': ['ab_q10','ab_q50','ab_q90','ac_q10','ac_q50','ac_q90','bc_q10','bc_q50','bc_q90'],
}
for nm, sk in subsets.items():
    best = min([(lam, pooled(honest_ridge_oof_sub(sk, lam))) for lam in [3e9,1e9,3e8,1e8]], key=lambda x: x[1])
    print(f'    {nm:14s} best-outer rawOOF={best[1]:.4f} (lam {best[0]:.0e})  dVsWall={best[1]-WALL:+.4f}')

print(f'\n[time] {time.time()-t0:.1f}s')
