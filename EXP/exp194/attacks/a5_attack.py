"""a5_balanced_center — MAIN attack.

Question (deploy-relevant): can a PER-WELL blend improve exp178 balanced's honest CV
toward the wall (8.1551) WITHOUT collapsing to full-hgb (keep mean pf weight high)?

All methods honest nested typewell 5-fold OOF. Report honest raw pooled RMSE + mean
per-well weights (to reveal whether any gain just shifted weight to hgb) + easy-well harm.

Methods:
  M1 balanced-centered rescue: w=(1-g)W_BAL + g w_rescue, g=clip(a(z-tau)) on disagreement.
     rescue target variants: train-fold wall (hgb-heavy) OR train high-disagreement affine.
  M2 group-conditional affine (typewell group): fit affine on same-group train wells,
     shrink toward global by lam. Group membership is leak-free (typewell assignment).
  M3 pf-constrained global affine per fold (the "LB-safe wall"): forces mean pf via box.
  M4 pf-constrained per-well ridge honest-objective, projected to keep mean pf high.
  M5 group-conditional rescue centered on balanced.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
import lib194 as L
from scipy.optimize import minimize

C = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
G, n, wid, fold, grp = C['G'], C['n'], C['wid'], C['fold'], C['grp']
W_GAFF, W_BAL = C['W_GAFF'], C['W_BALANCED']
W_ORACLE, W_GAFF_OOF, SSE_GAFF_OOF = C['W_ORACLE'], C['W_GAFF_OOF'], C['SSE_GAFF_OOF']
FOLDS = sorted(set(fold.tolist()))
W = len(wid); K = 4
feat = {k[5:]: C[k] for k in C.files if k.startswith('feat_')}
WALL = float(np.sqrt(SSE_GAFF_OOF.sum()/n.sum()))

def sse_of(w):
    w = np.asarray(w, float)
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)
def sse_rows(w_rows, rows):
    return np.einsum('wa,wab,wb->w', w_rows, G[rows], w_rows)
def rmse(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum()/n.sum()))
    return float(np.sqrt(sse[mask].sum()/n[mask].sum()))

# difficulty (truth-derived, EVAL only) = wall per-well rmse
diff_w = np.sqrt(SSE_GAFF_OOF/np.maximum(n,1))
EASY = diff_w < 6.0
easy_wall = rmse(SSE_GAFF_OOF, EASY)

def report(tag, sse, Wmat):
    cv = rmse(sse)
    mw = Wmat.mean(0)
    easy = rmse(sse, EASY)
    print(f"  {tag:38s} CV={cv:.4f}  dWall={cv-WALL:+.4f}  meanW=[{mw[0]:.2f} {mw[1]:.2f} {mw[2]:.2f} {mw[3]:+.2f}]  easyHarm={easy-easy_wall:+.3f}")
    return cv, mw

# ---- affine solvers ----
def affine(Gw, bounds=None, ridge=1e-8, inits=None):
    k=Gw.shape[0]; Gr=Gw+ridge*np.eye(k)
    if bounds is None: bounds=[(-0.3,1.4)]*3+[(-0.6,0.1)]
    f=lambda w: float(w@Gw@w); jac=lambda w: 2*Gr@w
    cons=[{'type':'eq','fun':lambda w:w.sum()-1.0,'jac':lambda w:np.ones(k)}]
    if inits is None:
        try:
            inv1=np.linalg.solve(Gr,np.ones(k)); wcf=inv1/inv1.sum()
        except Exception: wcf=np.full(k,1/k)
        inits=[wcf, W_BAL.copy(), np.array([0.34,0.38,0.28,0.0])]
    best=None
    for w0 in inits:
        try:
            r=minimize(f,w0,jac=jac,bounds=bounds,constraints=cons,method='SLSQP',
                       options={'maxiter':500,'ftol':1e-14})
            if r.success and (best is None or r.fun<best.fun): best=r
        except Exception: pass
    return best.x if best else W_BAL.copy()

def wall_fold(te):
    return affine(G[fold!=te].sum(0))

print("="*100)
print(f"WALL (global affine 5fold OOF) raw = {WALL:.4f}   |  balanced = {rmse(sse_of(W_BAL)):.4f}   easyWall={easy_wall:.4f}")
print("="*100)

# =========================================================== M1 balanced-centered rescue
print("\n[M1] balanced-centered rescue: w=(1-g)W_BAL + g*w_rescue ; g=clip(a*(z-tau))")
print("     rescue = train-fold WALL (hgb-heavy) — moves disagreeing wells toward hgb-heavy blend")
def gate_g(score, tr, a, tau):
    mu,sd=score[tr].mean(), score[tr].std()+1e-9
    z=(score-mu)/sd
    return np.clip(a*(z-tau),0.0,1.0)
best_m1=(1e9,None,None,None)
for scn in ['spread3','dis_pf_hgb','dis_pf_cnn']:
    for a in [0.2,0.35,0.5,0.8]:
        for tau in [0.0,0.5,1.0]:
            oof=np.zeros(W); Wout=np.zeros((W,K))
            for te in FOLDS:
                tr=fold!=te; tem=fold==te
                wr=wall_fold(te)
                g=gate_g(feat[scn],tr,a,tau)
                r=np.where(tem)[0]
                w=(1-g[r])[:,None]*W_BAL[None,:]+g[r][:,None]*wr[None,:]
                Wout[tem]=w; oof[tem]=sse_rows(w,r)
            cv=rmse(oof)
            if cv<best_m1[0]: best_m1=(cv,Wout,oof,(scn,a,tau))
cv,mw=report(f"M1 rescue->wall best {best_m1[3]}", best_m1[2], best_m1[1])

# M1b rescue toward train high-disagreement affine (data-driven rescue target)
print("     rescue = affine on train wells in top-q disagreement (data-driven rescue target)")
best_m1b=(1e9,None,None,None)
for scn in ['spread3','dis_pf_hgb']:
    for q in [0.7,0.85]:
        for a in [0.3,0.5,0.8]:
            for tau in [0.5,1.0]:
                oof=np.zeros(W); Wout=np.zeros((W,K))
                for te in FOLDS:
                    tr=fold!=te; tem=fold==te
                    thr=np.quantile(feat[scn][tr],q)
                    hi=tr&(feat[scn]>=thr)
                    wr=affine(G[hi].sum(0)) if hi.sum()>5 else wall_fold(te)
                    g=gate_g(feat[scn],tr,a,tau); r=np.where(tem)[0]
                    w=(1-g[r])[:,None]*W_BAL[None,:]+g[r][:,None]*wr[None,:]
                    Wout[tem]=w; oof[tem]=sse_rows(w,r)
                cv=rmse(oof)
                if cv<best_m1b[0]: best_m1b=(cv,Wout,oof,(scn,q,a,tau))
cv,mw=report(f"M1b rescue->hi-dis best {best_m1b[3]}", best_m1b[2], best_m1b[1])

# =========================================================== M2 group-conditional affine
print("\n[M2] group-conditional affine (typewell group; shrink toward global by lam)")
best_m2=(1e9,None,None,None)
for lam in [0.0,0.3,0.6,0.85,0.95]:   # lam=shrink to global; 0=pure group,1=global
    for minw in [4,6,10]:
        oof=np.zeros(W); Wout=np.zeros((W,K))
        for te in FOLDS:
            tr=fold!=te; tem=fold==te
            wg=wall_fold(te)
            for gid in np.unique(grp[tem]):
                trg=tr&(grp==gid); teg=tem&(grp==gid)
                if trg.sum()>=minw:
                    wgrp=affine(G[trg].sum(0))
                else:
                    wgrp=wg
                w=(1-lam)*wgrp+lam*wg
                w=w/w.sum() if False else w  # affine already sums to 1 (both do)
                r=np.where(teg)[0]
                Wout[teg]=w; oof[teg]=sse_rows(np.tile(w,(len(r),1)),r)
        cv=rmse(oof)
        if cv<best_m2[0]: best_m2=(cv,Wout,oof,(lam,minw))
cv,mw=report(f"M2 group affine best lam,minw={best_m2[3]}", best_m2[2], best_m2[1])

# =========================================================== M3 pf-constrained wall (LB-safe wall)
print("\n[M3] pf-constrained global affine per fold (box pf<=cap): the LB-safe wall")
def affine_pfcap(Gw, pf_lo, pf_hi):
    return affine(Gw, bounds=[(pf_lo,pf_hi),(-0.3,1.4),(-0.3,1.4),(-0.6,0.1)])
for pf_lo in [0.25,0.30,0.374]:
    oof=np.zeros(W); Wout=np.zeros((W,K))
    for te in FOLDS:
        tr=fold!=te; tem=fold==te
        w=affine_pfcap(G[tr].sum(0), pf_lo, 1.4)
        r=np.where(tem)[0]; Wout[tem]=w; oof[tem]=sse_rows(np.tile(w,(len(r),1)),r)
    report(f"M3 pf>={pf_lo} global", oof, Wout)

# =========================================================== M4 pf-preserving per-well ridge
print("\n[M4] honest-objective per-well ridge in pf-preserving subspace (mean pf held ~balanced)")
# Deviation basis that keeps pf weight FIXED: only move hgb<->cnn<->pers, pf row of D = 0.
# tangent vectors with sum=0 AND pf-component=0 -> span{ (0,1,-1,0), (0,1,1,-2) }? need sum0.
# use e_hc=(0,1,-1,0)/rt2 and e_hp=(0,1,0,-1)/rt2 (both sum0, pf comp 0). Not orthonormal-> GS.
v1=np.array([0,1,-1,0.]); v1/=np.linalg.norm(v1)
v2=np.array([0,1,0,-1.]); v2=v2-(v2@v1)*v1; v2/=np.linalg.norm(v2)
Dpf=np.column_stack([v1,v2])   # (4,2), pf row =0 -> pf weight never changes
Xk=['dis_pf_hgb','dis_pf_cnn','dis_hgb_cnn','spread3','n_eval','md_span','absdz_mean','dz_std']
Xraw=np.column_stack([feat[k] for k in Xk])
def ridge_pf_oof(lam, center):  # center: 'bal' or 'wall'
    oof=np.zeros(W); Wout=np.zeros((W,K)); km1=Dpf.shape[1]; p=Xraw.shape[1]
    for te in FOLDS:
        tr=fold!=te; tem=fold==te
        mu,sd=Xraw[tr].mean(0),Xraw[tr].std(0)+1e-9; Xz=(Xraw-mu)/sd
        w0 = W_BAL.copy() if center=='bal' else wall_fold(te)
        Hs=np.zeros((km1*p,km1*p)); bs=np.zeros(km1*p)
        for i in np.where(tr)[0]:
            Gi=G[i]; b_i=Dpf.T@(Gi@w0); H_i=Dpf.T@Gi@Dpf; x=Xz[i]
            Hs+=np.kron(np.outer(x,x),H_i); bs+=np.kron(x,b_i)
        P=np.linalg.solve(Hs+lam*np.eye(km1*p),-bs); M=P.reshape(p,km1).T
        a=(M@Xz[tem].T).T; w=w0[None,:]+a@Dpf.T
        r=np.where(tem)[0]; Wout[tem]=w; oof[tem]=sse_rows(w,r)
    return oof,Wout
for center in ['bal','wall']:
    best=(1e9,None,None,None)
    for lam in [1e12,1e10,1e9,3e8,1e8,3e7,1e7]:
        oof,Wout=ridge_pf_oof(lam,center)
        cv=rmse(oof)
        if cv<best[0]: best=(cv,Wout,oof,lam)
    report(f"M4 pf-fixed ridge center={center} lam={best[3]:.0e}", best[2], best[1])

# =========================================================== M5 group rescue centered on balanced
print("\n[M5] group-conditional rescue centered on balanced (move only high-disagree groups)")
best_m5=(1e9,None,None,None)
for lam in [0.0,0.3,0.6]:
    for minw in [6,10]:
        oof=np.zeros(W); Wout=np.zeros((W,K))
        for te in FOLDS:
            tr=fold!=te; tem=fold==te
            wg=wall_fold(te)
            for gid in np.unique(grp[tem]):
                trg=tr&(grp==gid); teg=tem&(grp==gid)
                wgrp=affine(G[trg].sum(0)) if trg.sum()>=minw else W_BAL.copy()
                w=(1-lam)*wgrp+lam*W_BAL
                r=np.where(teg)[0]; Wout[teg]=w; oof[teg]=sse_rows(np.tile(w,(len(r),1)),r)
        cv=rmse(oof)
        if cv<best_m5[0]: best_m5=(cv,Wout,oof,(lam,minw))
report(f"M5 group->bal best {best_m5[3]}", best_m5[2], best_m5[1])

print("\n" + "="*100)
print(f"REFERENCE: WALL={WALL:.4f}  balanced={rmse(sse_of(W_BAL)):.4f}")
print("="*100)

# save best candidates for projection check
np.savez(os.path.join(HERE,'a5_results.npz'),
         m1_oof=best_m1[2], m1_W=best_m1[1],
         m2_oof=best_m2[2], m2_W=best_m2[1],
         wall=WALL)
print("saved a5_results.npz")
