"""a5_balanced_center — exploration of the landscape.

Confirm baselines, oracle stats, and the pf/hgb tradeoff frontier (global affine
with a forced mean-pf constraint). Also measure how learnable the oracle per-well
weight deviations are from leak-free features (upper-bound diagnostic).
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
import lib194 as L

C = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
G, n, wid, fold, grp = C['G'], C['n'], C['wid'], C['fold'], C['grp']
W_GAFF, W_BAL = C['W_GAFF'], C['W_BALANCED']
W_ORACLE, W_GAFF_OOF, SSE_GAFF_OOF = C['W_ORACLE'], C['W_GAFF_OOF'], C['SSE_GAFF_OOF']
FOLDS = sorted(set(fold.tolist()))
W = len(wid); K = 4
feat = {k[5:]: C[k] for k in C.files if k.startswith('feat_')}

def sse_of(w):
    w = np.asarray(w, float)
    if w.ndim == 1:
        return np.einsum('a,wab,b->w', w, G, w)
    return np.einsum('wa,wab,wb->w', w, G, w)

def rmse(sse, mask=None):
    if mask is None:
        return float(np.sqrt(sse.sum()/n.sum()))
    return float(np.sqrt(sse[mask].sum()/n[mask].sum()))

print("="*90)
print("BASELINES")
print("="*90)
for i,a in enumerate(L.ARM):
    e=np.zeros(K); e[i]=1
    print(f"  standalone {a:5s} CV={rmse(sse_of(e)):.4f}")
print(f"  W_BALANCED {W_BAL.round(3)}  CV={rmse(sse_of(W_BAL)):.4f}")
print(f"  W_GAFF     {W_GAFF.round(3)}  CV(in-sample)={rmse(sse_of(W_GAFF)):.4f}")
print(f"  WALL global affine 5fold OOF raw = {rmse(SSE_GAFF_OOF):.4f}")

# oracle stats
print("\n" + "="*90)
print("ORACLE (in-sample convex per-well, target-fit ceiling)")
print("="*90)
sse_or = sse_of(W_ORACLE)
print(f"  oracle CV (in-sample) = {rmse(sse_or):.4f}")
print(f"  oracle mean weights   = {W_ORACLE.mean(0).round(3)}")
print(f"  oracle median weights = {np.median(W_ORACLE,0).round(3)}")
# distribution of pf weight in oracle
pf_or = W_ORACLE[:,0]
print(f"  oracle pf weight: mean={pf_or.mean():.3f} frac(pf>0.3)={np.mean(pf_or>0.3):.2f} "
      f"frac(pf>0.5)={np.mean(pf_or>0.5):.2f} frac(pf==0)={np.mean(pf_or<1e-6):.2f}")

# W_GAFF_OOF mean
print(f"\n  W_GAFF_OOF mean weights = {W_GAFF_OOF.mean(0).round(3)}")

# ---- constrained global affine: force mean pf weight ----
print("\n" + "="*90)
print("GLOBAL AFFINE with FORCED pf weight (cost of keeping pf high, global)")
print("="*90)
from scipy.optimize import minimize
Gsum = G.sum(0)
def affine_pf_fixed(Gw, pf_val, ridge=1e-7):
    k=Gw.shape[0]; Gr=Gw+ridge*np.eye(k)
    f=lambda w: float(w@Gw@w); jac=lambda w: 2*Gr@w
    cons=[{'type':'eq','fun':lambda w:w.sum()-1.0,'jac':lambda w:np.ones(k)},
          {'type':'eq','fun':lambda w:w[0]-pf_val,'jac':lambda w:np.array([1.,0,0,0])}]
    bnds=[(-0.3,1.4)]*3+[(-0.6,0.1)]
    best=None
    for w0 in [np.array([pf_val,0.7-pf_val*0+0.5,0.3,-0.1]), np.array([pf_val,0.5,0.3,1-pf_val-0.8])]:
        w0=w0.copy(); w0[0]=pf_val; w0[3]=1-w0[:3].sum()
        try:
            r=minimize(f,w0,jac=jac,bounds=bnds,constraints=cons,method='SLSQP',
                       options={'maxiter':500,'ftol':1e-14})
            if r.success and (best is None or r.fun<best.fun): best=r
        except Exception: pass
    return best.x if best else None

for pf_val in [0.0, 0.05, 0.125, 0.20, 0.30, 0.374, 0.45, 0.55]:
    w=affine_pf_fixed(Gsum, pf_val)
    if w is not None:
        print(f"  pf={pf_val:.3f} -> w={w.round(3)}  CV(in-sample)={rmse(sse_of(w)):.4f}")

# ---- learnability of oracle deviations from leak-free feats ----
print("\n" + "="*90)
print("LEARNABILITY: corr of leak-free feats with oracle per-well pf-weight deviation")
print("="*90)
dev_pf = W_ORACLE[:,0] - W_GAFF[0]   # how much oracle wants pf above the global
lf = ['dis_pf_hgb','dis_pf_cnn','dis_hgb_cnn','spread3','n_eval','md_span','absdz_mean','dz_std']
for k in lf:
    r = np.corrcoef(feat[k], dev_pf)[0,1]
    print(f"  corr({k:12s}, oracle pf-dev) = {r:+.3f}")
# also corr with which arm is best (oracle argmax among 3 real)
best_arm = np.argmax(-np.array([ [W_ORACLE[i]@G[i]@np.eye(K)[a]*0 for a in range(3)] for i in range(W)]),axis=1) if False else None

print("\ndone")
