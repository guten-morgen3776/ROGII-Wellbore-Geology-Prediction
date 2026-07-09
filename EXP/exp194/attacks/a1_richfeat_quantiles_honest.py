"""
Honest nested test of the deepest optimistic dip: the per-well pairwise-disagreement QUANTILES
subset (optimistic -0.066). Does it survive honest nested lam selection? thin-tail? projection?
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import lib194 as L
import a1_richfeat_build as RB

D = L.load()
G, n, wid, fold, W, K = D['G'], D['n'], D['wid'], D['fold'], D['W'], L.K
FOLDS = sorted(set(fold.tolist())); Ntot = n.sum()
def tb(k):
    Dm=np.zeros((k,k-1))
    for j in range(k-1):
        v=np.zeros(k); v[:j+1]=1.0; v[j+1]=-(j+1); Dm[:,j]=v/np.linalg.norm(v)
    return Dm
DB=tb(K)
def sse_of(w):
    w=np.asarray(w,float); return np.einsum('a,wab,b->w',w,G,w) if w.ndim==1 else np.einsum('wa,wab,wb->w',w,G,w)
def pooled(sse,mask=None):
    return float(np.sqrt((sse.sum() if mask is None else sse[mask].sum())/(Ntot if mask is None else n[mask].sum())))
SSE_GAFF=np.zeros(W)
for te in FOLDS:
    tr=fold!=te; m=fold==te; SSE_GAFF[m]=sse_of(L.affine_qp(G[tr].sum(0)))[m]
WALL=pooled(SSE_GAFF)
Gsum=G.sum(0); W_G_all=L.affine_qp(Gsum)
diff_w=np.sqrt(np.einsum('a,wab,b->w',W_G_all,G,W_G_all)/np.maximum(n,1)); easy=diff_w<6.0

Xrich,keys=RB.build(D,save=False); kidx={k:i for i,k in enumerate(keys)}
SK=['ab_q10','ab_q50','ab_q90','ac_q10','ac_q50','ac_q90','bc_q10','bc_q50','bc_q90']
X=Xrich[:,[kidx[k] for k in SK]]

def fit(tr_idx,lam,mu,sd):
    Xz=(X-mu)/sd; wg=L.affine_qp(G[tr_idx].sum(0)); p=X.shape[1]; km1=K-1
    Hs=np.zeros((km1*p,km1*p)); bs=np.zeros(km1*p)
    for i in tr_idx:
        Gi=G[i]; Hs+=np.kron(np.outer(Xz[i],Xz[i]),DB.T@Gi@DB); bs+=np.kron(Xz[i],DB.T@(Gi@wg))
    P=np.linalg.solve(Hs+lam*np.eye(km1*p),-bs); return wg,P.reshape(p,km1).T
def apply_w(wg,M,mu,sd,rows):
    Xz=(X-mu)/sd; a=(M@Xz[rows].T).T; return wg[None,:]+a@DB.T
LAMS=[3e10,1e10,3e9,1e9,3e8,1e8]

# nested
oof=np.zeros(W); Wout=np.zeros((W,K)); chosen={}
for te in FOLDS:
    trm=fold!=te; inner=[f for f in FOLDS if f!=te]
    bl,bc=None,1e9
    for lam in LAMS:
        s,nn=0.,0.
        for iv in inner:
            itr=np.where(trm&(fold!=iv))[0]; iva=np.where(fold==iv)[0]
            mu,sd=X[itr].mean(0),X[itr].std(0)+1e-9; wg,M=fit(itr,lam,mu,sd)
            w=apply_w(wg,M,mu,sd,iva); s+=np.einsum('wa,wab,wb->w',w,G[iva],w).sum(); nn+=n[iva].sum()
        cv=np.sqrt(s/nn)
        if cv<bc: bc,bl=cv,lam
    chosen[te]=bl
    tri=np.where(trm)[0]; tem=np.where(fold==te)[0]
    mu,sd=X[tri].mean(0),X[tri].std(0)+1e-9; wg,M=fit(tri,bl,mu,sd)
    w=apply_w(wg,M,mu,sd,tem); Wout[tem]=w; oof[tem]=np.einsum('wa,wab,wb->w',w,G[tem],w)
cvn=pooled(oof)
print(f'wall={WALL:.4f}')
print(f'quantiles NESTED honest OOF = {cvn:.4f}  dVsWall={cvn-WALL:+.4f}  chosen lam={ {k:f"{v:.0e}" for k,v in chosen.items()} }')

# thin-tail + bootstrap + easy + projection on nested winner
dsse=SSE_GAFF-oof; tot=dsse.sum(); o=np.argsort(dsse)[::-1]
t10=dsse[o[:10]].sum()/tot*100 if tot>0 else float('nan')
rng=np.random.default_rng(0); dd=np.empty(20000)
for i in range(20000):
    idx=rng.integers(0,W,52); dd[i]=np.sqrt(oof[idx].sum()/n[idx].sum())-np.sqrt(SSE_GAFF[idx].sum()/n[idx].sum())
eh=pooled(oof,easy)-pooled(SSE_GAFF,easy)
W_GAFF_OOF=np.zeros((W,K))
for te in FOLDS:
    tr=fold!=te; m=fold==te; W_GAFF_OOF[m]=L.affine_qp(G[tr].sum(0))
cvp,_=L.project_cv(D,Wout); cvpw,_=L.project_cv(D,W_GAFF_OOF)
print(f'  thin-tail top10gain={t10:.0f}% (net tot SSE gain={tot:.0f}, improved={int((dsse>1e-6).sum())} hurt={int((dsse<-1e-6).sum())})')
print(f'  52-boot mean={dd.mean():+.4f} P(imp)={100*(dd<0).mean():.0f}% p5={np.quantile(dd,.05):+.3f} p95={np.quantile(dd,.95):+.3f}')
print(f'  easyHarm={eh:+.4f}   projection: winner={cvp:.4f} wall={cvpw:.4f} dVsWall={cvp-cvpw:+.4f}')

# also the OPTIMISTIC single-lam best for the record
best=(None,1e9,None)
for lam in LAMS:
    of=np.zeros(W); Wo=np.zeros((W,K))
    for te in FOLDS:
        tr=np.where(fold!=te)[0]; tem=np.where(fold==te)[0]
        mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9; wg,M=fit(tr,lam,mu,sd)
        w=apply_w(wg,M,mu,sd,tem); Wo[tem]=w; of[tem]=np.einsum('wa,wab,wb->w',w,G[tem],w)
    cv=pooled(of)
    if cv<best[1]: best=(lam,cv,Wo)
print(f'  (ref) OPTIMISTIC single-lam best outer = {best[1]:.4f} at lam={best[0]:.0e}')
# thin-tail of the optimistic one too
of=np.einsum('wa,wab,wb->w',best[2],G,best[2]); dsse2=SSE_GAFF-of; tot2=dsse2.sum(); o2=np.argsort(dsse2)[::-1]
print(f'    optimistic thin-tail top10gain={dsse2[o2[:10]].sum()/tot2*100:.0f}% improved={int((dsse2>1e-6).sum())} hurt={int((dsse2<-1e-6).sum())}  easyHarm={pooled(of,easy)-pooled(SSE_GAFF,easy):+.4f}')
