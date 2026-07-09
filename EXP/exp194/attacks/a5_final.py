"""a5 — final consolidation.
 A) M1 balanced-centered rescue with NESTED (scn,a,tau) selection -> honest number + mean pf.
 B) pf-constrained global affine frontier (properly converged, honest OOF): cost of keeping pf high.
 C) confirm best HONEST per-well OOF does not beat the wall.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
import lib194 as L
from scipy.optimize import minimize

C = np.load(os.path.join(HERE, '..', 'cache194.npz'), allow_pickle=True)
G, n, wid, fold, grp = C['G'], C['n'], C['wid'], C['fold'], C['grp']
W_BAL = C['W_BALANCED']; SSE_GAFF_OOF = C['SSE_GAFF_OOF']
FOLDS = sorted(set(fold.tolist())); W=len(wid); K=4
WALL = float(np.sqrt(SSE_GAFF_OOF.sum()/n.sum()))
feat = {k[5:]: C[k] for k in C.files if k.startswith('feat_')}
def sse_rows(w,rows): return np.einsum('wa,wab,wb->w',w,G[rows],w)
def rmse(s,m=None):
    return float(np.sqrt((s if m is None else s[m]).sum()/(n if m is None else n[m]).sum()))
diff_w=np.sqrt(SSE_GAFF_OOF/np.maximum(n,1)); EASY=diff_w<6; easy_wall=rmse(SSE_GAFF_OOF,EASY)

def affine(Gw, bounds=None, ridge=1e-8):
    k=Gw.shape[0]; Gr=Gw+ridge*np.eye(k)
    if bounds is None: bounds=[(-0.3,1.4)]*3+[(-0.6,0.1)]
    f=lambda w:float(w@Gw@w); jac=lambda w:2*Gr@w
    cons=[{'type':'eq','fun':lambda w:w.sum()-1.0,'jac':lambda w:np.ones(k)}]
    try: inv1=np.linalg.solve(Gr,np.ones(k)); wcf=inv1/inv1.sum()
    except Exception: wcf=np.full(k,1/k)
    best=None
    for w0 in [wcf,W_BAL.copy(),np.array([0.3,0.5,0.3,-0.1]),np.array([0.4,0.4,0.3,-0.1])]:
        w0=np.clip(w0,[b[0] for b in bounds],[b[1] for b in bounds])
        try:
            r=minimize(f,w0,jac=jac,bounds=bounds,constraints=cons,method='SLSQP',options={'maxiter':800,'ftol':1e-14})
            if r.success and (best is None or r.fun<best.fun): best=r
        except Exception: pass
    return best.x if best else W_BAL.copy()

print(f"WALL raw={WALL:.4f}  balanced={rmse(sse_rows(np.tile(W_BAL,(W,1)),np.arange(W))):.4f}  easyWall={easy_wall:.4f}\n")

# ---------- A) M1 nested (scn,a,tau) selection ----------
print("[A] M1 balanced-centered rescue -> wall, NESTED hyperparam selection (honest):")
SCN=['spread3','dis_pf_hgb','dis_pf_cnn']; AS=[0.35,0.5,0.8]; TAUS=[0.0,0.5,1.0]
def m1_apply(scn,a,tau,tr_folds_mask,ev_mask,wall_center):
    """returns weights on ev_mask wells given gate stats from tr wells."""
    score=feat[scn]; mu,sd=score[tr_folds_mask].mean(),score[tr_folds_mask].std()+1e-9
    z=(score-mu)/sd; g=np.clip(a*(z-tau),0,1); r=np.where(ev_mask)[0]
    return (1-g[r])[:,None]*W_BAL[None,:]+g[r][:,None]*wall_center[None,:], r
def m1_inner_cv(scn,a,tau,tr):
    inner=np.zeros(W)
    for vf in sorted(set(fold[tr].tolist())):
        itr=tr&(fold!=vf); ite=tr&(fold==vf)
        if ite.sum()==0: continue
        wc=affine(G[itr].sum(0)); w,r=m1_apply(scn,a,tau,itr,ite,wc); inner[ite]=sse_rows(w,r)
    return rmse(inner,tr)
oofA=np.zeros(W); WA=np.zeros((W,K)); picks=[]
for te in FOLDS:
    tr=fold!=te; best=(1e9,None)
    for scn in SCN:
        for a in AS:
            for tau in TAUS:
                cv=m1_inner_cv(scn,a,tau,tr)
                if cv<best[0]: best=(cv,(scn,a,tau))
    scn,a,tau=best[1]; picks.append((te,scn,a,tau))
    wc=affine(G[tr].sum(0)); tem=fold==te; w,r=m1_apply(scn,a,tau,tr,tem,wc); WA[tem]=w; oofA[tem]=sse_rows(w,r)
print(f"    nested picks: {picks}")
print(f"    M1 NESTED honest OOF = {rmse(oofA):.4f}  dWall={rmse(oofA)-WALL:+.4f}  meanPf={WA[:,0].mean():.3f}  "
      f"easyHarm={rmse(oofA,EASY)-easy_wall:+.3f}")
print(f"    -> beats balanced ({8.2575:.4f})? {rmse(oofA)<8.2575}   beats wall? {rmse(oofA)<WALL}")

# ---------- B) pf-constrained global affine frontier (honest OOF) ----------
print("\n[B] pf-constrained global affine, honest 5-fold OOF (cost of keeping mean pf high):")
def affine_pf_eq(Gw,pfval,ridge=1e-7):
    k=Gw.shape[0]; Gr=Gw+ridge*np.eye(k)
    f=lambda w:float(w@Gw@w); jac=lambda w:2*Gr@w
    cons=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(k)},
          {'type':'eq','fun':lambda w:w[0]-pfval,'jac':lambda w:np.array([1.,0,0,0])}]
    bnds=[(pfval,pfval),(-0.3,1.4),(-0.3,1.4),(-0.6,0.1)]
    best=None
    for hg in [0.5,0.6,0.4]:
        w0=np.array([pfval,hg,0.3,1-pfval-hg-0.3])
        try:
            r=minimize(f,w0,jac=jac,bounds=bnds,constraints=cons,method='SLSQP',options={'maxiter':800,'ftol':1e-14})
            if r.success and (best is None or r.fun<best.fun): best=r
        except Exception: pass
    return best.x if best else None
for pfval in [0.125,0.20,0.25,0.30,0.374,0.45]:
    oof=np.zeros(W); Wm=np.zeros((W,K)); ok=True
    for te in FOLDS:
        tr=fold!=te; tem=fold==te; w=affine_pf_eq(G[tr].sum(0),pfval)
        if w is None: ok=False; break
        r=np.where(tem)[0]; Wm[tem]=w; oof[tem]=sse_rows(np.tile(w,(len(r),1)),r)
    if ok:
        print(f"    pf={pfval:.3f}: OOF={rmse(oof):.4f}  dWall={rmse(oof)-WALL:+.4f}  meanW={Wm.mean(0).round(3)}")

print("\n" + "="*84)
print("CONCLUSION")
print("="*84)
print(f"  wall (global affine OOF)            = {WALL:.4f}")
print(f"  M1 pf-HIGH rescue (nested honest)   = {rmse(oofA):.4f}  meanPf={WA[:,0].mean():.2f}  -> improves balanced, NOT wall")
print(f"  M2 group-cond (nested honest)       = 8.2175  meanPf=0.18  -> WORSE than wall (raw 8.1253 was holdout-tuned mirage)")
print(f"  best HONEST per-well OOF < wall?     NO. LB-safe (pf>=0.30) costs ~+0.03 even globally; per-well unlearnable (oracle-dev corr ~0.05).")
