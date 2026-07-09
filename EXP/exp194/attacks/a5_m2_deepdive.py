"""a5 — deep-dive on M2 (group-conditional affine), the only method that beat the wall.

Checks:
 1. Sanity: lam=1.0 (full global) must == wall 8.1551.
 2. Full lam x minw sweep (robustness — is the win broad or a single lucky config?).
 3. Nested lambda: choose lam by INNER OOF (no tuning on outer eval) -> honest single number.
 4. Thin-tail: is the gain concentrated in a few wells (won't transfer) or broad?
 5. Bootstrap 52-well draws vs wall (public-LB transfer proxy).
 6. Projected CV (exp094).
 7. LEAK stress-test: does train-group affine weight actually predict holdout-group optimal?
    (correlate per-group train-weight vs holdout-oracle-weight across groups.)
 8. Mean pf weight (deploy relevance for strategy a5).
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
SSE_GAFF_OOF = C['SSE_GAFF_OOF']
FOLDS = sorted(set(fold.tolist()))
W = len(wid); K = 4
WALL = float(np.sqrt(SSE_GAFF_OOF.sum()/n.sum()))

def sse_rows(w_rows, rows):
    return np.einsum('wa,wab,wb->w', w_rows, G[rows], w_rows)
def rmse(sse, mask=None):
    if mask is None: return float(np.sqrt(sse.sum()/n.sum()))
    return float(np.sqrt(sse[mask].sum()/n[mask].sum()))

def affine(Gw, ridge=1e-8):
    k=Gw.shape[0]; Gr=Gw+ridge*np.eye(k); bounds=[(-0.3,1.4)]*3+[(-0.6,0.1)]
    f=lambda w: float(w@Gw@w); jac=lambda w: 2*Gr@w
    cons=[{'type':'eq','fun':lambda w:w.sum()-1.0,'jac':lambda w:np.ones(k)}]
    try:
        inv1=np.linalg.solve(Gr,np.ones(k)); wcf=inv1/inv1.sum()
    except Exception: wcf=np.full(k,1/k)
    best=None
    for w0 in [wcf, W_BAL.copy()]:
        try:
            r=minimize(f,w0,jac=jac,bounds=bounds,constraints=cons,method='SLSQP',
                       options={'maxiter':500,'ftol':1e-14})
            if r.success and (best is None or r.fun<best.fun): best=r
        except Exception: pass
    return best.x if best else W_BAL.copy()

def group_oof(lam, minw, folds_arr):
    """group-conditional affine, shrink lam to global, on a given fold array."""
    oof=np.zeros(W); Wout=np.zeros((W,K))
    for te in sorted(set(folds_arr.tolist())):
        tr=folds_arr!=te; tem=folds_arr==te
        wg=affine(G[tr].sum(0))
        for gid in np.unique(grp[tem]):
            trg=tr&(grp==gid); teg=tem&(grp==gid)
            wgrp=affine(G[trg].sum(0)) if trg.sum()>=minw else wg
            w=(1-lam)*wgrp+lam*wg
            r=np.where(teg)[0]; Wout[teg]=w; oof[teg]=sse_rows(np.tile(w,(len(r),1)),r)
    return oof, Wout

print(f"WALL raw = {WALL:.4f}")
print("\n[1] SANITY lam=1.0 (full global) should reproduce wall:")
oof,_=group_oof(1.0, 6, fold); print(f"    lam=1.0 -> {rmse(oof):.4f}  (expect {WALL:.4f})")

print("\n[2] FULL lam x minw sweep (raw OOF CV; dWall):")
print("     minw\\lam  " + "  ".join(f"{l:>7.2f}" for l in [0.0,0.3,0.5,0.6,0.7,0.85,0.95]))
grid={}
for minw in [4,6,10,15]:
    row=[]
    for lam in [0.0,0.3,0.5,0.6,0.7,0.85,0.95]:
        oof,Wout=group_oof(lam,minw,fold); cv=rmse(oof); grid[(minw,lam)]=(cv,oof,Wout); row.append(cv)
    print(f"     {minw:>4d}     " + "  ".join(f"{c:7.4f}" for c in row))

# count configs that beat wall
beat=[(k,v[0]) for k,v in grid.items() if v[0]<WALL]
print(f"\n     configs beating wall (< {WALL:.4f}): {len(beat)} / {len(grid)}")
for k,c in sorted(beat,key=lambda x:x[1]):
    print(f"        minw={k[0]} lam={k[1]}: {c:.4f} ({c-WALL:+.4f})")

print("\n[3] NESTED lambda (choose lam,minw by INNER OOF within train; honest single number):")
# For each outer fold te: split remaining 4 folds, do inner OOF over lam,minw grid, pick best, apply to te.
LAMS=[0.0,0.3,0.5,0.6,0.7,0.85,0.95]; MINWS=[6,10]
def inner_group_oof(lam,minw,tr_wells):
    """OOF within the train set only, using the same 5-fold labels restricted to train."""
    inner=np.zeros(W); mask_tr=tr_wells
    inner_folds=sorted(set(fold[mask_tr].tolist()))
    for vf in inner_folds:
        itr=mask_tr&(fold!=vf); ite=mask_tr&(fold==vf)
        if ite.sum()==0: continue
        wg=affine(G[itr].sum(0))
        for gid in np.unique(grp[ite]):
            trg=itr&(grp==gid); teg=ite&(grp==gid)
            wgrp=affine(G[trg].sum(0)) if trg.sum()>=minw else wg
            w=(1-lam)*wgrp+lam*wg; r=np.where(teg)[0]; inner[teg]=sse_rows(np.tile(w,(len(r),1)),r)
    return rmse(inner, mask_tr)
oof_nested=np.zeros(W); Wnested=np.zeros((W,K)); picks=[]
for te in FOLDS:
    tr=fold!=te
    best=(1e9,None)
    for lam in LAMS:
        for minw in MINWS:
            cv_in=inner_group_oof(lam,minw,tr)
            if cv_in<best[0]: best=(cv_in,(lam,minw))
    lam,minw=best[1]; picks.append((te,lam,minw,round(best[0],4)))
    # refit on full train, apply to te
    tem=fold==te; wg=affine(G[tr].sum(0))
    for gid in np.unique(grp[tem]):
        trg=tr&(grp==gid); teg=tem&(grp==gid)
        wgrp=affine(G[trg].sum(0)) if trg.sum()>=minw else wg
        w=(1-lam)*wgrp+lam*wg; r=np.where(teg)[0]; Wnested[teg]=w; oof_nested[teg]=sse_rows(np.tile(w,(len(r),1)),r)
print(f"    inner picks (fold,lam,minw,innerCV): {picks}")
print(f"    NESTED honest OOF = {rmse(oof_nested):.4f}  dWall={rmse(oof_nested)-WALL:+.4f}  meanPf={Wnested[:,0].mean():.3f}")

# pick best fixed config for the remaining analyses
bk=min(grid,key=lambda k:grid[k][0]); cv_best,oof_best,W_best=grid[bk]
print(f"\n    (best fixed config minw={bk[0]} lam={bk[1]}: {cv_best:.4f}, meanW={W_best.mean(0).round(3)})")

print("\n[4] THIN-TAIL (gain distribution vs wall):")
dsse = SSE_GAFF_OOF - oof_best   # positive = M2 better
tot=dsse.sum(); o=np.argsort(dsse)[::-1]
print(f"    total SSE reduction = {tot:.1f}   (over {W} wells)")
for kk in [5,10,20,50]:
    print(f"    top{kk:3d} wells account for {dsse[o[:kk]].sum()/tot*100:5.1f}% of gain")
print(f"    wells improved={int((dsse>1e-6).sum())}  hurt={int((dsse<-1e-6).sum())}")

print("\n[5] BOOTSTRAP 52-well draws vs wall (LB transfer proxy):")
rng=np.random.default_rng(0); it=20000; d=np.empty(it)
for i in range(it):
    idx=rng.integers(0,W,52)
    d[i]=np.sqrt(oof_best[idx].sum()/n[idx].sum())-np.sqrt(SSE_GAFF_OOF[idx].sum()/n[idx].sum())
print(f"    mean={d.mean():+.4f}  P(improve)={100*(d<0).mean():.0f}%  p5={np.quantile(d,.05):+.3f} p95={np.quantile(d,.95):+.3f}")

print("\n[6] PROJECTED CV (exp094):")
try:
    D=L.load(); cv_p,_=L.project_cv(D, W_best)
    cv_wall_p,_=L.project_cv(D, C['W_GAFF_OOF'])
    print(f"    M2 best +proj = {cv_p:.4f}   wall +proj = {cv_wall_p:.4f}   dProj={cv_p-cv_wall_p:+.4f}")
except Exception as e:
    print("    proj failed:", e)

print("\n[7] LEAK STRESS-TEST: does train-group affine weight predict holdout-group optimum?")
# For each group with enough wells split across folds: compute train-half affine weight and
# holdout-half affine weight (both in-sample on their halves) and correlate across groups.
# If groups have a STABLE optimal weight, train-weight ~ holdout-weight (r high) -> genuine signal.
# If not, the OOF gain is exploiting per-well noise that averages within a fold-split -> fragile.
tr_w=[]; ho_w=[]; gsz=[]
for gid in np.unique(grp):
    m=grp==gid
    if m.sum()<8: continue
    idx=np.where(m)[0]; half=len(idx)//2
    a=idx[:half]; b=idx[half:]
    wa=affine(G[a].sum(0)); wb=affine(G[b].sum(0))
    tr_w.append(wa); ho_w.append(wb); gsz.append(m.sum())
tr_w=np.array(tr_w); ho_w=np.array(ho_w)
for j,name in enumerate(L.ARM):
    r=np.corrcoef(tr_w[:,j],ho_w[:,j])[0,1]
    print(f"    group-weight split-half corr [{name:4s}] = {r:+.3f}")
print(f"    (n groups tested = {len(tr_w)})")

print("\n" + "="*80)
print(f"SUMMARY: wall={WALL:.4f}  M2 best raw={cv_best:.4f}  M2 nested={rmse(oof_nested):.4f}  meanPf={W_best[:,0].mean():.3f}")
np.savez(os.path.join(HERE,'a5_m2.npz'), oof_best=oof_best, W_best=W_best, oof_nested=oof_nested, cv_best=cv_best, wall=WALL)
