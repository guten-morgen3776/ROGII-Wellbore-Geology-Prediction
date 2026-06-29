"""
exp152 — combine the best geometric-postproc moves and validate (nested CV + diffuse screen).
Candidates:
  A. headline = convex(proj_aug, u2net_ks)             -> 7.977
  B. project u2net_ks first, then convex with proj_aug
  C. project the final headline blend (global)
  D. project u2net first AND project final blend
  E. NNLS over {proj_aug, u2net_ks_projected, ...}
  F. piecewise projection on final blend
Validate winners with nested_convex_blend (fold-fit) so the projection params aren't overfit
(projection params are fixed deg/raw_w, only blend weight is fit; we also re-fit blend per fold).
"""
import sys
sys.path.insert(0,"/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
import numpy as np, postproc
from scipy.optimize import nnls

D=H.load(); t=D["target"]; well=D["well"]; group=D["group"]
def rm(p): return H.rmse(p,t)
def best_convex(a,b,grid=None):
    if grid is None: grid=np.linspace(0,1,81)
    best=(1e9,None)
    for w in grid:
        r=rm(w*a+(1-w)*b)
        if r<best[0]: best=(r,w)
    return best

PA=D["proj_aug"]; U=D["u2net_ks"]
Uproj=H.project(U,D,deg=4,raw_w=0.35)   # best from sweep
print("proj_aug",rm(PA)," u2net_ks",rm(U)," u2net_proj",rm(Uproj))

rA,wA=best_convex(PA,U)
HEAD=wA*PA+(1-wA)*U
print(f"A headline convex(proj_aug,u2net): w={wA:.3f} -> {rA:.4f}")

rB,wB=best_convex(PA,Uproj)
B=wB*PA+(1-wB)*Uproj
print(f"B convex(proj_aug, u2net_proj): w={wB:.3f} -> {rB:.4f}")

# C project final headline
C=H.project(HEAD,D,deg=5,raw_w=0.55)
print(f"C project final headline (d5,0.55): {rm(C):.4f}")

# D project B's final blend too
D_=H.project(B,D,deg=5,raw_w=0.55)
print(f"D project(B) (d5,0.55): {rm(D_):.4f}")

# piecewise on B
def project_piecewise(pred,deg=3,raw_w=0.45,npieces=3,iters=4,overlap=0.1):
    out=np.asarray(pred,float).copy(); md=D["md_since"]; dz=D["dz"]
    for s0,e0 in postproc.well_bounds(well):
        n=e0-s0
        if n<(deg+2)*npieces: continue
        ms=md[s0:e0]; den=ms.max()
        if not np.isfinite(den) or den<=0: continue
        s=ms/den; dU=out[s0:e0]+dz[s0:e0]
        edges=np.linspace(0,1,npieces+1); acc=np.zeros(n); cnt=np.zeros(n)
        for k in range(npieces):
            lo=edges[k]-overlap; hi=edges[k+1]+overlap
            mask=(s>=lo)&(s<=hi)
            if mask.sum()<deg+2: mask=np.ones(n,bool)
            ss=s[mask]; yy=dU[mask]; c=np.polyfit(ss,yy,deg)
            for _ in range(iters):
                r=yy-np.polyval(c,ss); sc=np.median(np.abs(r))*1.4826+1e-6
                w=1.0/(1.0+(r/(2.0*sc))**2); c=np.polyfit(ss,yy,deg,w=w)
            assign=(s>=edges[k])&(s<=edges[k+1]) if k<npieces-1 else (s>=edges[k])
            acc[assign]+=np.polyval(c,s[assign]); cnt[assign]+=1
        cnt[cnt==0]=1; fit=acc/cnt; cand=raw_w*out[s0:e0]+(1-raw_w)*(fit-dz[s0:e0])
        if np.all(np.isfinite(cand)): out[s0:e0]=cand
    return out
F=project_piecewise(B,deg=3,raw_w=0.45,npieces=3)
print(f"F piecewise(B) d3 p3 0.45: {rm(F):.4f}")

# E: NNLS over projected arms
print()
print("=== NNLS (in-sample) over arm sets ===")
def nnls_fit(arms):
    A=np.column_stack(arms); w,_=nnls(A,t); return rm(A@w),w
for label,arms in [
    ("{proj_aug,u2net}", [PA,U]),
    ("{proj_aug,u2net_proj}", [PA,Uproj]),
    ("{proj_aug,u2net,u2net_proj}", [PA,U,Uproj]),
    ("{proj_aug,u2net_proj,proj(stack)}", [PA,Uproj,D["proj"]]),
    ("{proj_aug,u2net_proj,hgb_likpf}", [PA,Uproj,D["hgb_likpf"]]),
]:
    r,w=nnls_fit(arms); print(f"  {label}: {r:.4f}  w={np.round(w,3)}")

# nested-CV (honest) for the best candidates: blend weight fit per fold
print()
print("=== nested-CV honest blend (fold-fit weights; projection params fixed) ===")
# replace arm strings with projected arrays by injecting into D
D["u2net_proj"]=Uproj
for label,armlist in [
    ("{proj_aug,u2net_ks} (baseline)", ["proj_aug","u2net_ks"]),
    ("{proj_aug,u2net_proj}", ["proj_aug","u2net_proj"]),
    ("{proj_aug,u2net,u2net_proj}", ["proj_aug","u2net_ks","u2net_proj"]),
    ("{proj_aug,u2net_proj,proj}", ["proj_aug","u2net_proj","proj"]),
]:
    r,w=H.nested_convex_blend(armlist,D)
    print(f"  {label}: nested {r:.4f}  w={np.round(w,3)}")

# diffuse screens of final candidates vs headline A
print()
print("=== diffuse screens vs headline A (7.977) ===")
for label,p in [("B convex proj-u2net",B),("C proj final",C),("D proj(B)",D_),("F piecewise(B)",F)]:
    s=H.diffuse_screen(p,HEAD,t,well)
    print(f"  {label}: pooled {s['pooled_pred']:.4f}  median_dw {s['median_perwell_delta']:+.4f}  "
          f"n_impr {s['n_improved']}/773  excl5 {s['excl5_gain']:+.4f} excl20 {s['excl20_gain']:+.4f} excl50 {s['excl50_gain']:+.4f}")
