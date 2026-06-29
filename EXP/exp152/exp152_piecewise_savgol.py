"""
exp152 seeds (2) piecewise/per-segment projection and (3) SavGol combos.
On honest 773 OOF. Reports pooled RMSE + diffuse_screen for gains.
"""
import sys
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
import numpy as np
import postproc
from scipy.signal import savgol_filter

D = H.load()
t = D["target"]; well = D["well"]; md_since = D["md_since"]; dz = D["dz"]
def rm(p): return H.rmse(p, t)
def best_convex(a, b, grid=None):
    if grid is None: grid = np.linspace(0,1,41)
    best=(1e9,None)
    for w in grid:
        r=rm(w*a+(1-w)*b)
        if r<best[0]: best=(r,w)
    return best

r0,w0=best_convex(D["proj_aug"],D["u2net_ks"])
HEAD=w0*D["proj_aug"]+(1-w0)*D["u2net_ks"]
print("HEADLINE",r0,"w",w0)
print("stack-blend",rm(D["blend"]))
print()

bounds = postproc.well_bounds(well)

# ============================================================ (2) piecewise projection
# Fit robust low-deg poly to dU=pred+dz on s=md_since/max but with B pieces (breakpoints in s).
def project_piecewise(pred, deg=2, raw_w=0.45, npieces=2, iters=4, overlap=0.1):
    out=np.asarray(pred,float).copy()
    for s0,e0 in bounds:
        n=e0-s0
        if n<(deg+2)*npieces: continue
        ms=md_since[s0:e0]; denom=ms.max()
        if not np.isfinite(denom) or denom<=0: continue
        s=ms/denom
        dU=out[s0:e0]+dz[s0:e0]
        fitfull=np.empty(n); cnt=np.zeros(n)
        edges=np.linspace(0,1,npieces+1)
        acc=np.zeros(n)
        for k in range(npieces):
            lo=edges[k]-overlap; hi=edges[k+1]+overlap
            mask=(s>=lo)&(s<=hi)
            if mask.sum()<deg+2:
                mask=np.ones(n,bool)
            f=postproc._robfit(s[mask],dU[mask],deg=deg,iters=iters)
            # evaluate fit on assigned region only
            assign=(s>=edges[k])&(s<=edges[k+1]) if k<npieces-1 else (s>=edges[k])
            # need poly coefs to eval on assign region; refit returns values only on mask -> redo with coefs
            ss=s[mask]; yy=dU[mask]
            c=np.polyfit(ss,yy,deg)
            for _ in range(iters):
                r=yy-np.polyval(c,ss); sc=np.median(np.abs(r))*1.4826+1e-6
                w=1.0/(1.0+(r/(2.0*sc))**2); c=np.polyfit(ss,yy,deg,w=w)
            vals=np.polyval(c,s[assign])
            acc[assign]+=vals; cnt[assign]+=1
        cnt[cnt==0]=1
        fitfull=acc/cnt
        delta_fit=fitfull-dz[s0:e0]
        cand=raw_w*out[s0:e0]+(1-raw_w)*delta_fit
        if np.all(np.isfinite(cand)): out[s0:e0]=cand
    return out

print("=== (2) piecewise projection ===")
for arm,name in [(D["blend"],"stack-blend"),(HEAD,"headline")]:
    print(f"-- {name} base={rm(arm):.4f}  global-proj(d4,0.45)={rm(H.project(arm,D,deg=4,raw_w=0.45)):.4f}")
    res=[]
    for npc in [2,3]:
        for deg in [2,3]:
            for rw in [0.25,0.45]:
                res.append((npc,deg,rw,rm(project_piecewise(arm,deg=deg,raw_w=rw,npieces=npc))))
    res.sort(key=lambda x:x[3])
    for npc,deg,rw,r in res[:4]:
        print(f"    pieces={npc} deg={deg} raw_w={rw} -> {r:.4f}")
print()

# ============================================================ (2b) piecewise-monotone (isotonic-ish) on dU
# eval-zone TVT is roughly flat/slowly-varying; enforce monotone trend of dU isn't natural (dip can be either sign).
# Instead: robust poly on dU but with a slope-clamp to avoid overshoot. Try shrinking high-deg toward deg2.
def project_blend_degs(pred, raw_w=0.45):
    out=np.asarray(pred,float).copy()
    for s0,e0 in bounds:
        n=e0-s0
        if n<6: continue
        ms=md_since[s0:e0]; denom=ms.max()
        if denom<=0 or not np.isfinite(denom): continue
        s=ms/denom; dU=out[s0:e0]+dz[s0:e0]
        f2=postproc._robfit(s,dU,deg=2); f4=postproc._robfit(s,dU,deg=min(4,n-2))
        fit=0.5*f2+0.5*f4
        cand=raw_w*out[s0:e0]+(1-raw_w)*(fit-dz[s0:e0])
        if np.all(np.isfinite(cand)): out[s0:e0]=cand
    return out
print("=== (2b) deg2/deg4 avg projection (curvature shrink) ===")
for arm,name in [(D["blend"],"stack-blend"),(HEAD,"headline")]:
    print(f"  {name}: base={rm(arm):.4f}  deg2&4avg(0.45)={rm(project_blend_degs(arm,0.45)):.4f}  pure-d4={rm(H.project(arm,D,deg=4,raw_w=0.45)):.4f}")
print()

# ============================================================ (3) SavGol combos
print("=== (3) SavGol smoothing combos ===")
def savgol_arm(pred, win, poly, blendw=1.0):
    sm=postproc.savgol_blend(pred, well, win=win, poly=poly)
    return blendw*sm+(1-blendw)*pred
for arm,name in [(D["blend"],"stack-blend"),(HEAD,"headline"),(D["u2net_ks"],"u2net_ks")]:
    print(f"-- {name} base={rm(arm):.4f}")
    res=[]
    for win in [11,21,51,101,201]:
        for poly in [2,3]:
            res.append((win,poly,rm(savgol_arm(arm,win,poly))))
    res.sort(key=lambda x:x[2])
    for win,poly,r in res[:3]:
        print(f"    win={win} poly={poly} -> {r:.4f} (delta {r-rm(arm):+.5f})")
print()

# (3b) SavGol AFTER projection (proj then smooth) on best stack
print("=== (3b) projection then SavGol ===")
pj=H.project(D["blend"],D,deg=4,raw_w=0.45)
print("  proj(stack)=",rm(pj))
for win in [17,51,101]:
    print(f"    +savgol win={win}: {rm(savgol_arm(pj,win,3)):.4f}")
