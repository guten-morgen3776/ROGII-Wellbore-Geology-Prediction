"""
exp152 geometric-postprocessing detour.
Extends exp094 projection (-0.075 on stack blend). Tests:
  (1) projection deg/raw_w sweep on U2Net arm (u2net_ks) and on the final headline blend.
  (2) per-segment / piecewise projection.
  (3) SavGol smoothing combos on arms and blend.
  (4) projection in (TVT+Z) physical space vs delta space (note: postproc.projection
      already fits in dU=blend+dz which IS physical (tvt+z) space; this tests pure-delta-space fit).
Everything on honest 773 OOF. Reports pooled RMSE and diffuse_screen for gains.
"""
import sys, os
sys.path.insert(0, "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp152")
import harness as H
import numpy as np
import postproc

D = H.load()
t = D["target"]
well = D["well"]; md_since = D["md_since"]; dz = D["dz"]

def rm(p): return H.rmse(p, t)
def best_convex(a, b, grid=None):
    if grid is None: grid = np.linspace(0, 1, 41)
    best = (1e9, None)
    for w in grid:
        r = rm(w*a + (1-w)*b)
        if r < best[0]: best = (r, w)
    return best

print("=== SANITY ===")
print("persistence:", rm(0*t))
print("proj_aug:", rm(D["proj_aug"]), " u2net_ks:", rm(D["u2net_ks"]), " blend(stack):", rm(D["blend"]))

# headline blend (convex proj_aug + u2net_ks)
r0, w0 = best_convex(D["proj_aug"], D["u2net_ks"])
HEAD = w0*D["proj_aug"] + (1-w0)*D["u2net_ks"]
print(f"HEADLINE blend proj_aug+u2net_ks w={w0:.3f} -> {r0:.4f}")
print()

# ============================================================ (1a) projection on U2Net arm
print("=== (1a) projection sweep on u2net_ks arm ===")
base_u = D["u2net_ks"]
res_u = []
for deg in [2,3,4,5,6]:
    for rw in [0.0,0.15,0.25,0.35,0.45,0.55,0.7]:
        p = H.project(base_u, D, deg=deg, raw_w=rw)
        res_u.append((deg, rw, rm(p)))
res_u.sort(key=lambda x: x[2])
print("best 8 (deg, raw_w, rmse) vs u2net_ks=%.4f:" % rm(base_u))
for deg,rw,r in res_u[:8]:
    print(f"  deg={deg} raw_w={rw:.2f} -> {r:.4f}  (delta {r-rm(base_u):+.4f})")
bdeg,brw,bru = res_u[0]
proj_u = H.project(base_u, D, deg=bdeg, raw_w=brw)
print("diffuse screen (proj_u vs u2net_ks):", H.diffuse_screen(proj_u, base_u, t, well))
print()

# ============================================================ (1b) blend of projected-u2net with proj_aug
print("=== (1b) re-blend: projected-u2net arm with proj_aug ===")
r1, w1 = best_convex(D["proj_aug"], proj_u)
print(f"  proj_aug + proj_u(best) w={w1:.3f} -> {r1:.4f}  (headline {r0:.4f})")
# also project proj_aug arm itself then blend
res_pa=[]
for deg in [3,4,5]:
    for rw in [0.25,0.45]:
        pa=H.project(D["proj_aug"],D,deg=deg,raw_w=rw)
        res_pa.append((deg,rw,rm(pa)))
res_pa.sort(key=lambda x:x[2])
print("  project proj_aug itself best:",res_pa[0], "vs proj_aug",rm(D["proj_aug"]))
print()

# ============================================================ (1c) projection ON the final blend
print("=== (1c) projection applied to the final headline blend ===")
res_b = []
for deg in [2,3,4,5,6]:
    for rw in [0.0,0.15,0.25,0.35,0.45,0.55,0.7]:
        p = H.project(HEAD, D, deg=deg, raw_w=rw)
        res_b.append((deg, rw, rm(p)))
res_b.sort(key=lambda x: x[2])
print("best 8 (deg, raw_w, rmse) vs headline=%.4f:" % r0)
for deg,rw,r in res_b[:8]:
    print(f"  deg={deg} raw_w={rw:.2f} -> {r:.4f}  (delta {r-r0:+.4f})")
bdeg2,brw2,_=res_b[0]
proj_b=H.project(HEAD,D,deg=bdeg2,raw_w=brw2)
print("diffuse screen (proj on blend vs blend):",H.diffuse_screen(proj_b,HEAD,t,well))
print()

# ============================================================ (4) pure-delta-space projection
print("=== (4) projection in PURE DELTA space (fit delta vs s, not tvt+z) ===")
def project_delta_space(pred, deg=4, raw_w=0.25, iters=4):
    out = np.asarray(pred, float).copy()
    for s0,e0 in postproc.well_bounds(well):
        n=e0-s0
        if n<deg+2: continue
        ms=md_since[s0:e0]; denom=ms.max()
        if not np.isfinite(denom) or denom<=0: continue
        s=ms/denom
        fit=postproc._robfit(s, out[s0:e0], deg=deg, iters=iters)  # fit delta directly
        cand=raw_w*out[s0:e0]+(1-raw_w)*fit
        if np.all(np.isfinite(cand)): out[s0:e0]=cand
    return out
for arm,name in [(D["blend"],"stack-blend"),(HEAD,"headline"),(D["u2net_ks"],"u2net_ks")]:
    res=[]
    for deg in [3,4,5]:
        for rw in [0.25,0.45]:
            res.append((deg,rw,rm(project_delta_space(arm,deg,rw))))
    res.sort(key=lambda x:x[2])
    # compare to physical-space projection
    phys=rm(H.project(arm,D,deg=4,raw_w=0.45))
    print(f"  {name}: base={rm(arm):.4f} delta-space-best={res[0]} phys-space(d4,0.45)={phys:.4f}")
print()

# ============================================================ confirm exp094 on stack blend reproduces
print("=== exp094 reproduction (projection on stack blend) ===")
print("  proj(stack-blend,d4,0.45):", rm(H.project(D["blend"],D,deg=4,raw_w=0.45)), "(README 8.1824)")
