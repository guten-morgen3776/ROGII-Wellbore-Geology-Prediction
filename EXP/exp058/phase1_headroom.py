"""
exp058 Phase 1 — per-point headroom for "pull toward KNN at each point".

User's idea: instead of per-well blending of selPF & offset-UK (exp041), pull
toward KNN *per point* inside the PF process. The PF "uses flat persistence as
anchor" but KNN beats persistence at most points -> use KNN as the per-point
anchor.

This phase answers the DECISIVE cheap question from the cache (no PF re-run):
  - Does KNN really beat persistence at most points? (user's premise)
  - Is there per-POINT headroom beyond per-WELL blending? (the only thing that
    can escape the combiner-invariance argument)
  - Is the better arm (selPF vs UK) consistent WITHIN a well (per-well captures
    it) or does it flip within a well (per-point needed)?

All quantities are pooled RMSE over 3,783,989 leak-free eval points / 773 wells.
Deltas are vs flat persistence (last known TVT): pred = last + a*sel + b*uk.
"""
import numpy as np

d = np.load('../exp034/exp034_components.npz', allow_pickle=True)
s = d['sel_delta'].astype(np.float64)   # selPF - last
u = d['uk_delta'].astype(np.float64)    # UK    - last
t = d['target'].astype(np.float64)      # truth - last
ss = d['sel_seed_std'].astype(np.float64)
well = d['well']
N = len(t)

def rmse(e): return float(np.sqrt(np.mean(e**2)))

# per-point absolute errors of the 3 base predictors (in delta space; truth=t)
e_pers = np.abs(0.0 - t)    # persistence
e_sel = np.abs(s - t)
e_uk = np.abs(u - t)

print(f"N points={N}  wells={len(np.unique(well))}")
print("\n=== base pooled RMSE ===")
print(f"persistence : {rmse(t):.4f}")
print(f"selPF       : {rmse(s-t):.4f}")
print(f"UK          : {rmse(u-t):.4f}")
print(f"mean(sel,uk): {rmse(0.5*s+0.5*u - t):.4f}")
print(f"lin2 global : {rmse(0.627*s+0.707*u - t):.4f}")

# ---- user's premise: does KNN beat persistence at most points? ----
print("\n=== per-point win rates (fraction of points) ===")
print(f"UK   closer than persistence : {np.mean(e_uk  < e_pers):.3f}")
print(f"selPF closer than persistence: {np.mean(e_sel < e_pers):.3f}")
print(f"UK   closer than selPF       : {np.mean(e_uk  < e_sel ):.3f}")
print(f"selPF closer than UK         : {np.mean(e_sel < e_uk  ):.3f}")
print(f"both worse than persistence  : {np.mean((e_uk>e_pers)&(e_sel>e_pers)):.3f}")

# ---- per-point oracle blends (the headroom) ----
# 1-DOF convex blend selPF<->UK: pred = (1-w)s + w u, w in [0,1].
# per-point oracle w* minimises |pred - t|.  Unconstrained w*=(t-s)/(u-s); clip.
den = (u - s)
with np.errstate(divide='ignore', invalid='ignore'):
    w_star = np.where(np.abs(den) > 1e-9, (t - s) / den, 0.0)
w_star = np.clip(w_star, 0.0, 1.0)
pp_convex = (1 - w_star) * s + w_star * u
print("\n=== per-POINT oracle blends ===")
print(f"per-point oracle convex(selPF,UK)        : {rmse(pp_convex - t):.4f}")

# select best of 3 per point
stack3 = np.stack([np.zeros_like(t), s, u], 0)        # pers, sel, uk in delta
err3 = np.abs(stack3 - t)
best3 = stack3[np.argmin(err3, 0), np.arange(N)]
print(f"per-point oracle select-best-of-3        : {rmse(best3 - t):.4f}")

# oracle over simplex(pers,sel,uk): pred = a*s + b*u, a,b>=0,a+b<=1 -> project t
# cheap proxy: oracle convex over the 3 points {0, s, u} per point (1D/2D hull).
# Just report convex(selPF,UK) and select-3 which bracket it.

# ---- per-WELL oracle blends (for comparison) ----
uw, inv = np.unique(well, return_inverse=True)
W = len(uw)
# per-well sufficient stats for pred=last + a*s + b*u : minimise sum (a s + b u - t)^2
# 2-weight oracle (= exp041's 4.87)
Sss = np.bincount(inv, s*s); Suu = np.bincount(inv, u*u); Ssu = np.bincount(inv, s*u)
Sst = np.bincount(inv, s*t); Sut = np.bincount(inv, u*t); n = np.bincount(inv)
a_w = np.zeros(W); b_w = np.zeros(W)
for i in range(W):
    A = np.array([[Sss[i], Ssu[i]], [Ssu[i], Suu[i]]])
    rhs = np.array([Sst[i], Sut[i]])
    try:
        sol = np.linalg.solve(A + 1e-6*np.eye(2), rhs)
    except np.linalg.LinAlgError:
        sol = np.array([0.627, 0.707])
    a_w[i], b_w[i] = sol
pw_2w = a_w[inv]*s + b_w[inv]*u
print("\n=== per-WELL oracle blends ===")
print(f"per-well oracle 2-weight (=exp041 4.87)  : {rmse(pw_2w - t):.4f}")

# per-well oracle 1-DOF convex selPF<->UK
num = np.bincount(inv, (t-s)*(u-s)); de = np.bincount(inv, (u-s)**2)
wq = np.where(de > 1e-9, num/de, 0.0); wq = np.clip(wq, 0.0, 1.0)
pw_convex = (1-wq[inv])*s + wq[inv]*u
print(f"per-well oracle convex(selPF,UK)         : {rmse(pw_convex - t):.4f}")

# per-well oracle select arm (whole well -> sel or uk or pers, whichever pooled best)
sse_pers = np.bincount(inv, t*t)
sse_sel = np.bincount(inv, (s-t)**2)
sse_uk = np.bincount(inv, (u-t)**2)
arm = np.argmin(np.stack([sse_pers, sse_sel, sse_uk],0),0)
pw_sel = np.where(arm[inv]==0, 0.0, np.where(arm[inv]==1, s, u))
print(f"per-well oracle select-arm(pers/sel/uk)  : {rmse(pw_sel - t):.4f}")

# ---- KEY: is the better arm consistent WITHIN a well? ----
# fraction of per-point oracle-convex gain (over lin2) captured by per-well oracle-convex
base = rmse(0.627*s+0.707*u - t)
pp = rmse(pp_convex - t); pw = rmse(pw_convex - t)
print("\n=== per-point vs per-well headroom (convex selPF<->UK) ===")
print(f"lin2 global             : {base:.4f}")
print(f"per-well oracle convex  : {pw:.4f}  (gain {base-pw:+.4f})")
print(f"per-point oracle convex : {pp:.4f}  (gain {base-pp:+.4f})")
frac = (base-pw)/(base-pp) if (base-pp) != 0 else float('nan')
print(f"fraction of per-point headroom already captured per-well: {frac:.3f}")
print(f"EXTRA per-point-only headroom (pw - pp) = {pw-pp:+.4f} ft")

# within-well: does the sign of (e_uk - e_sel) flip within wells?
better_uk = (e_uk < e_sel).astype(np.float64)  # 1 if UK better at this point
mean_uk_win = np.bincount(inv, better_uk)/n     # per-well fraction UK better
# wells where it's mixed (both arms win substantial fractions) -> per-point matters
mixed = np.mean((mean_uk_win > 0.3) & (mean_uk_win < 0.7))
print(f"\nwells where UK-better-fraction in (0.3,0.7) [mixed, per-point matters]: {mixed:.3f}")
print(f"wells UK better >70% of points: {np.mean(mean_uk_win>0.7):.3f}")
print(f"wells UK better <30% of points: {np.mean(mean_uk_win<0.3):.3f}")

np.savez('phase1_perwell.npz', uw=uw, a_w=a_w, b_w=b_w, wq=wq, arm=arm,
         mean_uk_win=mean_uk_win, n=n)
print("\nsaved phase1_perwell.npz")
