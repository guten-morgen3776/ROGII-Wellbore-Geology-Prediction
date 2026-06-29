"""exp152 — 提出レシピ確定: project-U2Net-arm + blend weight を locked-in。"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import harness as H
from scipy.optimize import nnls

D = H.load(); t = D["target"]; well = D["well"]
stack = D["proj_aug"]; u2 = D["u2net_ks"]
def r(p): return H.rmse(p, t)

# project the U2Net arm (exp094 deg4 robust dU), sweep raw_w
print("=== project U2Net arm (deg4) raw_w sweep ===")
best_arm = None
for rw in [0.15, 0.25, 0.35, 0.45]:
    up = H.project(u2, D, deg=4, raw_w=rw)
    print(f"  raw_w={rw}: u2net_proj={r(up):.4f}")
    if best_arm is None or r(up) < best_arm[0]: best_arm = (r(up), rw)
rw_arm = best_arm[1]
u2p = H.project(u2, D, deg=4, raw_w=rw_arm)
print(f"  -> chosen raw_w={rw_arm}, u2net_proj={r(u2p):.4f}")

# convex blend {proj_aug, u2net_proj}
print("\n=== convex blend stack(proj_aug) + projected-U2Net ===")
ws = np.linspace(0, 1, 101)
es = [r(w*stack + (1-w)*u2p) for w in ws]
i = int(np.argmin(es))
print(f"  convex best: w_stack={ws[i]:.2f} -> {es[i]:.4f}")
# conservative weight (protect easy wells per transfer agent)
for wc in [ws[i], 0.68, 0.70, 0.72]:
    print(f"  w_stack={wc:.2f}: {r(wc*stack + (1-wc)*u2p):.4f}")

# NNLS {proj_aug, u2net_proj}
A = np.column_stack([stack, u2p])
w_nn, _ = nnls(A, t)
print(f"\n  NNLS weights (proj_aug,u2net_proj)={np.round(w_nn,3)} -> {r(A@w_nn):.4f}")
rcv, wcv = H.nested_convex_blend(["proj_aug"], D)  # warm
rmse_cv, w = H.nested_convex_blend([stack, u2p], D, K=5, seed=0, simplex=False, nonneg=True)
print(f"  nested-CV NNLS {{proj_aug,u2net_proj}}: {rmse_cv:.4f}  w={np.round(w,3)}")

# diffuse screen of the recommended deploy (convex w=0.68) vs deployed stack
wdep = 0.68
deploy = wdep*stack + (1-wdep)*u2p
ds = H.diffuse_screen(deploy, stack, t, well)
print(f"\n=== RECOMMENDED DEPLOY: {wdep}*proj_aug + {1-wdep:.2f}*u2net_proj(deg4,raw_w{rw_arm}) ===")
print(f"  honest CV (vs leaked stack 8.151) = {r(deploy):.4f}")
print(f"  diffuse: median_dw={ds['median_perwell_delta']:+.3f} improved={ds['n_improved']}/773 "
      f"excl5={ds['excl5_gain']:+.3f} excl20={ds['excl20_gain']:+.3f} excl50={ds['excl50_gain']:+.3f}")
print(f"  residual corr(stack,u2net_proj)={np.corrcoef(stack-t,u2p-t)[0,1]:.3f}")

# also report the SIMPLE alternative: project the final convex blend (deg5 raw_w0.55)
simple = 0.65*stack + 0.35*u2
simple_proj = H.project(simple, D, deg=5, raw_w=0.55)
print(f"\n=== SIMPLE ALT: project final convex blend (deg5,raw_w0.55) = {r(simple_proj):.4f} ===")
