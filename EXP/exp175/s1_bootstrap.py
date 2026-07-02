"""exp175 s1 — 各手法の 52井ランダムdraw pooled RMSE 分布と observed LB の percentile,
および全 LB を単一 draw が同時再現できるか(joint feasibility)を調べる。"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib175 import load, ARMS, LB, TARGET_ARMS, N_PUBLIC

RNG = np.random.default_rng(20260702)
NBOOT = 300_000

df = load()
sse = np.column_stack([df[f'sse_{a}'].values for a in ARMS])  # [773, 6]
n = df['n'].values.astype(float)
nwell = len(df)

# full pooled CV per arm (sanity)
print('=== full 773 pooled CV (Gram diag) ===')
cv = {}
for j, a in enumerate(ARMS):
    cv[a] = np.sqrt(sse[:, j].sum() / n.sum())
    print(f'  {a:10s} CV={cv[a]:8.4f}   LB={LB[a]}')

# bootstrap random 52-well draws
idx = np.arange(nwell)
draws = np.empty((NBOOT, N_PUBLIC), dtype=np.int32)
for b in range(NBOOT):
    draws[b] = RNG.choice(idx, size=N_PUBLIC, replace=False)

# per-arm pooled rmse for each draw
sse_d = sse[draws]          # [NBOOT, 52, 6]
n_d = n[draws]              # [NBOOT, 52]
num = sse_d.sum(axis=1)     # [NBOOT, 6]
den = n_d.sum(axis=1)       # [NBOOT]
rmse_d = np.sqrt(num / den[:, None])   # [NBOOT, 6]

print('\n=== per-arm 52-draw distribution & observed-LB percentile ===')
rows = []
for j, a in enumerate(ARMS):
    col = rmse_d[:, j]
    q = np.percentile(col, [1, 5, 25, 50, 75, 95, 99])
    lbp = None
    if LB[a] is not None:
        lbp = 100.0 * (col < LB[a]).mean()
    print(f'  {a:10s} mean={col.mean():7.3f} std={col.std():5.3f} '
          f'p5={q[1]:7.3f} p50={q[3]:7.3f} p95={q[5]:7.3f} | '
          f'CV={cv[a]:7.3f} LB={LB[a]} -> LB %ile={None if lbp is None else round(lbp,1)}')
    rows.append(dict(arm=a, mean=col.mean(), std=col.std(), p5=q[1], p50=q[3],
                     p95=q[5], cv=cv[a], lb=LB[a], lb_pctile=lbp))
pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(__file__), 's1_arm_bootstrap.csv'), index=False)

# joint feasibility: distance of each draw to LB vector (target arms only), in std units
tj = [ARMS.index(a) for a in TARGET_ARMS]
lbv = np.array([LB[a] for a in TARGET_ARMS])
std_j = rmse_d[:, tj].std(axis=0)
z = (rmse_d[:, tj] - lbv) / std_j       # [NBOOT, ntarget]
zmax = np.abs(z).max(axis=1)
zrms = np.sqrt((z**2).mean(axis=1))
print('\n=== joint feasibility (target arms:', TARGET_ARMS, ') ===')
print('  std per target arm:', dict(zip(TARGET_ARMS, np.round(std_j, 3))))
for thr in [0.5, 1.0, 1.5, 2.0]:
    frac = (zmax < thr).mean()
    print(f'  frac of random draws with ALL |z|<{thr}: {frac:.6f}  (~1 in {int(1/max(frac,1e-9))})')
print('  best draw zrms=%.3f zmax=%.3f' % (zrms.min(), zmax[np.argmin(zrms)]))
bi = np.argmin(zrms)
print('  best draw rmse:', dict(zip(TARGET_ARMS, np.round(rmse_d[bi, tj], 3))), 'vs LB', dict(zip(TARGET_ARMS, lbv)))

np.savez(os.path.join(os.path.dirname(__file__), 's1_boot.npz'),
         draws=draws, rmse_d=rmse_d, arms=np.array(ARMS), std_j=std_j,
         target_arms=np.array(TARGET_ARMS), lbv=lbv)
print('\nsaved s1_boot.npz')
