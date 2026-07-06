"""batched が per-well と乖離する原因を per-well RMSE で切り分け(CUDASIM)。
  NUMBA_ENABLE_CUDASIM=1 EXP180_TPB=32 python debug_batched.py
"""
import os, sys, numpy as np
sys.path.insert(0, ".")
import pf_cuda as P
from pf_common import prep_well, list_train_wells

wells = list_train_wells()[:4]
preps = {}
for w in wells:
    S = prep_well(w)
    if S is None: continue
    S = dict(S)
    k = min(12, len(S["md_v"]))
    for key in ("md_v","z_v","gr_v","true"):
        if S[key] is not None: S[key] = S[key][:k]
    preps[w] = S
wids = list(preps.keys())
print("wids:", wids)
print("grid lengths:", {w: len(P._build_grid(preps[w]['tw_tvt'], preps[w]['tw_gr'])[0]) for w in wids})
print("n per well:", {w: len(preps[w]['md_v']) for w in wids})

pw = {w: P.run_ens_cuda(preps[w], n_seeds=2, prec="f32") for w in wids}
bt = P.run_ens_cuda_batched(preps, wids, n_seeds=2, prec="f32")

for w in wids:
    t = preps[w]["true"]
    rmse_pw = np.sqrt(np.mean((t - pw[w])**2))
    rmse_bt = np.sqrt(np.mean((t - bt[w])**2))
    print(f"{w}: perwell_rmse={rmse_pw:8.3f}  batched_rmse={rmse_bt:10.3f}  "
          f"perwell[:3]={np.round(pw[w][:3],2)}  batched[:3]={np.round(bt[w][:3],2)}  last_tvt={preps[w]['last_tvt']:.1f}")
