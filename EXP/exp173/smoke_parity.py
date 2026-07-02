"""bit-parity smoke: prior_off が exp160 numba_grid とビット一致するか(最重要ゲート)。
   + 事前ON の per-well SSE 変化を小標本で目視。"""
import os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp160"))
from pf_common import prep_well, list_train_wells  # noqa
import pf_numba_prior as pf  # noqa

# exp160 baseline per-well 参照
ref = pd.read_csv(os.path.join(HERE, "..", "exp160", "cv773_numba_grid.csv")).set_index("wid")

wells = list_train_wells()[:12]
print(f"{'wid':>10} {'n':>5} {'ref_sse':>14} {'off_sse':>14} {'|diff|':>10} | {'on(M30S15)':>12} {'dSSE':>10}")
maxdiff = 0.0
for w in wells:
    S = prep_well(w)
    if S is None or S["true"] is None:
        continue
    t = S["true"]
    p_off = pf.run_ens(S, grid=True, prior_on=False)
    sse_off = float(np.sum((t - p_off) ** 2))
    p_on = pf.run_ens(S, grid=True, prior_on=True, pM=30.0, pS=15.0)
    sse_on = float(np.sum((t - p_on) ** 2))
    rsse = float(ref.loc[w, "pf_sse"]) if w in ref.index else float("nan")
    diff = abs(sse_off - rsse)
    maxdiff = max(maxdiff, diff)
    print(f"{w:>10} {len(t):>5} {rsse:>14.6f} {sse_off:>14.6f} {diff:>10.2e} | {sse_on:>12.1f} {sse_on-sse_off:>+10.1f}")
print(f"\n=== max |off_sse - ref_sse| over {len(wells)} wells = {maxdiff:.3e} "
      f"({'BIT-PARITY OK' if maxdiff < 1e-6 else 'PARITY FAIL'}) ===")
