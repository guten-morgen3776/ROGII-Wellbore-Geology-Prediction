import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp160"))
import numpy as np
from pf_common import prep_well, list_train_wells
import beam

wells = list_train_wells()[:4]
Ss = [(w, prep_well(w)) for w in wells]
Ss = [(w, S) for w, S in Ss if S is not None and S["true"] is not None]
for K, ng in [(200, 9), (600, 13), (1500, 17)]:
    tot_sse = 0.0; tot_n = 0; t0 = time.time()
    rmses = []
    for w, S in Ss:
        t = S["true"]
        p = beam.beam_perrow(S, use_cauchy=0, K=K, n_g=ng)
        rmses.append(np.sqrt(np.mean((t - p) ** 2)))
        tot_sse += np.sum((t - p) ** 2); tot_n += len(t)
    dt = time.time() - t0
    print(f"K={K:4d} ng={ng:2d} | pooled4={np.sqrt(tot_sse/tot_n):6.3f} | per-well={[round(r,1) for r in rmses]} | {dt:.1f}s ({dt/len(Ss):.1f}s/well)", flush=True)
