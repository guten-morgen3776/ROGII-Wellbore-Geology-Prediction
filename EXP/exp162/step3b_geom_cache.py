"""exp162 step3b: per-well geometry cache for the cell-20 projection post-processing.

For every train well, store eval-row id -> (Z, MD) and per-well anchor/ps/end so the leak-free
projection (robust deg-4 fit of tvt+Z-anchor vs normalized MD, blend 0.25*tvt+0.75*fit) can be
applied on CV exactly as cell 20 applies it on test.
"""
import os, glob, time, numpy as np, pandas as pd
DATA = "/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/input/train"
SCRATCH = "/private/tmp/claude-501/-Users-aokitenju-kaggle-ROGII-Wellbore-Geology-Prediction/3710912a-7b9f-4345-832e-581ea8968a9d/scratchpad"

t0 = time.time()
wells = sorted(os.path.basename(f).split('__')[0] for f in glob.glob(os.path.join(DATA, '*__horizontal_well.csv')))
ids = []; Zs = []; MDs = []
anchor = {}; ps = {}; end = {}
for k, wid in enumerate(wells):
    hw = pd.read_csv(os.path.join(DATA, f'{wid}__horizontal_well.csv'), usecols=['MD','Z','TVT_input'])
    kn = hw[hw['TVT_input'].notna()]
    ev_idx = hw.index[hw['TVT_input'].isna()].to_numpy()
    if len(kn) == 0 or len(ev_idx) == 0:
        continue
    last = kn.iloc[-1]
    anchor[wid] = float(last['TVT_input']) + float(last['Z'])
    ps[wid] = float(last['MD']); end[wid] = float(hw['MD'].iloc[-1])
    Z = hw['Z'].values[ev_idx].astype(float); MD = hw['MD'].values[ev_idx].astype(float)
    for r, z_, m_ in zip(ev_idx, Z, MD):
        ids.append(f"{wid}_{r}"); Zs.append(z_); MDs.append(m_)
    if k % 150 == 0:
        print(f"  {k}/{len(wells)} {time.time()-t0:.0f}s", flush=True)

np.savez(os.path.join(SCRATCH, "geom_cache.npz"),
         id=np.array(ids, dtype=object).astype(str), Z=np.array(Zs), MD=np.array(MDs),
         well_keys=np.array(list(anchor.keys()), dtype=object).astype(str),
         anchor=np.array([anchor[w] for w in anchor]),
         ps=np.array([ps[w] for w in anchor]),
         end=np.array([end[w] for w in anchor]))
print(f"saved geom_cache.npz rows={len(ids)} wells={len(anchor)} in {time.time()-t0:.0f}s", flush=True)
