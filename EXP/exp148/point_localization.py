import numpy as np, pandas as pd, json, os
d=np.load('EXP/exp124/arms.npz')
t=d['target']; well=d['well'].astype(str); mds=d['md_since']
w=np.load('EXP/exp124/exp124_winner_oof.npz'); blend=w['winner']
# U2Net OOF (absolute tvt): residual = pred-true
u2=pd.read_csv('EXP/exp137/oof_honest.csv')
faults=pd.read_csv('EXP/exp122/faults/faults.csv')
faults['well']=faults['well'].astype(str)
fe=faults[faults['in_eval']==True]
print("eval faults:", len(fe), "wells:", fe['well'].nunique())

# absolute md per eval point: reconstruct per well from train, align by row order
# arms eval points per well are ordered by MD ascending. md_eval = ps_md-1+md_since (verified offset 1)
# We instead use train md_eval directly aligned by row order.
abs_md = np.full(len(t), np.nan)
order = np.argsort(well, kind='stable')  # group
# build index per well
from collections import defaultdict
idx_by_well=defaultdict(list)
for i,wn in enumerate(well): idx_by_well[wn].append(i)

u2_resid_map={}  # well -> (md_eval, resid)
for wn in fe['well'].unique():
    pass

# We'll compute abs_md for ALL wells (needed for baseline too)
miss=0
for wn, idxs in idx_by_well.items():
    f=f'input/train/{wn}__horizontal_well.csv'
    if not os.path.exists(f): miss+=1; continue
    df=pd.read_csv(f, usecols=['MD','TVT_input'])
    nanmask=df['TVT_input'].isna().values
    md_eval=df['MD'].values[nanmask]
    idxs=np.array(idxs)
    # arms ordered same as md_since asc; ensure order matches md_since
    o=np.argsort(mds[idxs])
    if len(md_eval)!=len(idxs):
        # length mismatch -> skip
        continue
    abs_md[idxs[o]]=md_eval[np.argsort(md_eval)]
print("wells missing file:", miss, "abs_md nan:", int(np.isnan(abs_md).sum()))

np.save('EXP/exp148/abs_md.npy', abs_md)
