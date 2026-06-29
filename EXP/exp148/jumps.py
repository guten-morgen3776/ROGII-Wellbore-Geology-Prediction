import numpy as np, json
import pandas as pd

d = np.load('EXP/exp124/arms.npz')
w = np.load('EXP/exp124/exp124_winner_oof.npz')
well=d['well']; t=d['target']; md=d['md_since']
blend=w['winner']; resid=blend-t

uw, inv = np.unique(well, return_inverse=True)
sum_r=np.bincount(inv,weights=resid); cnt=np.bincount(inv)
within = resid - (sum_r/cnt)[inv]

order=np.lexsort((md,inv)); inv_s=inv[order]; within_s=within[order]; resid_s=resid[order]
same=inv_s[1:]==inv_s[:-1]
out={}

# autocorrelation of within at lag1 (within-well) -> smooth (high) vs jumpy (low/neg)
a=within_s[:-1][same]; b=within_s[1:][same]
out['within_lag1_corr']=float(np.corrcoef(a,b)[0,1])
out['resid_lag1_corr']=float(np.corrcoef(resid_s[:-1][same],resid_s[1:][same])[0,1])
# typical |delta within| vs typical |within|
dwithin=np.abs(b-a)
out['median_abs_within']=float(np.median(np.abs(within_s)))
out['median_abs_delta_within_lag1']=float(np.median(dwithin))
out['ratio_step_to_level']=float(np.median(dwithin)/np.median(np.abs(within_s)))

# Fault test: does within-SSE concentrate near eval faults?
# Need absolute MD. Map eval points to absolute MD via input/train.
faults=pd.read_csv('EXP/exp122/faults/faults.csv')
fe=faults[faults['in_eval']==True] if 'in_eval' in faults else faults
print('faults total', len(faults), 'in_eval', len(fe))
# build per-well fault MD list
fmd={}
for wll,g in fe.groupby('well'):
    fmd[str(wll)]=g['md'].values

# load absolute MD for eval points per well. We have md_since (since PS). Need PS MD per well.
import glob, os
# Build mapping well->eval absolute MD. Eval = TVT_input NaN. md_since likely = MD - MD_at_PS? confirm by reconstruct.
near_sse=0.0; far_sse=0.0; near_n=0; far_n=0; covered=0
WIN=30.0  # ft window around fault
within_sse_tot=float(np.sum(within**2))
for wll in uw:
    if wll not in fmd: continue
    fp=f'input/train/{wll}__horizontal_well.csv'
    if not os.path.exists(fp):
        continue
    df=pd.read_csv(fp)
    if 'TVT_input' not in df.columns or 'MD' not in df.columns: continue
    ev=df['TVT_input'].isna().values
    md_abs=df['MD'].values[ev]
    mask=(well==wll)
    if mask.sum()!=ev.sum():
        # alignment mismatch; skip
        continue
    covered+=1
    wabs=md_abs  # absolute MD of eval points in order
    wwithin=within[mask]
    # but well arrays order may differ from df order. assume same order (eval rows in file order)
    fl=fmd[wll]
    dist=np.min(np.abs(wabs[:,None]-fl[None,:]),axis=1)
    near=dist<=WIN
    near_sse+=np.sum(wwithin[near]**2); near_n+=int(near.sum())
    far_sse+=np.sum(wwithin[~near]**2); far_n+=int((~near).sum())
out['fault_test']={
    'wells_covered':int(covered),
    'win_ft':WIN,
    'near_n':near_n,'far_n':far_n,
    'frac_points_near_fault':float(near_n/(near_n+far_n)) if (near_n+far_n)>0 else None,
    'within_rmse_near':float(np.sqrt(near_sse/near_n)) if near_n>0 else None,
    'within_rmse_far':float(np.sqrt(far_sse/far_n)) if far_n>0 else None,
}
print(json.dumps(out,indent=1))
with open('EXP/exp148/jumps.json','w') as f: json.dump(out,f,indent=2)
