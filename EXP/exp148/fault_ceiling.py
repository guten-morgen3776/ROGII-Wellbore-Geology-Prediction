import numpy as np, pandas as pd, json
d=np.load('EXP/exp124/arms.npz')
t=d['target']; well=d['well'].astype(str); mds=d['md_since']; seed_std=d['seed_std']
w=np.load('EXP/exp124/exp124_winner_oof.npz'); blend=w['winner']
hgb=d['hgb']; pf=d['pf']; uk=d['uk']
abs_md=np.load('EXP/exp148/abs_md.npy')
faults=pd.read_csv('EXP/exp122/faults/faults.csv'); faults['well']=faults['well'].astype(str)
fe=faults[faults['in_eval']==True].reset_index(drop=True)

N=len(t)
se_blend=(blend-t)**2
se_hgb=(hgb-t)**2

# U2Net residuals aligned to arms order
u2=pd.read_csv('EXP/exp137/oof_honest.csv'); u2['wid']=u2['wid'].astype(str)
# build per-well abs md->resid for u2; u2 has md_since (ft since PS) and true/pred tvt
# We'll map by (well, md_since rounded). arms md_since vs u2 md_since may differ by offset.
u2_resid=np.full(N, np.nan)
from collections import defaultdict
# arms index by (well)
arms_idx=defaultdict(list)
for i,wn in enumerate(well): arms_idx[wn].append(i)
for wn, g in u2.groupby('wid'):
    if wn not in arms_idx: continue
    idxs=np.array(arms_idx[wn]); 
    if len(idxs)!=len(g): continue
    o=np.argsort(mds[idxs])
    gg=g.sort_values('md_since')
    u2_resid[idxs[o]]=(gg['pred_tvt'].values-gg['true_tvt'].values)
print("u2 resid nan:", int(np.isnan(u2_resid).sum()), "/", N)
se_u2=u2_resid**2

def pooled(se): return float(np.sqrt(np.nanmean(se)))
print("blend pooled", pooled(se_blend), "u2 pooled", pooled(se_u2[~np.isnan(se_u2)]))

# near-fault masks for W=20,50
res={}
for W in [20,50]:
    near=np.zeros(N, dtype=bool)
    for wn, fmd in zip(fe['well'].values, fe['md'].values):
        m = (well==wn) & (np.abs(abs_md-fmd)<=W)
        near |= m
    res[f'near_{W}']={'n_near':int(near.sum())}
    # baseline = same fault-wells away-from-fault per-point SE mean
    fwells=set(fe['well'].unique())
    infw=np.isin(well, list(fwells))
    away = infw & (~near)
    for nm,se in [('blend',se_blend),('hgb',se_hgb),('u2',se_u2)]:
        valid = ~np.isnan(se)
        rms_near=float(np.sqrt(np.nanmean(se[near])))
        rms_away=float(np.sqrt(np.nanmean(se[away & valid])))
        res[f'near_{W}'][f'{nm}_rms_near']=rms_near
        res[f'near_{W}'][f'{nm}_rms_away']=rms_away
        res[f'near_{W}'][f'{nm}_ratio']=rms_near/rms_away
    # detectability at near vs away
    res[f'near_{W}']['seed_std_near']=float(np.mean(seed_std[near]))
    res[f'near_{W}']['seed_std_away']=float(np.mean(seed_std[away]))
    res[f'near_{W}']['absres_blend_near']=float(np.mean(np.abs(blend-t)[near]))
    res[f'near_{W}']['absres_blend_away']=float(np.mean(np.abs(blend-t)[away]))

# FAULT CEILING: counterfactual. Set near-fault points SE -> well's away-from-fault baseline SE mean
# 'resolve' = replace near SE with the per-well away mean SE
for W in [20,50]:
    near=np.zeros(N, dtype=bool)
    for wn, fmd in zip(fe['well'].values, fe['md'].values):
        near |= (well==wn) & (np.abs(abs_md-fmd)<=W)
    for nm,se in [('blend',se_blend)]:
        se_cf=se.copy()
        # per-well away mean
        for wn in fe['well'].unique():
            wm=(well==wn)
            wnear=wm&near; waway=wm&(~near)
            if waway.sum()==0: continue
            base=np.nanmean(se[waway])
            se_cf[wnear]=base
        full=pooled(se)  # = blend all incl nan? use nanmean over all
        cf=pooled(se_cf)
        # 50% partial: halfway in SE space
        se_half=se.copy()
        for wn in fe['well'].unique():
            wm=(well==wn); wnear=wm&near; waway=wm&(~near)
            if waway.sum()==0: continue
            base=np.nanmean(se[waway])
            se_half[wnear]=0.5*se[wnear]+0.5*base
        half=pooled(se_half)
        res[f'ceiling_{nm}_W{W}']={'full_pooled':full,'resolved100_pooled':cf,'resolved50_pooled':half,
            'drop_ft_100':full-cf,'drop_ft_50':full-half}
        print(f"W={W} {nm}: full={full:.4f} resolved100={cf:.4f} (drop {full-cf:.4f}) resolved50={half:.4f} (drop {full-half:.4f})")

json.dump(res, open('EXP/exp148/fault_ceiling.json','w'), indent=2, default=float)
print(json.dumps(res, indent=2, default=float))
