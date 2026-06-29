import numpy as np, pandas as pd, json
d=np.load('EXP/exp124/arms.npz')
t=d['target']; well=d['well'].astype(str)
w=np.load('EXP/exp124/exp124_winner_oof.npz'); blend=w['winner']
abs_md=np.load('EXP/exp148/abs_md.npy')
faults=pd.read_csv('EXP/exp122/faults/faults.csv'); faults['well']=faults['well'].astype(str)
fe=faults[faults['in_eval']==True].reset_index(drop=True)
wfc=pd.read_csv('EXP/exp122/faults/well_fault_counts.csv'); wfc['well']=wfc['well'].astype(str)
fault_eval_wells=set(wfc[wfc['n_faults_eval']>0]['well'])

N=len(t); se=(blend-t)**2
def pooled(x): return float(np.sqrt(np.mean(x)))
full=pooled(se)

# 'downstream' = eval points at md >= first fault md in that well (fault persists new level)
down=np.zeros(N,bool)
first_fault_md={}
for wn,g in fe.groupby('well'):
    first_fault_md[wn]=g['md'].min()
for wn,fmd in first_fault_md.items():
    down |= (well==wn)&(abs_md>=fmd)
print("downstream pts:", down.sum())

# Ceiling A: per-well baseline = that fault-well's PRE-fault eval SE mean; set downstream SE to it
seA=se.copy()
for wn,fmd in first_fault_md.items():
    wm=(well==wn); pre=wm&(abs_md<fmd); post=wm&(abs_md>=fmd)
    if pre.sum()<10: continue
    base=np.mean(se[pre]); seA[post]=base
cfA=pooled(seA)

# Ceiling B (global, most generous): set ALL fault-well SE to the NO-fault-well pooled mean SE
infw=np.isin(well, list(fault_eval_wells))
nf_meanse=np.mean(se[~infw])
seB=se.copy(); seB[infw]=nf_meanse
cfB=pooled(seB)

# Ceiling C: downstream-only set to no-fault-well mean SE
seC=se.copy(); seC[down]=nf_meanse
cfC=pooled(seC)

# rms near fault step within fault wells - how big is the step error vs downstream-overall
res=dict(full=full,
  ceilingA_prefault_baseline=dict(pooled=cfA,drop=full-cfA,n_down=int(down.sum())),
  ceilingB_allfaultwell_to_nofaultmean=dict(pooled=cfB,drop=full-cfB,n=int(infw.sum())),
  ceilingC_downstream_to_nofaultmean=dict(pooled=cfC,drop=full-cfC,n=int(down.sum())),
  nofault_well_rms=float(np.sqrt(nf_meanse)),
  faultwell_rms=float(np.sqrt(np.mean(se[infw]))),
  downstream_rms=float(np.sqrt(np.mean(se[down]))),
  prefault_rms=float(np.sqrt(np.mean(se[infw&~down]))) if (infw&~down).sum()>0 else None,
)
print(json.dumps(res,indent=2,default=float))
json.dump(res, open('EXP/exp148/fault_ceiling2.json','w'), indent=2, default=float)
