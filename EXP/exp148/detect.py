import numpy as np, pandas as pd, json
from scipy import stats
d=np.load('EXP/exp124/arms.npz')
t=d['target']; well=d['well'].astype(str); seed_std=d['seed_std']
w=np.load('EXP/exp124/exp124_winner_oof.npz'); blend=w['winner']
abs_md=np.load('EXP/exp148/abs_md.npy')
faults=pd.read_csv('EXP/exp122/faults/faults.csv'); faults['well']=faults['well'].astype(str)
fe=faults[faults['in_eval']==True].reset_index(drop=True)
wfc=pd.read_csv('EXP/exp122/faults/well_fault_counts.csv'); wfc['well']=wfc['well'].astype(str)

N=len(t)
# distance to nearest fault per point (within own well); inf if no fault in well
dist=np.full(N, np.inf)
for wn,g in fe.groupby('well'):
    wm=np.where(well==wn)[0]
    if len(wm)==0: continue
    fmds=g['md'].values
    dd=np.min(np.abs(abs_md[wm][:,None]-fmds[None,:]),axis=1)
    dist[wm]=dd

absres=np.abs(blend-t)
res={}
# in-band detectability: AUC of seed_std and absres to flag "within 50ft of fault" among fault-well points
infw=np.isin(well, list(set(fe['well'])))
near50 = (dist<=50)
sub=infw
from sklearn.metrics import roc_auc_score
for sig,nm in [(seed_std,'seed_std'),(absres,'absres_blend')]:
    try:
        auc=roc_auc_score(near50[sub], sig[sub])
    except Exception as e: auc=None
    res[f'AUC_near50_{nm}_in_faultwells']=auc

# WELL-LEVEL detectability: does mean seed_std per well flag fault wells (leak-free at well level)?
dfw=pd.DataFrame({'well':well,'seed_std':seed_std,'absres':absres})
g=dfw.groupby('well').agg(mean_seedstd=('seed_std','mean'),mean_absres=('absres','mean')).reset_index()
g=g.merge(wfc[['well','n_faults_eval','max_throw']],on='well',how='left').fillna(0)
g['has_fault']=(g['n_faults_eval']>0).astype(int)
res['well_AUC_seedstd_hasfault']=float(roc_auc_score(g['has_fault'],g['mean_seedstd']))
res['well_AUC_absres_hasfault']=float(roc_auc_score(g['has_fault'],g['mean_absres']))
res['well_corr_seedstd_throw']=float(stats.spearmanr(g['mean_seedstd'],g['max_throw'])[0])
# note absres is NOT leak-free (uses target); seed_std IS leak-free
print(json.dumps(res,indent=2,default=float))
json.dump(res,open('EXP/exp148/detect.json','w'),indent=2,default=float)
