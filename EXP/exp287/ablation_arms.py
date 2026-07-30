import sys, json, numpy as np
sys.path.insert(0,'EXP/exp287')
from blend import run_blend, CANON, REPO
can=np.load(CANON); t=can['truth'].astype(np.float64); fold=can['folds'].astype(np.int8)
mb=np.load(REPO/'EXP'/'exp276'/'artifacts'/'modelb'/'geo_v5na'/'oof.npy').astype(np.float64)
wo=np.load(REPO/'EXP'/'exp271'/'oof_raw_geo.npz'); W=wo['pred'].astype(np.float64)-(wo['true'].astype(np.float64)-t)
hm=np.load(REPO/'EXP'/'exp223'/'cv773_hmm.npz'); H=hm['hmm'].astype(np.float64)-(hm['true'].astype(np.float64)-t)
z=np.load(REPO/'EXP'/'exp284'/'artifacts'/'arm284_canonical.npz')
res={}
for sk,S in [('e284_argmin_sg',z['e284_avg_argmin_sg'].astype(np.float64)),
             ('e284_fused',z['e284_avg_fused'].astype(np.float64))]:
    for name,arms in [('modelb+sdf',[mb,S]),('modelb+sdf+hmm',[mb,S,H]),
                      ('modelb+sdf+warp',[mb,S,W]),('modelb+sdf+warp+hmm',[mb,S,W,H])]:
        r,_=run_blend(arms,t,fold,True,True)
        res[f'{sk}|{name}']=r['cv']
        print(f'{sk:16s} {name:22s} P3 CV={r["cv"]:.4f}')
json.dump(res,open('EXP/exp287/artifacts/ablation_arms.json','w'),indent=2)
