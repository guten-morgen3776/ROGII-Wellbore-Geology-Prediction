import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'EXP/exp287')
from blend import run_blend, CANON, REPO
can=np.load(CANON); t=can['truth'].astype(np.float64); fold=can['folds'].astype(np.int8)
hm=np.load(REPO/'EXP'/'exp223'/'cv773_hmm.npz')
wells=hm['wid']; ns=hm['n']; true_abs=hm['true'].astype(np.float64)
z=np.load(REPO/'EXP'/'exp284'/'artifacts'/'oof_preds.npz')
# canonical 行順で v31_argmin_sg / v351_argmin_sg / avg_argmin_sg を組み立て
def build(cell):
    acc=[]
    for wid,n in zip(wells,ns):
        p=z[f'{wid}__{cell}'].astype(np.float64); assert len(p)==n,(wid,len(p),n)
        acc.append(p)
    absv=np.concatenate(acc)
    return absv-(true_abs-t)   # drift = abs - anchor,  anchor = true_abs - t
r=lambda a: float(np.sqrt(np.mean((a-t)**2)))
arms={c:build(c) for c in ['v31_argmin','v31_argmin_sg','v351_argmin_sg','avg_argmin','avg_argmin_sg']}
# ゲート: avg_argmin_sg が既存 canonical と一致するか
ref=np.load(REPO/'EXP'/'exp284'/'artifacts'/'arm284_canonical.npz')['e284_avg_argmin_sg'].astype(np.float64)
print('gate: avg_argmin_sg max|Δ| vs canonical =', float(np.max(np.abs(arms['avg_argmin_sg']-ref))))
for k,v in arms.items(): print(f'  {k:16s} standalone {r(v):.4f}')
mb=np.load(REPO/'EXP'/'exp276'/'artifacts'/'modelb'/'geo_v5na'/'oof.npy').astype(np.float64)
wo=np.load(REPO/'EXP'/'exp271'/'oof_raw_geo.npz'); W=wo['pred'].astype(np.float64)-(wo['true'].astype(np.float64)-t)
H=hm['hmm'].astype(np.float64)-(true_abs-t)
res={}
print()
for k in ['v31_argmin','v31_argmin_sg','avg_argmin','avg_argmin_sg']:
    rr,_=run_blend([mb,W,H,arms[k]],t,fold,True,True); cv=rr["cv"]; w=np.mean(rr["held_weights"],axis=0)
    res[k]={'standalone':r(arms[k]),'blend_p3':cv,'w':[round(x,4) for x in w]}
    print(f'{k:16s} standalone={r(arms[k]):7.4f}  4arm P3 CV={cv:.4f}  w={[round(x,3) for x in w]}')
json.dump(res,open('EXP/exp287/artifacts/sdf_version_ablation.json','w'),indent=2)
