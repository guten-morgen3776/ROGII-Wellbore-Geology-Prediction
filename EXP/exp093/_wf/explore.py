import numpy as np
from scipy.optimize import nnls

d = np.load('EXP/exp093/analysis_bundle.npz', allow_pickle=True)
target = d['target']; well = d['well']; fold = d['fold']; group = d['group']
d41 = d['d41']; sub93 = d['sub93']; sub75 = d['sub75']; sub59 = d['sub59']
oof93 = d['oof93']; cols93 = d['cols93']
N = len(target)

def rmse(x):
    return float(np.sqrt(np.mean((x - target)**2)))

print("cols93:", list(cols93))
print("=== Baselines ===")
print("exp041 alone:", rmse(d41))
print("sub93:", rmse(sub93))
print("sub75:", rmse(sub75))
print("sub59:", rmse(sub59))

# Reproduce the 1-param sweep blend(w)=w*d41 + (1-w)*sub93
print("\n=== (repro) 2-arm 1-param sweep d41/sub93 ===")
best=(None,1e9)
for w in np.arange(0.0,1.001,0.01):
    r = rmse(w*d41 + (1-w)*sub93)
    if r<best[1]: best=(w,r)
print("coarse best w=%.2f rmse=%.4f"%best)
bw=best[0]
fine=(None,1e9)
for w in np.arange(bw-0.05,bw+0.05,0.001):
    r = rmse(w*d41 + (1-w)*sub93)
    if r<fine[1]: fine=(w,r)
print("fine best w=%.3f rmse=%.4f"%fine)

results={}
results['exp041_alone']=rmse(d41)
results['sub93']=rmse(sub93)
results['sub75']=rmse(sub75)
results['sub59']=rmse(sub59)
results['2arm_d41_sub93_sweep']=fine[1]

# ---------- (a) 3-ARM GLOBAL ----------
print("\n=== (a) 3-ARM GLOBAL d41/sub93/sub75 ===")
# NNLS without intercept
A = np.column_stack([d41, sub93, sub75])
coef,_ = nnls(A, target)
pred = A@coef
print("NNLS no-intercept coef:", coef, "rmse=%.4f"%rmse(pred))
results['3arm_nnls_noint']={'coef':coef.tolist(),'rmse':rmse(pred)}

# NNLS with intercept
A2 = np.column_stack([d41, sub93, sub75, np.ones(N)])
# intercept can be neg; use lstsq constrained: do NNLS on all but allow intercept via shift trick
# Simpler: unconstrained lstsq then report; also constrained
coef2,_,_,_ = np.linalg.lstsq(A2, target, rcond=None)
pred2=A2@coef2
print("lstsq w/ intercept coef:", coef2, "rmse=%.4f"%rmse(pred2))
results['3arm_lstsq_int']={'coef':coef2.tolist(),'rmse':rmse(pred2)}

# unconstrained 3-arm no intercept
coef3,_,_,_=np.linalg.lstsq(A,target,rcond=None)
pred3=A@coef3
print("lstsq no-int coef:", coef3, "rmse=%.4f"%rmse(pred3))
results['3arm_lstsq_noint']={'coef':coef3.tolist(),'rmse':rmse(pred3)}

import json
print(json.dumps({k:(v if not isinstance(v,dict) else v) for k,v in results.items()}, default=str))
np.save('EXP/exp093/_wf/_results_a.npy', results, allow_pickle=True)
