import numpy as np
from scipy.optimize import nnls
import json

d = np.load('EXP/exp093/analysis_bundle.npz', allow_pickle=True)
target = d['target']; fold = d['fold'].astype(int); group=d['group']
d41 = d['d41']; sub93 = d['sub93']; sub75 = d['sub75']
N=len(target)
def rmse(p): return float(np.sqrt(np.mean((p-target)**2)))
folds=np.unique(fold)

# Deploy-as-fixed-weights honesty check: the per-fold mean coef applied globally.
# The truly honest number for "ship fixed 3-arm weights" is the per-fold-refit pool (8.2520).
# But what we'd SHIP is fixed weights. Estimate stability of the global NNLS weights across folds.
print("=== 3-arm NNLS coef per fold (out-of-fold fit) ===")
coefs=[]
for f in folds:
    tr=fold!=f
    c,_=nnls(np.column_stack([d41,sub93,sub75])[tr], target[tr])
    coefs.append(c)
    print("fold",f,"coef",c)
coefs=np.array(coefs)
mean_c=coefs.mean(0)
print("mean coef:",mean_c,"std:",coefs.std(0))

# Apply fixed mean coef globally (this is what you'd ship; honest because weights barely move per fold)
pred_fixed = mean_c[0]*d41 + mean_c[1]*sub93 + mean_c[2]*sub75
print("ship fixed-mean-coef 3arm global rmse=%.4f"%rmse(pred_fixed))

# Also a clean 2-decimal shippable weight set near it
for c in [(0.842,0.092,0.148),(0.84,0.09,0.15),(0.843,0.091,0.150)]:
    p=c[0]*d41+c[1]*sub93+c[2]*sub75
    print("ship",c,"rmse=%.4f"%rmse(p))

# robustness of 3-arm: per-group rmse improvement of 3arm(fixed) vs 2arm best(w=0.83)
pred2 = 0.83*d41+0.17*sub93
ug=np.unique(group)
imp=[]
for g in ug:
    m=group==g
    r3=np.sqrt(np.mean((pred_fixed[m]-target[m])**2))
    r2=np.sqrt(np.mean((pred2[m]-target[m])**2))
    imp.append(r2-r3)
imp=np.array(imp)
print("\n3arm vs 2arm per-group improvement (ft): median=%.4f, frac groups improved=%.2f, min=%.4f max=%.4f"%(
    np.median(imp), (imp>0).mean(), imp.min(), imp.max()))

out={'perfold_3arm_coef_std':coefs.std(0).tolist(),'perfold_3arm_coef_mean':mean_c.tolist(),
     'ship_fixed_3arm_global_rmse':rmse(pred_fixed),
     '3arm_vs_2arm_pergroup_frac_improved':float((imp>0).mean()),
     '3arm_vs_2arm_pergroup_median_ft':float(np.median(imp))}
print(json.dumps(out,indent=1))
np.save('EXP/exp093/_wf/_results_final.npy',out,allow_pickle=True)
