import numpy as np
from scipy.optimize import nnls
import json

d = np.load('EXP/exp093/analysis_bundle.npz', allow_pickle=True)
target = d['target']; fold = d['fold'].astype(int); group = d['group']
d41 = d['d41']; sub93 = d['sub93']; sub75 = d['sub75']; sub59 = d['sub59']
oof93 = d['oof93']; cols93 = list(d['cols93'])
N = len(target)

def rmse_idx(pred, idx=None):
    if idx is None:
        return float(np.sqrt(np.mean((pred-target)**2)))
    return float(np.sqrt(np.mean((pred[idx]-target[idx])**2)))

folds = np.unique(fold)
print("folds:", folds)

def nnls_perfold(feat_cols, name):
    """feat_cols: list of (N,) arrays. Fit NNLS on out-of-fold, predict held fold. Pool."""
    F = np.column_stack(feat_cols)
    pred = np.empty(N)
    coefs=[]
    for f in folds:
        tr = fold != f
        te = fold == f
        c,_ = nnls(F[tr], target[tr])
        pred[te] = F[te]@c
        coefs.append(c)
    r = rmse_idx(pred)
    print("[%s] per-fold NNLS honest pooled = %.4f"%(name,r))
    print("   mean coef:", np.mean(coefs,axis=0))
    return r, np.mean(coefs,axis=0).tolist(), pred

results={}

# (b) per-fold refit: target ~ [d41, 5 raw boosters]
print("\n=== (b) PER-FOLD META: d41 + 5 raw boosters (NNLS) ===")
cols_b = [d41] + [oof93[:,i] for i in range(5)]
r_b, coef_b, pred_b = nnls_perfold(cols_b, "d41+5boosters")
results['perfold_d41_5boosters_nnls'] = {'rmse':r_b, 'coef':coef_b, 'names':['d41']+cols93}

# also per-fold with d41 + sub93 (the stacked) + sub75
print("\n=== (a-honest) PER-FOLD: d41 + sub93 + sub75 (NNLS) ===")
r_a3, coef_a3, _ = nnls_perfold([d41, sub93, sub75], "d41+sub93+sub75")
results['perfold_d41_sub93_sub75_nnls'] = {'rmse':r_a3, 'coef':coef_a3}

# per-fold d41 + sub93 only (NNLS)
print("\n=== PER-FOLD: d41 + sub93 (NNLS) ===")
r_a2, coef_a2, _ = nnls_perfold([d41, sub93], "d41+sub93")
results['perfold_d41_sub93_nnls'] = {'rmse':r_a2, 'coef':coef_a2}

# per-fold d41 + 5 boosters + sub75 (full richness)
print("\n=== PER-FOLD: d41 + 5 boosters + sub75 (NNLS) ===")
cols_full = [d41] + [oof93[:,i] for i in range(5)] + [sub75]
r_full, coef_full, pred_full = nnls_perfold(cols_full, "d41+5b+sub75")
results['perfold_d41_5boosters_sub75_nnls'] = {'rmse':r_full, 'coef':coef_full, 'names':['d41']+cols93+['sub75']}

# (c) d41 + each single booster vs d41+sub93
print("\n=== (c) d41 + single booster (NNLS per-fold) ===")
single={}
for i in range(5):
    r,_,_ = nnls_perfold([d41, oof93[:,i]], "d41+"+cols93[i])
    single[cols93[i]]=r
results['perfold_d41_single_booster']=single

# (d) robustness: per-group optimal w in 2-arm d41/sub93 (global recipe)
print("\n=== (d) per-group optimal w (d41/sub93) ===")
ugroups = np.unique(group)
ws=[]
sizes=[]
ws_grid = np.arange(0.0,1.001,0.02)
for g in ugroups:
    m = group==g
    tg = target[m]; a=d41[m]; b=sub93[m]
    best=(None,1e18)
    for w in ws_grid:
        e = w*a+(1-w)*b - tg
        v = np.mean(e*e)
        if v<best[1]: best=(w,v)
    ws.append(best[0]); sizes.append(m.sum())
ws=np.array(ws); sizes=np.array(sizes)
print("n groups:", len(ws))
print("unweighted median w=%.3f  IQR=[%.3f,%.3f]"%(np.median(ws), np.percentile(ws,25), np.percentile(ws,75)))
# point-weighted
order=np.argsort(ws)
cum=np.cumsum(sizes[order]); tot=cum[-1]
wmed=ws[order][np.searchsorted(cum,tot*0.5)]
wq1=ws[order][np.searchsorted(cum,tot*0.25)]
wq3=ws[order][np.searchsorted(cum,tot*0.75)]
print("point-weighted median w=%.3f IQR=[%.3f,%.3f]"%(wmed,wq1,wq3))
results['per_group_w']={'median':float(np.median(ws)),'iqr':[float(np.percentile(ws,25)),float(np.percentile(ws,75))],
                        'pt_weighted_median':float(wmed),'pt_weighted_iqr':[float(wq1),float(wq3)],'n_groups':int(len(ws))}

np.save('EXP/exp093/_wf/_results_bcd.npy', results, allow_pickle=True)
print("\n=== SUMMARY ===")
print(json.dumps(results, default=str, indent=1))
