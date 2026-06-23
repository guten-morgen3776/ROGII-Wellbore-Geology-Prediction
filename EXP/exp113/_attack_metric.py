import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.neighbors import NearestCentroid
np.random.seed(0)

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y = df['grp'].values
groups = np.unique(y)
N = len(df)

# anchor point sets to test
def pts(cols):
    return df[cols].values.astype(float)

anchors = {
    'mid':   pts(['x_mid','y_mid','z_mid']),
    'heel':  pts(['x_heel','y_heel','z_heel']),
    'toe':   pts(['x_toe','y_toe','z_toe']),
    'ps':    pts(['ps_x','ps_y','ps_z']),
}
# landing = heel (start of horizontal). Also build a "landing" = first point ~ heel; PS is prediction-start (deeper into lateral)

def geomedian(P, iters=200):
    # Weiszfeld
    m = P.mean(0)
    for _ in range(iters):
        d = np.linalg.norm(P - m, axis=1)
        d = np.where(d < 1e-9, 1e-9, d)
        w = 1.0/d
        m = (P * w[:,None]).sum(0)/w.sum()
    return m

# ---------- BASELINE: nearest geomedian prototype, per anchor, per z-scaling ----------
def eval_nearest_prototype(P3, zscale, proto_fn):
    P = P3.copy()
    P[:,2] *= zscale
    protos = {}
    for g in groups:
        protos[g] = proto_fn(P[y==g])
    PM = np.stack([protos[g] for g in groups])  # (G,3)
    D = np.linalg.norm(P[:,None,:]-PM[None,:,:], axis=2)  # (N,G)
    pred = groups[D.argmin(1)]
    return (pred==y).mean()

results = {}
for aname, P3 in anchors.items():
    for zs in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]:
        acc_gm = eval_nearest_prototype(P3, zs, geomedian)
        acc_mean = eval_nearest_prototype(P3, zs, lambda Q: Q.mean(0))
        results[f'geomed_{aname}_z{zs}'] = acc_gm
        results[f'mean_{aname}_z{zs}'] = acc_mean

print('=== nearest single-point prototype (geomedian / mean), various anchor & z-scale ===')
for k in sorted(results, key=lambda k:-results[k])[:12]:
    print(f'{k:28s} {results[k]*100:.2f}%')
print()

# ---------- Mahalanobis (anisotropic) per-group nearest prototype ----------
# Each group: prototype = geomedian, covariance = group cov (regularized). Assign to min mahalanobis.
def eval_mahalanobis(P3, zscale, reg, shared=False, use2d=False):
    P = P3.copy()
    if use2d:
        P = P[:,:2]
    else:
        P[:,2] *= zscale
    dim = P.shape[1]
    centers = {}; invcovs = {}
    if shared:
        # pooled within-group covariance
        S = np.zeros((dim,dim)); cnt=0
        cents={}
        for g in groups:
            Q=P[y==g]; c=geomedian(Q) if dim==3 else Q.mean(0); cents[g]=c
            S += ((Q-c).T@(Q-c)); cnt+=len(Q)
        S/=max(cnt-1,1)
        S += reg*np.eye(dim)*np.trace(S)/dim
        inv=np.linalg.inv(S)
        for g in groups: centers[g]=cents[g]; invcovs[g]=inv
    else:
        for g in groups:
            Q=P[y==g]
            c = geomedian(Q) if dim==3 else Q.mean(0)
            if len(Q)<dim+2:
                # fall back to pooled-ish identity scaled
                cov = np.eye(dim)*np.var(P,axis=0).mean()
            else:
                cov = np.cov(Q.T)
            cov = cov + reg*np.eye(dim)*(np.trace(cov)/dim + 1e-6)
            centers[g]=c; invcovs[g]=np.linalg.inv(cov)
    best = np.full(N, -1); bestd=np.full(N, np.inf)
    for gi,g in enumerate(groups):
        d = P-centers[g]
        m = np.einsum('ij,jk,ik->i', d, invcovs[g], d)
        upd = m<bestd
        bestd[upd]=m[upd]; best[upd]=g
    return (best==y).mean()

print('=== Mahalanobis (anisotropic) nearest-prototype ===')
mres={}
for aname,P3 in anchors.items():
    for use2d in [True,False]:
        for zs in ([1.0] if use2d else [0.25,1.0,2.0]):
            for reg in [0.01,0.1,0.5,1.0]:
                for shared in [True,False]:
                    a=eval_mahalanobis(P3,zs,reg,shared,use2d)
                    mres[f'maha_{aname}_2d{use2d}_z{zs}_reg{reg}_sh{shared}']=a
for k in sorted(mres,key=lambda k:-mres[k])[:12]:
    print(f'{k:42s} {mres[k]*100:.2f}%')
print()

# ---------- sklearn NearestCentroid ----------
print('=== sklearn NearestCentroid ===')
for aname,P3 in anchors.items():
    for zs in [0.0,0.25,1.0]:
        P=P3.copy(); P[:,2]*=zs
        nc=NearestCentroid().fit(P,y)
        print(f'NC_{aname}_z{zs:<4} {(nc.predict(P)==y).mean()*100:.2f}%')
print()

best_overall = max(list(results.values())+list(mres.values()))
print(f'BEST so far (resubstitution): {best_overall*100:.2f}%')
