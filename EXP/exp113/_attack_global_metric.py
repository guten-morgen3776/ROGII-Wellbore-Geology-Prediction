import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
np.random.seed(0)

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y = df['grp'].values
groups=np.unique(y); G=len(groups); gidx={g:i for i,g in enumerate(groups)}
yi=np.array([gidx[g] for g in y]); N=len(df)

def geomedian(P,iters=300):
    m=P.mean(0)
    for _ in range(iters):
        d=np.maximum(np.linalg.norm(P-m,axis=1),1e-9); w=1/d
        m=(P*w[:,None]).sum(0)/w.sum()
    return m

# --------- GLOBAL anisotropic metric optimized w/ proper CV ----------
# Learn a single linear transform L (diag in rotated frame). Use azimuth-aligned rotation:
# fields are elongated along drilling azimuth. Build per-well frame? No -> global rotation.
# Test: rotate XY by global angle theta, scale (sx, sy, sz), prototype=geomedian per group on TRAIN.
# Evaluate on HELD-OUT wells via StratifiedKFold (only groups with >=2 members can be held out;
# singleton groups always train -> for a singleton held out we just can't predict it correctly geometrically anyway,
# but we KEEP them in training prototypes).

mid  = df[['x_mid','y_mid','z_mid']].values.astype(float)
heel = df[['x_heel','y_heel','z_heel']].values.astype(float)
ps   = df[['ps_x','ps_y','ps_z']].values.astype(float)
azim = np.deg2rad(df['azimuth'].values)

def transform(P, theta, sx, sy, sz):
    Q=P.copy()
    c,s=np.cos(theta),np.sin(theta)
    x=Q[:,0]; yy=Q[:,1]
    xr= c*x - s*yy; yr= s*x + c*yy
    return np.column_stack([xr*sx, yr*sy, Q[:,2]*sz])

def cv_accuracy(P, theta, sx, sy, sz, nsplit=5, mean_proto=False):
    Q=transform(P,theta,sx,sy,sz)
    skf=StratifiedKFold(n_splits=nsplit, shuffle=True, random_state=1)
    # stratify needs >=nsplit per class; merge: assign all singleton/small to a pseudo handling
    # Build labels where small classes go fully to train by custom split.
    accs=[]
    # custom: for each fold, test = sampled subset that has >=2 members; prototypes from rest+all singletons
    counts=np.bincount(yi,minlength=G)
    can_test = counts[yi]>=2   # only wells in groups w/ >=2 members can be a meaningful test
    # do K random held-out partitions over testable wells
    idx_test_pool=np.where(can_test)[0]
    rng=np.random.RandomState(2)
    for fold in range(nsplit):
        test_mask=np.zeros(N,bool)
        # hold out ~1/nsplit of each eligible group, ensure each group keeps >=1 for prototype
        for g in range(G):
            members=np.where(yi==g)[0]
            if len(members)<2: continue
            k=max(1,int(round(len(members)/nsplit)))
            k=min(k,len(members)-1)
            pick=rng.choice(members,size=k,replace=False)
            test_mask[pick]=True
        train_mask=~test_mask
        protos=np.zeros((G,3))
        for g in range(G):
            mem=np.where(yi[train_mask])[0]
            Qt=Q[train_mask]; yt=yi[train_mask]
            sub=Qt[yt==g]
            if len(sub)==0:
                protos[g]=Q[yi==g].mean(0)  # fallback
            else:
                protos[g]= sub.mean(0) if mean_proto else geomedian(sub)
        D2=((Q[test_mask][:,None,:]-protos[None,:,:])**2).sum(2)
        pred=D2.argmin(1)
        accs.append((pred==yi[test_mask]).mean())
    return np.mean(accs)

# Optimize theta,sx,sy,sz via coarse grid + refine, scored by CV accuracy
print('=== global anisotropic metric, CV held-out accuracy ===')
best=None
for name,P in [('mid',mid),('heel',heel),('ps',ps)]:
    bestcfg=None;bestacc=-1
    for theta in np.linspace(0,np.pi,13):
        for sx in [0.5,1,2]:
            for sy in [0.5,1,2]:
                for sz in [0,0.25,1]:
                    a=cv_accuracy(P,theta,sx,sy,sz,nsplit=5)
                    if a>bestacc: bestacc=a;bestcfg=(theta,sx,sy,sz)
    print(f'{name:5s} CV={bestacc*100:.2f}%  cfg(theta,sx,sy,sz)={tuple(round(c,3) for c in bestcfg)}')
    if best is None or bestacc>best[1]: best=(name,bestacc,bestcfg)
print('BEST CV', best)
