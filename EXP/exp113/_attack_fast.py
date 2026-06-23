import numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

def p(*a): print(*a); sys.stdout.flush()

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y = df['grp'].values
n = len(df)
glabels = np.unique(y)
p(f"n={n}, groups={len(glabels)}")

def feats(cols):
    X = df[cols].values.astype(float)
    return X - X.mean(0)

feature_sets = {
    'mid_xy':   ['x_mid','y_mid'],
    'heel_xy':  ['x_heel','y_heel'],
    'toe_xy':   ['x_toe','y_toe'],
    'ps_xy':    ['ps_x','ps_y'],
    'mid_xyz':  ['x_mid','y_mid','z_mid'],
    'heel_xyz': ['x_heel','y_heel','z_heel'],
}

# manual stratified folds (tiny classes spread round-robin)
def make_folds(y, nsplits=5, seed=0):
    rng = np.random.RandomState(seed)
    folds = np.full(n, -1)
    for g in glabels:
        idx = np.where(y==g)[0]; rng.shuffle(idx)
        for i,ix in enumerate(idx): folds[ix]=i%nsplits
    return folds

def cv_acc(X, fac, folds):
    preds = np.empty(n, dtype=y.dtype)
    for f in np.unique(folds):
        tr=folds!=f; te=folds==f
        clf=fac(); clf.fit(X[tr],y[tr]); preds[te]=clf.predict(X[te])
    return accuracy_score(y,preds)

folds = make_folds(y)
clfs = {'kNN1':lambda:KNeighborsClassifier(1),'kNN3':lambda:KNeighborsClassifier(3),'kNN5':lambda:KNeighborsClassifier(5)}
p("\n=== kNN CV grp recovery (5-fold, stratified) ===")
best=0; bestname=None
for fs,cols in feature_sets.items():
    X=feats(cols)
    for cn,fac in clfs.items():
        a=cv_acc(X,fac,folds)
        if a>best: best,bestname=a,(fs,cn)
        p(f"  {fs:9s} {cn:5s} = {a*100:6.2f}%")
p(f"BEST kNN CV = {bestname} {best*100:.2f}%")

# train memorization sanity
clf=KNeighborsClassifier(1).fit(feats(['x_mid','y_mid']),y)
p(f"kNN1 mid_xy TRAIN acc = {accuracy_score(y,clf.predict(feats(['x_mid','y_mid'])))*100:.2f}%")

# Geomedian baseline
def geomedian(P,iters=300):
    q=P.mean(0)
    for _ in range(iters):
        d=np.linalg.norm(P-q,axis=1); d=np.maximum(d,1e-9); w=1/d
        qn=(P*w[:,None]).sum(0)/w.sum()
        if np.linalg.norm(qn-q)<1e-7: break
        q=qn
    return q
def geomed_rec(cols):
    X=df[cols].values.astype(float)
    G=np.array([geomedian(X[y==g]) for g in glabels])
    _,idx=cKDTree(G).query(X)
    return accuracy_score(y,glabels[idx])
p("\n=== Geomedian nearest-prototype ===")
for nm,cols in [('mid_xy',['x_mid','y_mid']),('heel_xy',['x_heel','y_heel']),
                ('mid_xyz',['x_mid','y_mid','z_mid']),('ps_xy',['ps_x','ps_y'])]:
    p(f"  {nm:9s} = {geomed_rec(cols)*100:.2f}%")

# Underdetermination: cross-group close pairs
p("\n=== Cross-group close pairs ===")
for nm,cols in [('mid_xy',['x_mid','y_mid']),('heel_xyz',['x_heel','y_heel','z_heel']),
                ('mid_xyz',['x_mid','y_mid','z_mid'])]:
    X=df[cols].values.astype(float)
    pr=cKDTree(X).query_pairs(r=1000.0,output_type='ndarray')
    if len(pr)==0: p(f"  {nm}: none<1000"); continue
    diff=y[pr[:,0]]!=y[pr[:,1]]
    d=np.linalg.norm(X[pr[:,0]]-X[pr[:,1]],axis=1)
    cgd=d[diff]
    p(f"  {nm:9s}: cross-grp <500ft={int((cgd<500).sum())}, <1000ft={int((cgd<1000).sum())}, min_cg_dist={cgd.min():.1f}ft  (total pairs<1000={len(pr)})")

# NN disagreement (LOO)
p("\n=== 1-NN different-group fraction (LOO) ===")
for nm,cols in [('mid_xy',['x_mid','y_mid']),('mid_xyz',['x_mid','y_mid','z_mid']),('heel_xyz',['x_heel','y_heel','z_heel'])]:
    X=df[cols].values.astype(float)
    dd,ii=cKDTree(X).query(X,k=2)
    p(f"  {nm:9s} = {(y!=y[ii[:,1]]).mean()*100:.2f}%")
p("FAST_DONE")
