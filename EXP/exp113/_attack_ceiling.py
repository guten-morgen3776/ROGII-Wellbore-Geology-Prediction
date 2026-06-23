import numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
import warnings; warnings.filterwarnings('ignore')
def p(*a): print(*a); sys.stdout.flush()
df=pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y=df['grp'].values; n=len(df); glabels=np.unique(y)
def feats(cols):
    X=df[cols].values.astype(float); return X-X.mean(0)
def make_folds(seed=0,nsplits=5):
    rng=np.random.RandomState(seed); folds=np.full(n,-1)
    for g in glabels:
        idx=np.where(y==g)[0]; rng.shuffle(idx)
        for i,ix in enumerate(idx): folds[ix]=i%nsplits
    return folds

# Multi-seed kNN1 on ps_xy to get a stable CV estimate (avoid fold-luck)
accs=[]
X=feats(['ps_x','ps_y'])
for s in range(10):
    folds=make_folds(seed=s)
    preds=np.empty(n,dtype=y.dtype)
    for f in np.unique(folds):
        tr=folds!=f;te=folds==f
        preds[te]=KNeighborsClassifier(1).fit(X[tr],y[tr]).predict(X[te])
    accs.append(accuracy_score(y,preds))
p(f"kNN1 ps_xy 10-seed CV: mean={np.mean(accs)*100:.2f}% (min {min(accs)*100:.2f}, max {max(accs)*100:.2f})")

# Singletons can never be recovered in CV. Quantify the ceiling imposed by tiny groups.
sizes=df.grp.map(df.grp.value_counts())
n_singleton=int((sizes==1).sum())
p(f"singleton groups (size 1, unrecoverable in CV): {n_singleton} wells = {n_singleton/n*100:.1f}%")
# recovery restricted to wells in groups of size>=2 (recoverable in principle)
folds=make_folds(seed=0)
preds=np.empty(n,dtype=y.dtype)
for f in np.unique(folds):
    tr=folds!=f;te=folds==f
    preds[te]=KNeighborsClassifier(1).fit(X[tr],y[tr]).predict(X[te])
mask=sizes>=2
p(f"kNN1 ps_xy CV on size>=2 wells only = {accuracy_score(y[mask],preds[mask])*100:.2f}% (excludes {n_singleton} unrecoverable singletons)")

# Direct interleaving test: among MISCLASSIFIED size>=2 wells, is the true-group nearest member
# geographically FARTHER than a wrong-group member? (=> non-convex/interleaved territory, not geometry-fixable)
Xf=feats(['ps_x','ps_y'])
tree=cKDTree(Xf)
err_idx=np.where((preds!=y)&mask.values)[0]
interleaved=0
for i in err_idx:
    # nearest member of same group (excluding self)
    same=np.where((y==y[i]))[0]; same=same[same!=i]
    if len(same)==0: continue
    d_same=np.linalg.norm(Xf[same]-Xf[i],axis=1).min()
    others=np.where(y!=y[i])[0]
    d_other=np.linalg.norm(Xf[others]-Xf[i],axis=1).min()
    if d_other<d_same: interleaved+=1
p(f"misclassified size>=2 wells: {len(err_idx)}; truly interleaved (a diff-group well is closer than ANY same-group well): {interleaved}")

# Pairwise lower bound on irreducibility: number of wells whose strict nearest neighbor (any) is diff group
dd,ii=tree.query(Xf,k=2)
nn_diff=(y!=y[ii[:,1]])
p(f"wells whose 1-NN(ps_xy) is a DIFFERENT group = {int(nn_diff.sum())} = {nn_diff.mean()*100:.2f}% (hard geometric collisions)")
p("CEIL_DONE")
