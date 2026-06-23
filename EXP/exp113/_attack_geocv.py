import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y = df['grp'].values
n = len(df)
print(f"n={n}, groups={df.grp.nunique()}")

# coordinate centering (numerical stability)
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
    'all_geom': ['x_heel','y_heel','z_heel','x_mid','y_mid','z_mid','x_toe','y_toe','z_toe','ps_x','ps_y','ps_z'],
}

# Stratified 5-fold CV; for groups with <5 members fall back gracefully.
# Use min(5, min group size>=2) but many singletons exist -> those wells can never be CV-recovered.
# We still report honest CV accuracy over ALL wells.
def cv_acc(X, y, clf_factory, nsplits=5):
    # singletons & tiny groups: StratifiedKFold needs n_splits<=min class count for clean strat.
    # We pad by grouping: use a robust manual stratified split allowing tiny classes (they go to whatever fold).
    rng = np.random.RandomState(0)
    folds = np.full(n, -1)
    for g in np.unique(y):
        idx = np.where(y==g)[0]
        rng.shuffle(idx)
        for i,ix in enumerate(idx):
            folds[ix] = i % nsplits
    preds = np.empty(n, dtype=y.dtype)
    for f in range(nsplits):
        tr = folds!=f; te = folds==f
        clf = clf_factory()
        clf.fit(X[tr], y[tr])
        preds[te] = clf.predict(X[te])
    return accuracy_score(y, preds), preds

classifiers = {
    'kNN1':  lambda: KNeighborsClassifier(n_neighbors=1),
    'kNN3':  lambda: KNeighborsClassifier(n_neighbors=3),
    'kNN5':  lambda: KNeighborsClassifier(n_neighbors=5),
    'RF':    lambda: RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1),
    'HGB':   lambda: HistGradientBoostingClassifier(random_state=0),
}

print("\n=== Cross-validated grp recovery (honest, 5-fold) ===")
results = {}
for fs_name, cols in feature_sets.items():
    X = feats(cols)
    for clf_name, fac in classifiers.items():
        acc, _ = cv_acc(X, y, fac)
        results[(fs_name,clf_name)] = acc
        print(f"  {fs_name:9s} {clf_name:5s}  CV acc = {acc*100:6.2f}%")

best = max(results, key=results.get)
print(f"\nBEST CV: {best} = {results[best]*100:.2f}%")

# ---- Train accuracy (memorization sanity) for kNN1 mid_xy ----
clf = KNeighborsClassifier(n_neighbors=1).fit(feats(['x_mid','y_mid']), y)
print(f"\nkNN1 mid_xy TRAIN acc (memorization) = {accuracy_score(y, clf.predict(feats(['x_mid','y_mid'])))*100:.2f}%")

# ---- Geomedian (Fermat-Weber) nearest-prototype baseline ----
def geomedian(P, iters=200):
    p = P.mean(0)
    for _ in range(iters):
        d = np.linalg.norm(P-p, axis=1)
        d = np.where(d<1e-9, 1e-9, d)
        w = 1.0/d
        pnew = (P*w[:,None]).sum(0)/w.sum()
        if np.linalg.norm(pnew-p)<1e-6: break
        p = pnew
    return p

def geomedian_recovery(cols):
    X = df[cols].values.astype(float)
    protos = {}
    for g in np.unique(y):
        protos[g] = geomedian(X[y==g])
    G = np.array([protos[g] for g in np.unique(y)])
    glabels = np.unique(y)
    tree = cKDTree(G)
    _, idx = tree.query(X)
    pred = glabels[idx]
    return accuracy_score(y, pred)

print("\n=== Geomedian nearest-prototype baseline ===")
for nm,cols in [('mid_xy',['x_mid','y_mid']),('heel_xy',['x_heel','y_heel']),
                ('mid_xyz',['x_mid','y_mid','z_mid']),('ps_xy',['ps_x','ps_y'])]:
    print(f"  {nm:9s} = {geomedian_recovery(cols)*100:.2f}%")

# ---- Geographic underdetermination: cross-group close pairs ----
print("\n=== Geographic underdetermination (cross-group close pairs) ===")
for nm, cols in [('mid_xy',['x_mid','y_mid']),
                 ('heel_xyz',['x_heel','y_heel','z_heel']),
                 ('mid_xyz',['x_mid','y_mid','z_mid'])]:
    X = df[cols].values.astype(float)
    tree = cKDTree(X)
    pairs = tree.query_pairs(r=1000.0, output_type='ndarray')
    if len(pairs)==0:
        print(f"  {nm}: no pairs<1000ft"); continue
    diff = y[pairs[:,0]] != y[pairs[:,1]]
    d = np.linalg.norm(X[pairs[:,0]]-X[pairs[:,1]], axis=1)
    cg = pairs[diff]; cgd = d[diff]
    n500 = (cgd<500).sum(); n1000=(cgd<1000).sum()
    mind = cgd.min() if len(cgd) else np.nan
    print(f"  {nm:9s}: cross-grp pairs <500ft={n500}, <1000ft={n1000}, min cross-grp dist={mind:.1f}ft")

# Also: fraction of wells whose 1-NN (excluding self) is a different group
print("\n=== 1-NN neighbor disagreement (leave-one-out) ===")
for nm, cols in [('mid_xy',['x_mid','y_mid']),('mid_xyz',['x_mid','y_mid','z_mid'])]:
    X = df[cols].values.astype(float)
    tree = cKDTree(X)
    dd, ii = tree.query(X, k=2)
    nn = ii[:,1]
    disagree = (y!=y[nn]).mean()
    print(f"  {nm:9s}: nearest-neighbor different-group fraction = {disagree*100:.2f}%")
