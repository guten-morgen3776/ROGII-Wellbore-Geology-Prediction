import numpy as np, pandas as pd, sys
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')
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
folds=make_folds()
def cv_acc(X,fac):
    preds=np.empty(n,dtype=y.dtype)
    for f in np.unique(folds):
        tr=folds!=f; te=folds==f
        clf=fac(); clf.fit(X[tr],y[tr]); preds[te]=clf.predict(X[te])
    return accuracy_score(y,preds)

fsets={'mid_xy':['x_mid','y_mid'],'heel_xy':['x_heel','y_heel'],'ps_xy':['ps_x','ps_y'],
       'mid_xyz':['x_mid','y_mid','z_mid'],'heel_xyz':['x_heel','y_heel','z_heel'],
       'all_geom':['x_heel','y_heel','z_heel','x_mid','y_mid','z_mid','x_toe','y_toe','z_toe','ps_x','ps_y','ps_z']}
clfs={'RF200':lambda:RandomForestClassifier(n_estimators=200,random_state=0,n_jobs=-1),
      'ET200':lambda:ExtraTreesClassifier(n_estimators=200,random_state=0,n_jobs=-1),
      'HGB':lambda:HistGradientBoostingClassifier(random_state=0,max_iter=300)}
p("=== Flexible-classifier CV grp recovery (5-fold) ===")
best=0;bn=None
for fs,cols in fsets.items():
    X=feats(cols)
    for cn,fac in clfs.items():
        a=cv_acc(X,fac)
        if a>best:best,bn=a,(fs,cn)
        p(f"  {fs:9s} {cn:6s} = {a*100:6.2f}%")
p(f"BEST = {bn} {best*100:.2f}%")
p("RF_DONE")
