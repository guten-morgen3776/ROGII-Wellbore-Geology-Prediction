"""
Cross-validated version. The in-sample 86% from _attack_powerdiagram.py risks overfit:
optimizing 54 sites (+weights) on 773 labeled points can curve-fit.

To test whether a power diagram is a REAL generative rule (the creator literally assigned
nearest weighted vertical well), we must show it predicts the group of a WELL IT NEVER SAW.

Protocol:
 - 5-fold over WELLS (stratified where possible; tiny groups handled).
 - For each fold: build the prototype (site) for each group from TRAIN wells only.
     * Voronoi: site = per-group geomedian (robust, the established generative form).
     * Power diagram: site = per-group geomedian; weight w_g fit on TRAIN only by hard-accuracy
       coordinate ascent (then frozen) and applied to TEST. Also a CE-fit variant.
 - Assign TEST wells to nearest (weighted) site; measure recovery on held-out wells.
 - A single-point prototype is itself a strong but possibly imperfect summary; the TRUE test
   of "purely geometric" is: does held-out recovery match in-sample (=> real rule) or collapse
   (=> memorization / need non-geometric key).

Also: nearest-NEIGHBOR (1-NN) recovery in leave-one-out — this is the *most generous* purely
geometric assignment (every well assigned to the group of its geometrically nearest OTHER well).
If even LOO-1NN can't pass 85%, no geometric prototype rule will.
"""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

rng=np.random.default_rng(0)
df=pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y_raw=df['grp'].values
classes=np.unique(y_raw); K=len(classes)
cls_idx={c:i for i,c in enumerate(classes)}
y=np.array([cls_idx[c] for c in y_raw]); N=len(y)

def coords(name):
    if name=='heel': return df[['x_heel','y_heel']].values, df[['x_heel','y_heel','z_heel']].values
    if name=='mid':  return df[['x_mid','y_mid']].values,  df[['x_mid','y_mid','z_mid']].values
    if name=='toe':  return df[['x_toe','y_toe']].values,  df[['x_toe','y_toe','z_toe']].values
    if name=='ps':   return df[['ps_x','ps_y']].values,    df[['ps_x','ps_y','ps_z']].values

def geomedian(P, iters=200):
    m=P.mean(0)
    for _ in range(iters):
        d=np.sqrt(((P-m)**2).sum(1))+1e-9; wt=1/d
        m=(P*wt[:,None]).sum(0)/wt.sum()
    return m

def make_sites(Xtr,ytr,present):
    S=np.full((K,Xtr.shape[1]),np.nan)
    for c in present:
        S[c]=geomedian(Xtr[ytr==c])
    return S

def assign_vor(X,S,present):
    Sp=S[present]
    d=((X[:,None,:]-Sp[None,:,:])**2).sum(-1)
    return np.array(present)[d.argmin(1)]

def assign_pow(X,S,w,present):
    Sp=S[present]; wp=w[present]
    score=2*X@Sp.T-(Sp**2).sum(1)[None,:]+wp[None,:]
    return np.array(present)[score.argmax(1)]

def fit_weights_hardacc(Xtr,ytr,S,present,n_iter=200):
    # coordinate ascent on w to maximize TRAIN hard accuracy
    w=np.zeros(K)
    Sp=S[present]; pres=np.array(present)
    def acc(ww):
        sc=2*Xtr@Sp.T-(Sp**2).sum(1)[None,:]+ww[present][None,:]
        return (pres[sc.argmax(1)]==ytr).mean()
    cur=acc(w); step=Xtr.std()*0.5
    for it in range(n_iter):
        improved=False
        for c in present:
            for d in (step,-step,step*0.3,-step*0.3):
                ww=w.copy(); ww[c]+=d
                a=acc(ww)
                if a>cur: cur=a; w=ww; improved=True
        step*=0.85
        if not improved and step<Xtr.std()*1e-2: break
    return w

def cv_eval(X, fit_pow=False, nsplits=5):
    # stratify only where class>=nsplits; rest random
    skf=StratifiedKFold(n_splits=nsplits, shuffle=True, random_state=1)
    # StratifiedKFold needs >=nsplits per class; tiny classes raise -> fall back to KFold-ish manual
    # We'll just clip: assign tiny-class members randomly to folds.
    folds=np.full(N,-1)
    counts=pd.Series(y).value_counts()
    big=set(counts[counts>=nsplits].index)
    big_mask=np.array([yy in big for yy in y])
    # stratified on big
    idx_big=np.where(big_mask)[0]
    for f,(_,te) in enumerate(skf.split(idx_big, y[idx_big])):
        folds[idx_big[te]]=f
    # tiny -> round robin
    idx_small=np.where(~big_mask)[0]
    rng.shuffle(idx_small)
    for j,i in enumerate(idx_small): folds[i]=j%nsplits
    accs_v=[]; accs_p=[]; ntest=0; corr_v=0; corr_p=0
    for f in range(nsplits):
        te=folds==f; tr=~te
        Xtr,ytr=X[tr],y[tr]; Xte,yte=X[te],y[te]
        present=sorted(np.unique(ytr).tolist())
        S=make_sites(Xtr,ytr,present)
        # any test class absent from train? those are unrecoverable (count as wrong)
        yhat_v=assign_vor(Xte,S,present)
        corr_v+=(yhat_v==yte).sum()
        if fit_pow:
            w=fit_weights_hardacc(Xtr,ytr,S,present)
            yhat_p=assign_pow(Xte,S,w,present)
            corr_p+=(yhat_p==yte).sum()
        ntest+=len(yte)
    return corr_v/ntest, (corr_p/ntest if fit_pow else np.nan)

print(f"N={N}, K={K}")
print("=== 5-fold CV (held-out wells) recovery: geomedian Voronoi vs power diagram ===")
best_cv_v=0; best_cv_p=0
for which in ['heel','mid','toe','ps']:
    X2,X3=coords(which)
    for dim,X in [('2D',X2),('3D',X3)]:
        av,ap=cv_eval(X, fit_pow=True)
        best_cv_v=max(best_cv_v,av); best_cv_p=max(best_cv_p,ap)
        print(f"{which}-{dim:2s}: Voronoi CV={av:.3f} | PowerDiagram CV={ap:.3f}")

print("\n=== Leave-one-out k-NN (most generous geometric assignment) ===")
best_knn=0
for which in ['heel','mid','toe','ps']:
    X2,X3=coords(which)
    for dim,X in [('2D',X2),('3D',X3)]:
        # standardize for knn (z scale differs)
        Xs=(X-X.mean(0))/X.std(0)
        for k in (1,3,5):
            knn=KNeighborsClassifier(n_neighbors=k)
            # LOO via cross_val_predict-style: use kneighbors excluding self
            from sklearn.model_selection import cross_val_predict, LeaveOneOut
            # faster: fit on all, query k+1 neighbors, drop self
            knn.fit(Xs,y)
            dist,nbr=knn.kneighbors(Xs,n_neighbors=k+1)
            # drop self (first col is self, dist 0) - guard if duplicate points
            preds=[]
            for i in range(N):
                cand=[j for j in nbr[i] if j!=i][:k]
                vals=y[cand]
                preds.append(np.bincount(vals,minlength=K).argmax())
            a=(np.array(preds)==y).mean()
            best_knn=max(best_knn,a)
            print(f"{which}-{dim} k={k}: LOO-{k}NN={a:.3f}")

print(f"\nBEST held-out Voronoi CV = {best_cv_v:.4f}")
print(f"BEST held-out PowerDiagram CV = {best_cv_p:.4f}")
print(f"BEST LOO-kNN (most generous geometric) = {best_knn:.4f}")
print(f"Any honest held-out geometric rule > 85%? {max(best_cv_v,best_cv_p,best_knn)>0.85}")
