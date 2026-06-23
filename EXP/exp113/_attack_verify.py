"""
Verify / harden the two findings:
  A) power diagram gives NO held-out gain over Voronoi (~75% prototype ceiling).
  B) LOO-1NN reaches ~90% => assignment is GEOGRAPHIC but NOT a single-prototype/Voronoi/power rule.

Checks:
 1. Honest LOO-1NN with strict self-exclusion and tie diagnostics; identify the close
    cross-group pairs that drive the ~10% 1NN errors.
 2. 1NN on richer geometry (heel+mid+toe stacked, and trajectory-aware nearest segment dist).
 3. Power-diagram held-out via CE weight fit (different optimizer) to rule out my coord-ascent
    being too weak -- should still ~tie Voronoi.
 4. Convexity probe: fraction of wells whose nearest-prototype label != true label but whose
    1NN label == true (i.e. captured only by non-convex 1NN) -> measures the Voronoi-vs-geographic gap.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

df=pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y_raw=df['grp'].values; classes=np.unique(y_raw); K=len(classes)
cmap={c:i for i,c in enumerate(classes)}; y=np.array([cmap[c] for c in y_raw]); N=len(y)

def C(name,d3):
    if name=='heel': c=['x_heel','y_heel']+(['z_heel'] if d3 else [])
    if name=='mid':  c=['x_mid','y_mid']+(['z_mid'] if d3 else [])
    if name=='toe':  c=['x_toe','y_toe']+(['z_toe'] if d3 else [])
    if name=='ps':   c=['ps_x','ps_y']+(['ps_z'] if d3 else [])
    return df[c].values

def loo1nn(X, standardize=True):
    Xs=(X-X.mean(0))/X.std(0) if standardize else X
    D=((Xs[:,None,:]-Xs[None,:,:])**2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn=D.argmin(1)
    pred=y[nn]
    return (pred==y).mean(), nn, np.sqrt(D[np.arange(N),nn])

print("=== (1) Honest LOO-1NN, self excluded ===")
best=0; best_cfg=None
for name in ['heel','mid','toe','ps']:
    for d3 in (False,True):
        X=C(name,d3)
        a,nn,dnn=loo1nn(X)
        tag=f"{name}-{'3D' if d3 else '2D'}"
        if a>best: best=a; best_cfg=tag
        print(f"{tag:8s}: 1NN={a:.4f}")
print(f"best 1NN config = {best_cfg} @ {best:.4f}")

# best config detailed: cross-group nearest pairs (errors)
X=C('ps',False); a,nn,dnn=loo1nn(X)
err=np.where(y[nn]!=y)[0]
print(f"\nps-2D 1NN errors: {len(err)}/{N} ({len(err)/N:.1%})")
print("error wells' nearest-neighbor distance (ft) summary:")
print(f"  median dist of ERROR wells to their (wrong-group) NN: {np.median(dnn[err]):.1f}")
print(f"  median dist of CORRECT wells to their NN: {np.median(dnn[y[nn]==y]):.1f}")

print("\n=== (2) richer geometry: stack heel+mid+toe (2D) ===")
Xrich=np.hstack([C('heel',False),C('mid',False),C('toe',False)])
a,_,_=loo1nn(Xrich); print(f"heel+mid+toe 2D 1NN={a:.4f}")
Xrich3=np.hstack([C('heel',True),C('mid',True),C('toe',True)])
a,_,_=loo1nn(Xrich3); print(f"heel+mid+toe 3D 1NN={a:.4f}")
# whole trajectory midpoint + ps stacked
Xall=np.hstack([C('mid',False),C('ps',False),C('heel',False)])
a,_,_=loo1nn(Xall); print(f"mid+ps+heel 2D 1NN={a:.4f}")

print("\n=== (3) power diagram held-out via softmax-CE weights (5-fold) ===")
from sklearn.model_selection import StratifiedKFold
def geomedian(P,it=200):
    m=P.mean(0)
    for _ in range(it):
        d=np.sqrt(((P-m)**2).sum(1))+1e-9; w=1/d; m=(P*w[:,None]).sum(0)/w.sum()
    return m
def folds_make(ns=5):
    f=np.full(N,-1); cnt=pd.Series(y).value_counts(); big=set(cnt[cnt>=ns].index)
    bm=np.array([yy in big for yy in y]); ib=np.where(bm)[0]
    skf=StratifiedKFold(ns,shuffle=True,random_state=2)
    for k,(_,te) in enumerate(skf.split(ib,y[ib])): f[ib[te]]=k
    isz=np.where(~bm)[0]; np.random.default_rng(2).shuffle(isz)
    for j,i in enumerate(isz): f[i]=j%ns
    return f
X=C('ps',True); mu=X.mean(0); sd=X.std(0); Z=(X-mu)/sd
f=folds_make()
cv_v=cv_p=ntot=0
for fold in range(5):
    te=f==fold; tr=~te
    pres=sorted(np.unique(y[tr]).tolist())
    S=np.array([geomedian(Z[tr][y[tr]==c]) for c in pres])
    pres=np.array(pres)
    # voronoi
    d=((Z[te][:,None,:]-S[None,:,:])**2).sum(-1); yv=pres[d.argmin(1)]
    cv_v+=(yv==y[te]).sum()
    # CE weights: fit per-group bias on TRAIN with site fixed -> logistic on score features
    # score_g = 2 S_g.x - |S_g|^2 + w_g ; with S fixed, this is linear in x w/ fixed slope 2S_g
    # and free intercept (w_g - |S_g|^2). Fit only intercepts by softmax on train.
    Ztr=Z[tr]; ytr=y[tr]
    lin_tr=2*Ztr@S.T-(S**2).sum(1)[None,:]   # (ntr, npres)
    lin_te=2*Z[te]@S.T-(S**2).sum(1)[None,:]
    # fit class-specific intercept b_g maximizing softmax CE: equivalent to LR with no weights,
    # offset=lin features. Use simple gradient on b.
    yloc=np.array([list(pres).index(c) for c in ytr])
    b=np.zeros(len(pres)); lr=0.5
    Ymat=np.eye(len(pres))[yloc]
    for it in range(2000):
        sc=lin_tr+b[None,:]; sc-=sc.max(1,keepdims=True); e=np.exp(sc); p=e/e.sum(1,keepdims=True)
        g=(p-Ymat).mean(0); b-=lr*g
    yp=pres[(lin_te+b[None,:]).argmax(1)]
    cv_p+=(yp==y[te]).sum()
    ntot+=te.sum()
print(f"ps-3D held-out: Voronoi={cv_v/ntot:.4f}  PowerDiagram(CE-weights)={cv_p/ntot:.4f}")

print("\n=== (4) Voronoi-vs-geographic gap (convexity probe) ===")
# in-sample geomedian Voronoi label vs 1NN label
X=C('ps',False); Xs=(X-X.mean(0))/X.std(0)
S=np.array([geomedian(Xs[y==c]) for c in range(K)])
d=((Xs[:,None,:]-S[None,:,:])**2).sum(-1); yvor=d.argmin(1)
a1,nn,_=loo1nn(X); y1=y[nn]
vor_ok=(yvor==y); nn_ok=(y1==y)
print(f"prototype(geomedian-Voronoi) in-sample acc={vor_ok.mean():.3f}")
print(f"1NN acc={nn_ok.mean():.3f}")
print(f"wells where Voronoi WRONG but 1NN RIGHT (non-convex captured): {(~vor_ok & nn_ok).mean():.3f}")
print(f"wells where 1NN WRONG but Voronoi RIGHT: {(vor_ok & ~nn_ok).mean():.3f}")
