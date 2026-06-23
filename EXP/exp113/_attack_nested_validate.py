import numpy as np, pandas as pd
np.random.seed(0)
df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y=df['grp'].values; N=len(df)
counts=df.groupby('grp').size(); singletons=(counts==1).sum()
print(f'N={N}, groups={df.grp.nunique()}, singleton groups={singletons} (these wells CANNOT be recovered by any nearest-other-well rule)')
print(f'upper bound for nearest-other-well = {(N-singletons)/N*100:.2f}% (singletons are unrecoverable since their only group member is themselves)')
print()

ps = df[['ps_x','ps_y','ps_z']].values.astype(float)

def transform(P,theta,sx,sy,sz):
    c,s=np.cos(theta),np.sin(theta)
    x=P[:,0];yy=P[:,1]
    xr=c*x-s*yy; yr=s*x+c*yy
    return np.column_stack([xr*sx,yr*sy,P[:,2]*sz])

def loo_1nn_acc(Q, ymask=None):
    D=np.linalg.norm(Q[:,None,:]-Q[None,:,:],axis=2); np.fill_diagonal(D,np.inf)
    pred=y[D.argmin(1)]
    return (pred==y), pred

# 1) PLAIN rule (no tuned params) -- the honest baseline
Pc=ps-ps.mean(0)
correct_plain,_=loo_1nn_acc(Pc)  # z weight 1, raw units (ft), z<<xy span so effectively xy
acc_plain=correct_plain.mean()
print(f'[PLAIN ps, raw ft, LOO-1NN] acc = {acc_plain*100:.2f}%  (ZERO tuned params -> cannot overfit)')

# raw ft: xy spans ~178k, z spans ~3k; so z barely matters. Confirm xy-only:
correct_xy,_=loo_1nn_acc(ps[:,:2]-ps[:,:2].mean(0))
print(f'[PLAIN ps XY-only ft]       acc = {correct_xy.mean()*100:.2f}%')

# 2) Best tuned anisotropic config from grid (theta=1.047,sx0.25,sy0.5,sz2 on standardized? no, on centered raw)
# Reproduce exactly as in knn_optimize (centered raw)
Qbest=transform(Pc,1.0471975511965976,0.25,0.5,2)
cb,_=loo_1nn_acc(Qbest)
print(f'[TUNED anisotropic (grid-selected)] resubstitution-on-LOO acc = {cb.mean()*100:.2f}%')
print()

# ---- NESTED VALIDATION: split wells into 5 outer folds. On 4/5 (train) tune (theta,sx,sy,sz)
#      to maximize within-train LOO-1NN. Then classify the held-out 1/5 by their nearest well
#      AMONG TRAIN ONLY using the tuned metric. Held-out wells never used to pick metric. ----
from itertools import product
thetas=np.linspace(0,np.pi,13)
scales=[0.25,0.5,1,2,4]
zsc=[0,0.25,1,2]
grid=list(product(thetas,scales,scales,zsc))

rng=np.random.RandomState(7)
order=rng.permutation(N)
folds=np.array_split(order,5)
nested_correct=np.zeros(N,bool); nested_eval=np.zeros(N,bool)
for fi in range(5):
    test=folds[fi]; train=np.concatenate([folds[k] for k in range(5) if k!=fi])
    Ptr=ps[train]; ytr=y[train]; Pte=ps[test]; yte=y[test]
    cen=Ptr.mean(0)
    # tune metric on TRAIN via LOO-1NN within train
    best_cfg=None;best_a=-1
    # precompute centered
    Ptrc=Ptr-cen
    for cfg in grid:
        Q=transform(Ptrc,*cfg)
        D=np.linalg.norm(Q[:,None,:]-Q[None,:,:],axis=2);np.fill_diagonal(D,np.inf)
        a=(ytr[D.argmin(1)]==ytr).mean()
        if a>best_a:best_a=a;best_cfg=cfg
    # apply to held-out: nearest TRAIN well
    Qtr=transform(Ptrc,*best_cfg)
    Qte=transform(Pte-cen,*best_cfg)
    D=np.linalg.norm(Qte[:,None,:]-Qtr[None,:,:],axis=2)
    pred=ytr[D.argmin(1)]
    nested_correct[test]=(pred==yte)
    nested_eval[test]=True
print(f'[NESTED CV, metric tuned on train, evaluated on UNSEEN held-out wells classified vs train wells]')
print(f'  accuracy = {nested_correct[nested_eval].mean()*100:.2f}%  (n={nested_eval.sum()})')
print('  NOTE: this is harsher than LOO (held-out cannot match same-pad neighbor that is also held out),')
print('        so it lower-bounds the in-sample LOO rule.')
print()

# Also nested with the PLAIN (untuned) metric: held-out vs train, raw ft xy
nc2=np.zeros(N,bool)
for fi in range(5):
    test=folds[fi]; train=np.concatenate([folds[k] for k in range(5) if k!=fi])
    Ptr=ps[train][:,:2]; ytr=y[train]; Pte=ps[test][:,:2]
    D=np.linalg.norm(Pte[:,None,:]-Ptr[None,:,:],axis=2)
    nc2[test]=(ytr[D.argmin(1)]==y[test])
print(f'[NESTED CV PLAIN xy-ft, held-out vs train] acc = {nc2.mean()*100:.2f}%')
