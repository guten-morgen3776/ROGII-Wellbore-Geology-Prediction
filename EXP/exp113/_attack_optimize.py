import numpy as np, pandas as pd
from scipy.optimize import minimize
np.random.seed(0)

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y = df['grp'].values
groups = np.unique(y); G=len(groups)
gidx = {g:i for i,g in enumerate(groups)}
yi = np.array([gidx[g] for g in y])
N=len(df)

anchors = {
 'mid':  df[['x_mid','y_mid','z_mid']].values.astype(float),
 'heel': df[['x_heel','y_heel','z_heel']].values.astype(float),
 'ps':   df[['ps_x','ps_y','ps_z']].values.astype(float),
}

def geomedian(P, iters=300):
    m=P.mean(0)
    for _ in range(iters):
        d=np.linalg.norm(P-m,axis=1); d=np.maximum(d,1e-9); w=1/d
        m=(P*w[:,None]).sum(0)/w.sum()
    return m

# ---- DIRECT OPTIMIZATION of prototype positions to MAXIMIZE label recovery ----
# soft-assignment surrogate (temperature) -> push accuracy. Then read hard accuracy.
def optimize_prototypes(P3, zscale, restarts=8, temp=200.0):
    P=P3.copy(); P[:,2]*=zscale
    P = P - P.mean(0)           # center for numeric stability
    sc = P.std(0); sc[sc==0]=1
    Pn = P/sc
    best_acc=-1; best_M=None
    # init = group geomedians
    init = np.stack([geomedian(Pn[yi==i]) for i in range(G)])
    for r in range(restarts):
        M0 = init + (0 if r==0 else np.random.randn(*init.shape)*0.3)
        def loss(flat):
            M=flat.reshape(G,3)
            D2 = ((Pn[:,None,:]-M[None,:,:])**2).sum(2)  # (N,G)
            logits = -D2*temp
            logits -= logits.max(1,keepdims=True)
            ex=np.exp(logits); p=ex/ex.sum(1,keepdims=True)
            ll = -np.log(p[np.arange(N),yi]+1e-12).mean()
            return ll
        res=minimize(loss, M0.ravel(), method='L-BFGS-B',
                     options=dict(maxiter=400))
        M=res.x.reshape(G,3)
        D2=((Pn[:,None,:]-M[None,:,:])**2).sum(2)
        acc=(D2.argmin(1)==yi).mean()
        if acc>best_acc: best_acc=acc; best_M=M
    return best_acc

print('=== DIRECT prototype optimization (resubstitution ceiling) ===')
for aname,P3 in anchors.items():
    for zs in [0.0,0.25,1.0]:
        a=optimize_prototypes(P3,zs,restarts=6)
        print(f'opt_{aname}_z{zs:<4} {a*100:.2f}%')
