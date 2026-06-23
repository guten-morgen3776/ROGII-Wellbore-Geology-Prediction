import numpy as np, pandas as pd
df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y=df['grp'].values; N=len(df)

# For each anchor, nearest-NEIGHBOR (not prototype) classification: 1-NN held-out (LOO).
# This is the *most flexible* honest geometric rule: assign each well to the group of its
# nearest OTHER well. If THE creator used "nearest physical vertical well" and wells cluster
# tightly by field, 1-NN LOO should be high.
def loo_knn(P, zs, k=1):
    Q=P.copy(); Q[:,2]*=zs
    D=np.linalg.norm(Q[:,None,:]-Q[None,:,:],axis=2)
    np.fill_diagonal(D,np.inf)
    if k==1:
        nn=D.argmin(1); pred=y[nn]
    else:
        idx=np.argsort(D,axis=1)[:,:k]
        from scipy import stats
        pred=np.array([stats.mode(y[idx[i]],keepdims=False).mode for i in range(N)])
    return (pred==y).mean()

for name,cols in [('mid',['x_mid','y_mid','z_mid']),('heel',['x_heel','y_heel','z_heel']),
                  ('ps',['ps_x','ps_y','ps_z']),('toe',['x_toe','y_toe','z_toe'])]:
    P=df[cols].values.astype(float)
    for zs in [0.0,0.25,1.0]:
        for k in [1,3,5]:
            print(f'{name:5s} z{zs:<4} k={k}  LOO-kNN acc = {loo_knn(P,zs,k)*100:.2f}%')
    print()

# cross-group nearest pairs analysis in 3D mid
P=df[['x_mid','y_mid','z_mid']].values.astype(float)
D=np.linalg.norm(P[:,None,:]-P[None,:,:],axis=2); np.fill_diagonal(D,np.inf)
nn=D.argmin(1)
crossg = (y[nn]!=y).mean()
print(f'fraction whose 3D-mid nearest neighbor is a DIFFERENT group: {crossg*100:.2f}%')
# how many within 500 ft cross-group
import itertools
cnt=0
for i in range(N):
    for j in range(i+1,N):
        if D[i,j]<500 and y[i]!=y[j]: cnt+=1
print('cross-group pairs within 500ft (3D mid):', cnt)
