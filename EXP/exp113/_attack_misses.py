import numpy as np, pandas as pd
df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y=df['grp'].values; N=len(df)
counts=df.groupby('grp').size().to_dict()
ps=df[['ps_x','ps_y']].values.astype(float)
D=np.linalg.norm(ps[:,None,:]-ps[None,:,:],axis=2);np.fill_diagonal(D,np.inf)
nn=D.argmin(1); pred=y[nn]; miss=pred!=y
print('total miss', miss.sum(), '=', f'{miss.mean()*100:.2f}%')
# singletons among misses
is_singleton=np.array([counts[g]==1 for g in y])
print('misses that are singleton-group wells (unrecoverable):', (miss&is_singleton).sum(),'of',is_singleton.sum(),'singletons')
print('misses that are NON-singleton (genuine geometry errors):', (miss&~is_singleton).sum())
print(f'recovery among NON-singleton wells = {(~miss[~is_singleton]).mean()*100:.2f}%')
# distance to nearest correct-group well for the non-singleton misses
for i in np.where(miss&~is_singleton)[0][:15]:
    same=np.where(y==y[i])[0]; same=same[same!=i]
    dmin=D[i,same].min(); dnn=D[i,nn[i]]
    print(f'  well grp{y[i]:>2}(size{counts[y[i]]:>2}) nearest is grp{pred[i]:>2} at {dnn:6.0f}ft; nearest same-grp at {dmin:6.0f}ft')
