import numpy as np, pandas as pd
np.random.seed(0)
df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp112/master.csv')
y=df['grp'].values; N=len(df)

mid  = df[['x_mid','y_mid','z_mid']].values.astype(float)
heel = df[['x_heel','y_heel','z_heel']].values.astype(float)
ps   = df[['ps_x','ps_y','ps_z']].values.astype(float)
toe  = df[['x_toe','y_toe','z_toe']].values.astype(float)

def loo_1nn(Q):
    D=np.linalg.norm(Q[:,None,:]-Q[None,:,:],axis=2)
    np.fill_diagonal(D,np.inf)
    return (y[D.argmin(1)]==y).mean()

# ---- optimize global anisotropic transform under LOO-1NN ----
# rotate XY by theta, scale x,y,z. Coarse->fine.
def transform(P,theta,sx,sy,sz):
    c,s=np.cos(theta),np.sin(theta)
    x=P[:,0];yy=P[:,1]
    xr=c*x-s*yy; yr=s*x+c*yy
    return np.column_stack([xr*sx,yr*sy,P[:,2]*sz])

best=None
for name,P in [('mid',mid),('heel',heel),('ps',ps)]:
    # center first
    Pc=P-P.mean(0)
    ba=-1;bc=None
    for theta in np.linspace(0,np.pi,19):
        for sx in [0.25,0.5,1,2,4]:
            for sy in [0.25,0.5,1,2,4]:
                for sz in [0,0.1,0.25,0.5,1,2]:
                    a=loo_1nn(transform(Pc,theta,sx,sy,sz))
                    if a>ba: ba=a;bc=(theta,sx,sy,sz)
    print(f'{name:5s} best LOO-1NN={ba*100:.2f}%  cfg={tuple(round(c,3) for c in bc)}')
    if best is None or ba>best[1]: best=(name,ba,bc)
print('OVERALL BEST anisotropic LOO-1NN', best[0], f'{best[1]*100:.2f}%', best[2])

# ---- combine anchors: use BOTH heel and ps and toe stacked (6-9D) ----
def loo_1nn_multi(blocks):
    Q=np.concatenate(blocks,axis=1)
    return loo_1nn(Q)
print()
# normalize each anchor block to unit std, equal weight
def norm(P):
    P=P-P.mean(0); s=P.std(0); s[s==0]=1; return P/s
print('LOO-1NN ps(norm)         ', f'{loo_1nn(norm(ps))*100:.2f}%')
print('LOO-1NN heel+ps          ', f'{loo_1nn_multi([norm(heel),norm(ps)])*100:.2f}%')
print('LOO-1NN heel+mid+ps+toe  ', f'{loo_1nn_multi([norm(heel),norm(mid),norm(ps),norm(toe)])*100:.2f}%')
print('LOO-1NN ps_xy only       ', f'{loo_1nn(norm(ps[:,:2]))*100:.2f}%')

# weight sweep: ps anchor with xy weight 1, z weight w
print()
bestz=-1;bzw=None
for w in np.linspace(0,3,31):
    Q=ps.copy(); Q=Q-Q.mean(0); s=Q.std(0); s[s==0]=1; Q=Q/s
    Q[:,2]*=w
    a=loo_1nn(Q)
    if a>bestz: bestz=a;bzw=w
print(f'ps standardized, z-weight sweep best={bestz*100:.2f}% at w={bzw:.2f}')
