import numpy as np, pandas as pd, glob, os

files = sorted(glob.glob('input/train/*__horizontal_well.csv'))
ROLL_WINDOW=30; MIN_RUN=50; Z_SLOPE_THRESHOLD=0.05

sq_pers=[]; sq_dumb=[]; n=0
for f in files:
    df=pd.read_csv(f).sort_values('MD').reset_index(drop=True)
    if df['TVT_input'].isna().sum()==0: continue
    df['MD_diff']=df['MD'].diff(); df['Z_diff']=df['Z'].diff(); df['TVT_diff']=df['TVT'].diff()
    df['Z_slope']=df['Z_diff']/df['MD_diff'].replace(0,np.nan); df['abs_Z_slope']=df['Z_slope'].abs()
    first_nan=df.index[df['TVT_input'].isna()][0]
    last_known=first_nan-1
    if last_known<0: continue
    df['roll']=df['abs_Z_slope'].rolling(ROLL_WINDOW,min_periods=10).mean()
    kb=df.loc[:last_known].copy(); kb['ish']=kb['roll']<=Z_SLOPE_THRESHOLD
    runs=[]; start=None
    for idx,val in kb['ish'].items():
        if val and start is None: start=idx
        elif not val and start is not None:
            end=idx-1
            if end-start+1>=MIN_RUN: runs.append((start,end))
            start=None
    if start is not None:
        end=kb.index[-1]
        if end-start+1>=MIN_RUN: runs.append((start,end))
    if runs: hs,he=runs[-1]
    else: hs,he=max(0,last_known-100),last_known
    khv=df.loc[hs:he].dropna(subset=['TVT_diff'])
    step=khv['TVT_diff'].median()
    if np.isnan(step): step=0.0
    last_tvt=df.loc[last_known,'TVT_input']
    idxs=df.index[df['TVT_input'].isna()]
    true=df.loc[idxs,'TVT'].values
    k=np.arange(1,len(idxs)+1)
    dumb=last_tvt+step*k
    pers=np.full(len(idxs),last_tvt)
    sq_dumb.append((dumb-true)**2); sq_pers.append((pers-true)**2)
    n+=1

sq_dumb=np.concatenate(sq_dumb); sq_pers=np.concatenate(sq_pers)
print('wells:',n,'eval points:',len(sq_dumb))
print('persistence pooled RMSE: %.4f'%np.sqrt(sq_pers.mean()))
print('dumb-model  pooled RMSE: %.4f'%np.sqrt(sq_dumb.mean()))
