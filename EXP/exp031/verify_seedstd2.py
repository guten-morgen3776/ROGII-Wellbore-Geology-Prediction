import numpy as np
import pandas as pd
from scipy import stats

def ols(y, X):
    # X with intercept; returns beta, resid, tvalues, pvalues, r2
    X = np.asarray(X, float); y = np.asarray(y, float)
    n,k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X@beta; resid = y - yhat
    sse = (resid**2).sum(); sst = ((y-y.mean())**2).sum()
    r2 = 1 - sse/sst
    dof = n-k
    sigma2 = sse/dof
    cov = sigma2*np.linalg.pinv(X.T@X)
    se = np.sqrt(np.diag(cov))
    t = beta/se
    p = 2*stats.t.sf(np.abs(t), dof)
    return beta, resid, t, p, r2

def add_const(X):
    X = np.asarray(X,float)
    if X.ndim==1: X=X[:,None]
    return np.column_stack([np.ones(len(X)), X])

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp031/well_features.csv')
df['log_sse'] = np.log10(df['sse_pf'].clip(lower=1))
df['log_excess'] = np.log10(df['sse_excess'].clip(lower=1))
df['neg_gain'] = -df['gain']
df['logn'] = np.log10(df['n'].clip(lower=1))
top40 = df.nlargest(40, 'sse_pf').index
df['cata_abs']=0; df.loc[top40,'cata_abs']=1
harm_top = df[df['sse_excess']>0].nlargest(40, 'sse_excess').index
df['cata_harm_strong']=0; df.loc[harm_top,'cata_harm_strong']=1

def pcorr(x, y, controls, data, method='spearman'):
    # partial correlation of x,y given controls via rank-residuals
    sub = data[[x,y]+list(controls)].dropna()
    def rk(s): return stats.rankdata(s) if method=='spearman' else np.asarray(s,float)
    Xc = add_const(np.column_stack([rk(sub[c]) for c in controls]))
    _, rx, *_ = ols(rk(sub[x]), Xc)
    _, ry, *_ = ols(rk(sub[y]), Xc)
    r,p = stats.pearsonr(rx, ry)
    return r,p

print("=== 2) PARTIAL CORRELATION (rank/spearman) ===")
for f in ['seed_std_mean','post_std_max']:
    print(f"\n--- {f} ---")
    for tgt in ['log_sse','log_excess','neg_gain']:
        r0,_ = stats.spearmanr(df[f], df[tgt])
        r1,p1 = pcorr(f, tgt, ['logn'], df)
        r2,p2 = pcorr(f, tgt, ['rmse_pers'], df)
        r3,p3 = pcorr(f, tgt, ['logn','rmse_pers'], df)
        r4,p4 = pcorr(f, tgt, ['logn','rmse_pers','md_eval_span','xy_len','tvt_drift'], df)
        print(f"  {tgt:11s}: raw={r0:+.3f} |logn={r1:+.3f} |pers={r2:+.3f} |logn+pers={r3:+.3f}(p{p3:.0e}) |+span+xy+drift={r4:+.3f}(p{p4:.0e})")

# cross-control: is seed_std just a proxy for the OTHER known strong factors?
print("\n=== seed_std_mean partialled on each other strong factor (vs log_sse) ===")
others = ['rmse_pers','tvt_drift','md_eval_span','xy_len','gr_std_eval','nn5_dist','n_within_5k','surf_roughness','alias_modes','post_std_max','eff_seeds']
for c in others:
    r,p = pcorr('seed_std_mean','log_sse',[c],df)
    print(f"  |{c:14s}: r={r:+.3f} (p{p:.0e})")
r,p = pcorr('seed_std_mean','log_sse', others, df)
print(f"  | ALL others together: r={r:+.3f} (p{p:.0e})")

print("\n=== 3) OLS: log_sse ~ logn + rmse_pers + seed_std (standardized) ===")
for tgt in ['log_sse','log_excess']:
    sub = df[['logn','rmse_pers','seed_std_mean','post_std_max',tgt]].dropna().copy()
    for c in ['logn','rmse_pers','seed_std_mean','post_std_max']:
        sub[c] = (sub[c]-sub[c].mean())/sub[c].std()
    cols = ['logn','rmse_pers','seed_std_mean']
    X = add_const(sub[cols].values)
    beta, resid, t, p, r2 = ols(sub[tgt].values, X)
    print(f"\n  target={tgt}:  R2={r2:.3f}")
    for i,k in enumerate(cols):
        print(f"    {k:14s} beta={beta[i+1]:+.3f}  t={t[i+1]:+.2f}  p={p[i+1]:.1e}")
