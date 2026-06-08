import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp031/well_features.csv')
print("n wells:", len(df))

# --- targets ---
df['log_sse'] = np.log10(df['sse_pf'].clip(lower=1))
df['log_excess'] = np.log10(df['sse_excess'].clip(lower=1))
df['neg_gain'] = -df['gain']
df['logn'] = np.log10(df['n'].clip(lower=1))

# cata definitions
df['cata_abs'] = 0
top40 = df.nlargest(40, 'sse_pf').index
df.loc[top40, 'cata_abs'] = 1

# cata_harm: PF makes it worse than persistence
df['cata_harm'] = (df['sse_excess'] > 0).astype(int)
# strong harm: large positive excess (top40 by sse_excess among harmed)
harm_top = df[df['sse_excess']>0].nlargest(40, 'sse_excess').index
df['cata_harm_strong'] = 0
df.loc[harm_top, 'cata_harm_strong'] = 1

print("cata_abs:", df['cata_abs'].sum(), "cata_harm(any):", df['cata_harm'].sum(),
      "cata_harm_strong:", df['cata_harm_strong'].sum())
print("top40 sse_pf share of total SSE:", df.loc[top40,'sse_pf'].sum()/df['sse_pf'].sum())

factors = ['seed_std_mean', 'post_std_max']

def auc(y, x):
    # AUC of x predicting y=1
    from scipy.stats import rankdata
    r = rankdata(x)
    n1 = y.sum(); n0 = len(y)-n1
    if n1==0 or n0==0: return np.nan
    return (r[y==1].sum() - n1*(n1+1)/2)/(n1*n0)

print("\n=== 1) RAW EFFECT ===")
for f in factors:
    print(f"\n--- {f} ---")
    for tgt in ['log_sse','log_excess','neg_gain','rmse_pf']:
        rho,p = stats.spearmanr(df[f], df[tgt])
        print(f"  spearman vs {tgt:12s}: rho={rho:+.3f} p={p:.1e}")
    for cd in ['cata_abs','cata_harm','cata_harm_strong']:
        a = auc(df[cd].values, df[f].values)
        med1 = df.loc[df[cd]==1, f].median()
        med0 = df.loc[df[cd]==0, f].median()
        print(f"  AUC {cd:16s}={a:.3f}  median(cata)={med1:.3f} median(rest)={med0:.3f}")
