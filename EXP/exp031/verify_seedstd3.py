import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp031/well_features.csv')
df['log_sse'] = np.log10(df['sse_pf'].clip(lower=1))
df['logn'] = np.log10(df['n'].clip(lower=1))

print("=== 3) WORST-10 WELLS (by sse_pf) ===")
w10 = df.nlargest(10,'sse_pf')
print(w10[['wid','rmse_pf','rmse_pers','gain','n','seed_std_mean','post_std_max','tvt_drift','md_eval_span']].to_string(index=False))
print(f"\n seed_std_mean: worst10 median={w10['seed_std_mean'].median():.3f}  rest median={df.loc[~df.index.isin(w10.index),'seed_std_mean'].median():.3f}")
print(f" worst10 fraction with seed_std>2.0: {(w10['seed_std_mean']>2.0).mean():.2f}  (global base rate {(df['seed_std_mean']>2.0).mean():.2f})")
print(f" worst10 fraction with seed_std> global median(1.4): {(w10['seed_std_mean']>df['seed_std_mean'].median()).mean():.2f}")

# How many of worst10 are PF-harm (gain<0) vs intrinsically-hard-but-PF-wins (gain>0)?
print(f"\n worst10 gain<0 (PF harmed): {(w10['gain']<0).sum()}/10 ; gain>0 (PF beats pers): {(w10['gain']>0).sum()}/10")

# Does seed_std flag the HARM subset or just hard wells?
print("\n=== worst10 split by PF harm ===")
for _,r in w10.iterrows():
    tag = "HARM" if r['gain']<0 else "hard-but-PFwins"
    print(f"  {r['wid']} seed_std={r['seed_std_mean']:.2f} gain={r['gain']:+.1f} rmse_pf={r['rmse_pf']:.1f} n={int(r['n'])} [{tag}]")

print("\n=== REDUNDANCY: seed_std_mean vs post_std_max ===")
r,_ = stats.spearmanr(df['seed_std_mean'],df['post_std_max'])
print(f" spearman(seed_std, post_std)={r:.3f}")

# Is the relationship monotone-clean or driven by a handful? bin seed_std into deciles, show mean log_sse
print("\n=== seed_std DECILE -> mean rmse_pf (monotonicity check) ===")
df['dec'] = pd.qcut(df['seed_std_mean'], 10, labels=False, duplicates='drop')
g = df.groupby('dec').agg(seed_lo=('seed_std_mean','min'), seed_hi=('seed_std_mean','max'),
                          mean_rmse=('rmse_pf','mean'), med_rmse=('rmse_pf','median'),
                          mean_gain=('gain','mean'), frac_harm=('gain', lambda s:(s<0).mean()), n=('wid','count'))
print(g.to_string())

# leak-free sanity: seed_std computed from PF seed ensemble (no truth). confirm not correlated with anything truth-only beyond via error.
# Check: does seed_std predict rmse_pf OUT OF SAMPLE better than chance via a simple holdout (rank correlation is already OOS-ish, but do grouped)
print("\n=== Does seed_std predict ABSOLUTE error magnitude, controlling for what PF itself knows? ===")
# partial seed_std vs log_sse given logn + avg_loglik (PF's own internal confidence) + eff_seeds
def pcorr(x,y,ctrls):
    sub=df[[x,y]+ctrls].dropna()
    def rk(s): return stats.rankdata(s)
    Xc=np.column_stack([np.ones(len(sub))]+[rk(sub[c]) for c in ctrls])
    bx,*_=np.linalg.lstsq(Xc,rk(sub[x]),rcond=None); rx=rk(sub[x])-Xc@bx
    by,*_=np.linalg.lstsq(Xc,rk(sub[y]),rcond=None); ry=rk(sub[y])-Xc@by
    return stats.pearsonr(rx,ry)
r,p=pcorr('seed_std_mean','log_sse',['logn','avg_loglik','eff_seeds','post_std_max'])
print(f" seed_std | logn+avg_loglik+eff_seeds+post_std vs log_sse: r={r:+.3f} p={p:.0e}")
