import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv('/Users/aokitenju/kaggle/ROGII-Wellbore-Geology-Prediction/EXP/exp031/well_features.csv')
df['log_sse']=np.log10(df['sse_pf'].clip(lower=1))

# BLIND SPOT: confident-but-wrong. Among catastrophic wells, how many have LOW seed_std?
top40 = df.nlargest(40,'sse_pf')
harm = df[df['sse_excess']>0].nlargest(40,'sse_excess')  # PF-harm strong

gmed = df['seed_std_mean'].median()
print(f"global median seed_std={gmed:.3f}, 75th pct={df['seed_std_mean'].quantile(.75):.3f}")
print(f"\ncata_abs (top40 sse_pf): frac with seed_std BELOW global median = {(top40['seed_std_mean']<gmed).mean():.2f}")
print(f"cata_harm (top40 excess): frac with seed_std BELOW global median = {(harm['seed_std_mean']<gmed).mean():.2f}")
print(f"  -> these are the wells seed_std MISSES (confident-but-wrong)")

# So as a FILTER/flag it has high false-negative rate. Quantify precision/recall as a detector.
print("\n=== seed_std as a detector (threshold = 75th pct) ===")
thr = df['seed_std_mean'].quantile(.75)
flag = df['seed_std_mean']>thr
for name, idx in [('cata_abs',top40.index),('cata_harm',harm.index)]:
    is_c = df.index.isin(idx)
    tp = (flag & is_c).sum(); fn = (~flag & is_c).sum()
    recall = tp/(tp+fn)
    prec = tp/flag.sum()
    print(f"  {name}: recall={recall:.2f} ({tp}/{tp+fn} caught), precision among flagged={prec:.2f}")

# Counterpoint: as a CONTINUOUS regressor it's still the best. Confirm decile monotonicity is real not noise.
print("\n=== Spearman seed_std vs rmse_pf within length terciles (does it survive length stratification?) ===")
df['ntile'] = pd.qcut(df['n'],3,labels=['short','mid','long'])
for t in ['short','mid','long']:
    s = df[df['ntile']==t]
    r,p = stats.spearmanr(s['seed_std_mean'], s['rmse_pf'])
    print(f"  {t:6s} (n={len(s)}): rho(seed_std, rmse_pf)={r:+.3f} p={p:.0e}")

print("\n=== Within wander terciles (rmse_pers) ===")
df['ptile'] = pd.qcut(df['rmse_pers'],3,labels=['calm','med','wild'])
for t in ['calm','med','wild']:
    s = df[df['ptile']==t]
    r,p = stats.spearmanr(s['seed_std_mean'], s['rmse_pf'])
    rg,pg = stats.spearmanr(s['seed_std_mean'], -s['gain'])
    print(f"  {t:6s} (n={len(s)}): rho(seed_std,rmse_pf)={r:+.3f}  rho(seed_std,-gain)={rg:+.3f}")

# Bootstrap CI on the headline partial corr to show stability
print("\n=== Bootstrap 95% CI: partial spearman(seed_std, log_sse | logn, rmse_pers) ===")
def pcorr_idx(d):
    sub=d[['seed_std_mean','log_sse','logn','rmse_pers']].dropna()
    rk=lambda s:stats.rankdata(s)
    Xc=np.column_stack([np.ones(len(sub)),rk(sub['logn']),rk(sub['rmse_pers'])])
    bx,*_=np.linalg.lstsq(Xc,rk(sub['seed_std_mean']),rcond=None); rx=rk(sub['seed_std_mean'])-Xc@bx
    by,*_=np.linalg.lstsq(Xc,rk(sub['log_sse']),rcond=None); ry=rk(sub['log_sse'])-Xc@by
    return stats.pearsonr(rx,ry)[0]
df['logn']=np.log10(df['n'].clip(lower=1))
rng=np.random.default_rng(0)
boots=[pcorr_idx(df.sample(len(df),replace=True,random_state=int(rng.integers(1e9)))) for _ in range(2000)]
print(f"  point={pcorr_idx(df):.3f}  95% CI=[{np.percentile(boots,2.5):.3f}, {np.percentile(boots,97.5):.3f}]")
