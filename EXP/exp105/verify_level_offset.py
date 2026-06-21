import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib

w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
N = len(w)

# ===== METHOD A (analyst's exact derivation) =====
level_mse = w['level_frac'].values * (w['rmse_fin'].values**2)
loA = np.sqrt(np.clip(level_mse,0,None)) * np.sign(w['err_bias'].values)

# ===== METHOD B (independent): mean SIGNED err_fin per well from raw points =====
d = np.load('EXP/exp104/exp104_point.npz', allow_pickle=True)
dfp = pd.DataFrame({'wid':d['wid'],'ef':d['err_fin'].astype(np.float64)})
mean_signed = dfp.groupby('wid')['ef'].mean()
loB = mean_signed.reindex(w.index).values   # actual per-well level offset (signed)

print('=== SANITY: analyst err_bias vs my mean_signed err_fin ===')
print('corr(err_bias, loB) =', np.corrcoef(w['err_bias'].values, loB)[0,1])
print('max abs diff err_bias vs loB =', np.nanmax(np.abs(w["err_bias"].values - loB)))

# ===== CLAIM 1: two-sided / symmetric, sign ~50/50 =====
# fraction positive (using err_bias and using loB independently)
fp_bias = np.mean(w['err_bias'].values > 0)*100
fp_loB  = np.mean(loB > 0)*100
med_bias = np.median(w['err_bias'].values)
med_loB  = np.median(loB)
print('\n=== SIGN / SYMMETRY ===')
print(f'err_bias %positive={fp_bias:.1f}  median={med_bias:.3f}')
print(f'loB(indep) %positive={fp_loB:.1f}  median={med_loB:.3f}')

# ===== CLAIM 2: unpredictable in sign — corr with anchor_tvt =====
c_bias = np.corrcoef(w['err_bias'].values, w['anchor_tvt'].values)[0,1]
c_loB  = np.corrcoef(loB, w['anchor_tvt'].values)[0,1]
print('\n=== corr(level_off, anchor_tvt) ===')
print(f'corr(err_bias,anchor_tvt)={c_bias:.4f}   corr(loB,anchor_tvt)={c_loB:.4f}')

# ===== CLAIM 3: fixed constant cannot remove it =====
# RMSE of level offsets before/after removing the global mean constant
rms_raw  = np.sqrt(np.mean(loB**2))
rms_dec  = np.sqrt(np.mean((loB - np.mean(loB))**2))
print('\n=== can a fixed constant help? ===')
print(f'RMS of level offset (loB) = {rms_raw:.3f}')
print(f'RMS after subtracting global mean = {rms_dec:.3f}  (improvement {rms_raw-rms_dec:.4f} ft)')

# ===== CLAIM 4: std GOOD vs BAD tercile; tail std ~ exp002 12.7 =====
# Tercile by intrinsic difficulty? analyst said "tail". Use rmse_fin terciles.
order = np.argsort(w['rmse_fin'].values)
ter = np.zeros(N,dtype=int)
ter[order[:N//3]] = 0   # GOOD (low rmse)
ter[order[N//3:2*N//3]] = 1
ter[order[2*N//3:]] = 2  # BAD
print('\n=== signed level-offset std by rmse_fin tercile (loB indep) ===')
for t,name in [(0,'GOOD'),(1,'MID'),(2,'BAD')]:
    m = ter==t
    print(f'{name}: n={m.sum()}  std(loB)={np.std(loB[m]):.3f}  std(err_bias)={np.std(w["err_bias"].values[m]):.3f}')

# also using analyst loA for full comparison
print('\n=== analyst method A std by tercile ===')
for t,name in [(0,'GOOD'),(1,'MID'),(2,'BAD')]:
    m = ter==t
    print(f'{name}: std(loA)={np.std(loA[m]):.3f}')

# worst-5% tail std
thr = np.quantile(w['rmse_fin'].values, 0.95)
tail = w['rmse_fin'].values>=thr
print(f'\nworst-5% tail (n={tail.sum()}): std(loB)={np.std(loB[tail]):.3f}  std(err_bias)={np.std(w["err_bias"].values[tail]):.3f}')

# ----- figure -----
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].hist(loB,bins=60,color='steelblue',edgecolor='k',alpha=.7)
ax[0].axvline(0,color='r',ls='--'); ax[0].axvline(np.mean(loB),color='g',ls=':')
ax[0].set_title(f'符号付きレベルオフセット loB\n%正={fp_loB:.0f} 中央値={med_loB:.2f}')
ax[0].set_xlabel('mean signed err_fin (ft)')
ax[1].scatter(w['anchor_tvt'].values,loB,s=6,alpha=.4)
ax[1].set_title(f'corr(loB,anchor_tvt)={c_loB:.3f}')
ax[1].set_xlabel('anchor_tvt'); ax[1].set_ylabel('level offset (ft)')
plt.tight_layout(); plt.savefig('EXP/exp105/verify_level_offset.png',dpi=110)
print('\nsaved fig')

print('\n\n===== ROBUSTNESS / SKEPTIC CHECKS =====')
import numpy as np, pandas as pd
w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
eb = w['err_bias'].values
# binomial test on sign 48% positive of 773
from scipy import stats
k = int(np.sum(eb>0)); n=len(eb)
p = stats.binomtest(k,n,0.5).pvalue
print(f'sign: {k}/{n} positive ({100*k/n:.1f}%), binom p(vs 0.5)={p:.3f}')
# mean signed offset significantly nonzero? (one-sample t)
t,pt = stats.ttest_1samp(eb,0)
print(f'mean err_bias={eb.mean():.3f}, t-test vs 0 p={pt:.3f}')
# Difficulty tercile by rmse_FLAT (intrinsic wander) instead of rmse_fin -> different slicing
rf = w['rmse_flat'].values; N=len(w)
o=np.argsort(rf)
for lab,idx in [('GOOD(low flat)',o[:N//3]),('BAD(high flat)',o[2*N//3:])]:
    print(f'{lab}: std(level_off)={np.std(eb[idx]):.3f}')
# the BAD-tercile std vs exp002 12.7 — which slicing gives ~12.7?
for q in [0.66,0.70,0.75,0.80,0.90,0.95]:
    thr=np.quantile(w['rmse_fin'].values,q); m=w['rmse_fin'].values>=thr
    print(f'rmse_fin top {1-q:.2f}: std(level_off)={np.std(eb[m]):.2f}  n={m.sum()}')
