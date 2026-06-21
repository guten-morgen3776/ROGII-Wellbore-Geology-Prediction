import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japanize_matplotlib
from scipy.stats import spearmanr

w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
N = len(w)
n = w['n_eval'].values.astype(float)
mse = w['rmse_fin'].values**2
sse = mse * n
tot = sse.sum()
print(f"N wells={N}, total pooled SSE={tot:.1f}, total eval pts={n.sum():.0f}")

# ---- 1) reproduce tercile + catastrophic concentration ----
order = np.argsort(w['rmse_fin'].values)  # good->bad
# tercile by rmse_fin
q = w['rmse_fin'].rank(method='first')
terc = pd.qcut(q, 3, labels=['GOOD','MID','BAD'])
for t in ['GOOD','MID','BAD']:
    m = (terc==t).values
    print(f"  tercile {t}: nwells={m.sum()}, SSE share={sse[m].sum()/tot*100:.1f}%")

# catastrophic = worst 5.0%
k = int(round(0.05*N))
cat_idx = order[-k:]
cat_mask = np.zeros(N,bool); cat_mask[cat_idx]=True
print(f"\ncatastrophic worst {k} wells ({k/N*100:.1f}%): SSE share={sse[cat_mask].sum()/tot*100:.1f}%")

# level share within catastrophic: sum(level_ft2 * n)/sum(mse*n)
# level_ft2 = level_frac * mse
lev = w['level_frac'].values * mse
lev_sse_cat = (lev*n)[cat_mask].sum()
mse_sse_cat = sse[cat_mask].sum()
print(f"  within-catastrophic level SSE share = {lev_sse_cat/mse_sse_cat*100:.1f}%")
# also drift+scatter
dri = w['drift_frac'].values*mse; sca=w['scatter_frac'].values*mse
print(f"  within-catastrophic drift={ (dri*n)[cat_mask].sum()/mse_sse_cat*100:.1f}%, scatter={(sca*n)[cat_mask].sum()/mse_sse_cat*100:.1f}%")

# global level share (all wells, pooled)
print(f"\nGLOBAL pooled level share = {(lev*n).sum()/tot*100:.1f}%, drift={(dri*n).sum()/tot*100:.1f}%, scatter={(sca*n).sum()/tot*100:.1f}%")

# BAD tercile level share
bm=(terc=='BAD').values
print(f"BAD tercile level share = {(lev*n)[bm].sum()/sse[bm].sum()*100:.1f}%")

# ---- 2) CONFOUND lens (i): is n_eval driving 'SSE concentration' (long wells = many pts)? ----
# Is the catastrophic set just long wells? Compare per-POINT mse vs per-well sse concentration.
print("\n--- CONFOUND i: is concentration an n_eval artifact? ---")
print(f"  mean n_eval all={n.mean():.0f}, catastrophic={n[cat_mask].mean():.0f}, good tercile={n[(terc=='GOOD').values].mean():.0f}")
# per-well RMSE concentration ignoring n: worst5% share of sum(rmse_fin^2)
mse_tot=mse.sum()
print(f"  worst5% share of un-weighted sum(rmse_fin^2) = {mse[cat_mask].sum()/mse_tot*100:.1f}%  (vs SSE-weighted {sse[cat_mask].sum()/tot*100:.1f}%)")
rho,_=spearmanr(w['rmse_fin'],n); print(f"  spearman(rmse_fin, n_eval)={rho:.3f}")

# ---- 3) CONFOUND lens: is level_frac dominance just because flat-persistence wanderers? ----
# level_frac vs rmse_flat (oracle) and vs frac_extrap
print("\n--- level_frac correlates with what? ---")
for c in ['rmse_flat','frac_extrap','knerr_wmean','mean_h','rmse_fin']:
    rho,_=spearmanr(w['level_frac'],w[c]); print(f"  spearman(level_frac, {c})={rho:.3f}")

# ---- 4) Robustness: drop top groups; recompute catastrophic level share ----
print("\n--- ROBUSTNESS: drop top-3 contributing tw_groups ---")
g_sse = w.assign(sse=sse).groupby('tw_group')['sse'].sum().sort_values(ascending=False)
print("  top group SSE shares:", (g_sse.head(5)/tot*100).round(1).to_dict())
drop=set(g_sse.head(3).index)
keep=~w['tw_group'].isin(drop).values
tot2=sse[keep].sum()
order2=np.argsort(np.where(keep, w['rmse_fin'].values, -1))
k2=int(round(0.05*keep.sum()))
cat2=order2[-k2:]; cm2=np.zeros(N,bool); cm2[cat2]=True
print(f"  after drop: worst5% SSE share={sse[cm2].sum()/tot2*100:.1f}%, level share={(lev*n)[cm2].sum()/sse[cm2].sum()*100:.1f}%")

# figure
fig,ax=plt.subplots(1,2,figsize=(11,4.5))
cum=np.cumsum(np.sort(sse)[::-1])/tot
ax[0].plot(np.arange(1,N+1)/N*100, cum*100)
ax[0].axvline(5,color='r',ls='--',label='worst 5%')
ax[0].axhline(sse[cat_mask].sum()/tot*100,color='r',ls=':')
ax[0].set_xlabel('上位 well 割合 (%)'); ax[0].set_ylabel('累積 SSE 割合 (%)'); ax[0].set_title('SSE のテール集中'); ax[0].legend()
parts={'GOOD':[],'MID':[],'BAD':[]}
for t in ['GOOD','MID','BAD']:
    m=(terc==t).values
    s=sse[m].sum()
    parts[t]=[(lev*n)[m].sum()/s*100,(dri*n)[m].sum()/s*100,(sca*n)[m].sum()/s*100]
import numpy as _np
labs=['GOOD','MID','BAD']; L=[parts[t][0] for t in labs];D=[parts[t][1] for t in labs];S=[parts[t][2] for t in labs]
x=_np.arange(3)
ax[1].bar(x,L,label='level'); ax[1].bar(x,D,bottom=L,label='drift'); ax[1].bar(x,S,bottom=_np.array(L)+_np.array(D),label='scatter')
ax[1].set_xticks(x); ax[1].set_xticklabels(labs); ax[1].set_ylabel('SSE 構成 (%)'); ax[1].set_title('tercile 別 誤差分解'); ax[1].legend()
plt.tight_layout(); plt.savefig('EXP/exp105/verify_tail_level.png',dpi=110)
print("\nsaved fig")
