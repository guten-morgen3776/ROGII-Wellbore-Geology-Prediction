import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, japanize_matplotlib

w = pd.read_pickle('EXP/exp105/exp105_well.pkl')
N=len(w); groups=w['tw_group'].values
gmed=np.median(w['rmse_fin'].values)
y=(w['rmse_fin'].values<gmed).astype(int)
print(f"N={N} base reliable={y.mean():.4f} gmed={gmed:.4f}")

def pr_oos(rule_fn, nsplits=5):
    gkf=GroupKFold(n_splits=nsplits); flagged=np.zeros(N,bool)
    for tr,te in gkf.split(w,y,groups):
        flagged[te]=rule_fn(w.iloc[tr],w.iloc[te])
    tp=(flagged&(y==1)).sum()
    prec=tp/flagged.sum() if flagged.sum()>0 else float('nan')
    rec=tp/(y==1).sum()
    return prec,rec,flagged

def low2(a,b):
    def f(tr,te):
        ta=tr[a].median(); tb=tr[b].median()
        return (te[a].values<ta)&(te[b].values<tb)
    return f
def low1(a):
    def f(tr,te):
        ta=tr[a].median(); return te[a].values<ta
    return f

p2,r2,f2=pr_oos(low2('knerr_min','max_absdrift_pred'))
pk,rk,fk=pr_oos(low1('knerr_min'))
print(f"\n[REPRO single-shuffle GroupKFold]")
print(f"  2D: prec={p2:.3f} rec={r2:.3f} flags={f2.sum()}")
print(f"  knerr: prec={pk:.3f} rec={rk:.3f} flags={fk.sum()}")

print("\n=== (i) is max_absdrift_pred a covert extrapolation/distance proxy? ===")
for c in ['frac_extrap','mean_h','max_h','p90_h','nbdist_mean','reach_ratio','nb_maxgap_deg','nbR','well_len','md_len','anchor_tvt','z_range_eval']:
    rho,_=spearmanr(w['max_absdrift_pred'],w[c])
    print(f"  sp(max_absdrift_pred,{c:14s})={rho:+.3f}")

print("\n=== (ii) does 2D beat a knerr+pure-geometry 2D rule? (if a geom feat does just as well, 'drift' label is suspect) ===")
for g in ['frac_extrap','nbdist_mean','reach_ratio','mean_h','p90_h','nb_maxgap_deg','dip_pred','mean_drift_pred']:
    pg,rg,fg=pr_oos(low2('knerr_min',g))
    print(f"  knerr & low {g:16s}: prec={pg:.3f} rec={rg:.3f} flags={fg.sum()}")

print("\n=== (iii) regression-to-mean / a couple groups: drop top-2 groups by flagged count ===")
fbg=pd.Series(f2,index=w.index).groupby(groups).sum().sort_values(ascending=False)
print("  top flagged groups:",fbg.head(4).to_dict())
for k in [0,2,4]:
    drop=fbg.index[:k].tolist()
    m=~np.isin(groups,drop)
    fm=f2&m; ym=y[m]; fmm=f2[m]
    tp=(fmm&(ym==1)).sum(); prec=tp/fmm.sum() if fmm.sum()>0 else float('nan'); rec=tp/(ym==1).sum()
    print(f"  drop top-{k} {drop}: 2D prec={prec:.3f} rec={rec:.3f} flags={fmm.sum()}")

print("\n=== (iv) partial: does drift add precision AFTER controlling extrapolation? ===")
pe,re_,fe=pr_oos(low2('knerr_min','frac_extrap'))
def low3(a,b,c):
    def f(tr,te):
        return (te[a].values<tr[a].median())&(te[b].values<tr[b].median())&(te[c].values<tr[c].median())
    return f
p3,r3,f3=pr_oos(low3('knerr_min','frac_extrap','max_absdrift_pred'))
print(f"  knerr&extrap:       prec={pe:.3f} rec={re_:.3f} flags={fe.sum()}")
print(f"  knerr&extrap&drift: prec={p3:.3f} rec={r3:.3f} flags={f3.sum()}")

print("\n=== (v) fair matched-flag-count: tighten knerr alone to same flag count as 2D ===")
tgt=f2.sum(); best=None
for q in np.linspace(0.1,0.6,51):
    p,r,fl=pr_oos(low1('knerr_min') if False else (lambda tr,te,qq=q:(te['knerr_min'].values<tr['knerr_min'].quantile(qq))))
    if best is None or abs(fl.sum()-tgt)<abs(best[3]-tgt): best=(p,r,q,fl.sum())
print(f"  2D flags={tgt}; knerr@q={best[2]:.3f} flags={best[3]} -> prec={best[0]:.3f} rec={best[1]:.3f}")
print(f"  => 2D precision {p2:.3f} vs matched-count knerr precision {best[0]:.3f}")

# fig
fig,ax=plt.subplots(1,2,figsize=(11,4.5))
lbl=['knerr\nalone','2D\nk&drift','knerr matched\ncount','knerr&extrap\n&drift']
P=[pk,p2,best[0],p3]; R=[rk,r2,best[1],r3]; x=np.arange(4)
ax[0].bar(x-0.2,P,0.4,label='precision',color='steelblue')
ax[0].bar(x+0.2,R,0.4,label='recall',color='salmon')
ax[0].axhline(y.mean(),ls='--',c='gray',label=f'base {y.mean():.3f}')
ax[0].set_xticks(x); ax[0].set_xticklabels(lbl,fontsize=8); ax[0].legend(); ax[0].set_title('OOS precision/recall')
rho,_=spearmanr(w['max_absdrift_pred'],w['frac_extrap'])
ax[1].scatter(w['max_absdrift_pred'],w['frac_extrap'],s=6,alpha=.4)
ax[1].set_xlabel('max_absdrift_pred'); ax[1].set_ylabel('frac_extrap'); ax[1].set_title(f'drift vs extrap sp={rho:+.3f}')
plt.tight_layout(); plt.savefig('EXP/exp105/verify_2d_confound.png',dpi=110); print("\nsaved fig")
