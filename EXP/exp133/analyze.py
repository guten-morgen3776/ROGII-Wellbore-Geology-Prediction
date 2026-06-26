"""exp133 analysis: does ramp's simple-PF gain (exp132 -0.49) survive on the BEST PF
(selector-PF with 128-seed lik-ensemble + persistence-hold)?  Compares the 2x2:
{simple-PF, selector-PF} x {typewell, ramp}, on the SAME wells, and runs the same
thin-tail diagnosis as exp132."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa
except Exception: pass
HERE=os.path.dirname(os.path.abspath(__file__))
sel=pd.read_csv(os.path.join(HERE,'sel_per_well.csv')); sel['rmse']=np.sqrt(sel.sse/sel.n)
# exp132 simple-PF per-well (tw, ramp)
s132=pd.read_csv(os.path.join(HERE,'..','exp132','pf132_per_well.csv'))
s132['rmse']=np.sqrt(s132.sse/s132.n)

def pooled(df,arm,wids=None):
    d=df[df.arm==arm] if 'arm' in df.columns else df[df.strategy==arm]
    if wids is not None: d=d[d.wid.isin(wids)]
    return np.sqrt(d.sse.sum()/d.n.sum())

wids=sorted(set(sel.wid))
print('=== exp133 selector-PF: pooled RMSE (honest 773, 128 seeds) ===')
for a in ['persist','tw','ramp']:
    rm=pooled(sel,a); base=pooled(sel,'tw'); dl='' if a in('persist','tw') else f'{rm-base:+.4f}'
    print(f'  {a:8s} {rm:8.4f}  {dl}')

print('\n=== 2x2: how much of ramp\'s simple-PF gain survives the selector ===')
simp_tw=pooled(s132,'tw'); simp_rp=pooled(s132,'ramp')
sel_tw=pooled(sel,'tw');   sel_rp=pooled(sel,'ramp')
print(f'  simple-PF (exp132):  tw {simp_tw:.4f}  ramp {simp_rp:.4f}   Δ {simp_rp-simp_tw:+.4f}')
print(f'  selector-PF(exp133): tw {sel_tw:.4f}  ramp {sel_rp:.4f}   Δ {sel_rp-sel_tw:+.4f}')
print(f'  -> selector alone (tw): {simp_tw:.3f} -> {sel_tw:.3f} ({sel_tw-simp_tw:+.3f}); ramp on top of selector: {sel_rp-sel_tw:+.4f}')

# thin-tail diagnosis (selector arm)
piv=sel.pivot(index='wid',columns='arm',values='rmse')
sse=sel.pivot(index='wid',columns='arm',values='sse'); nmap=sel[sel.arm=='tw'].set_index('wid')['n']
d_sse=sse['ramp']-sse['tw']
div=piv['tw']>30
print('\n=== thin-tail diagnosis: ramp vs tw on selector-PF ===')
print(f'  wells improved: {(piv.ramp<piv.tw).sum()}/{len(piv)}')
print(f'  pooled Δ: {sel_rp-sel_tw:+.4f}')
ptw_nd=np.sqrt(sse.loc[~div,"tw"].sum()/nmap[~div].sum()); prp_nd=np.sqrt(sse.loc[~div,"ramp"].sum()/nmap[~div].sum())
print(f'  excl divergent(tw_rmse>30, n={int(div.sum())}): Δ {prp_nd-ptw_nd:+.4f}')
print(f'  median per-well Δrmse: {(piv.ramp-piv.tw).median():+.4f}')
red=-d_sse.sort_values(); print(f'  top10-well SSE-reduction share: {(-red.head(10).sum())/d_sse.sum()*100:.1f}%' if d_sse.sum()!=0 else '  (no net change)')

# ---- figure ----
fig,ax=plt.subplots(1,3,figsize=(16,5))
# (a) 2x2 bars
labels=['simple\ntw','simple\nramp','selector\ntw','selector\nramp']
vals=[simp_tw,simp_rp,sel_tw,sel_rp]; cols=['C1','C0','C1','C0']
ax[0].bar(range(4),vals,color=cols)
for i,v in enumerate(vals): ax[0].text(i,v+0.03,f'{v:.3f}',ha='center',fontsize=10)
ax[0].plot([0,1],[simp_tw,simp_rp],'k--',lw=1); ax[0].plot([2,3],[sel_tw,sel_rp],'k--',lw=1)
ax[0].text(0.5,simp_rp-0.35,f'{simp_rp-simp_tw:+.2f}',ha='center',color='C0',fontsize=10)
ax[0].text(2.5,sel_rp+0.15,f'{sel_rp-sel_tw:+.2f}',ha='center',color='C0',fontsize=10)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labels); ax[0].set_ylabel('honest 773 pooled RMSE')
ax[0].set_title('(a) rampの利得は単純PFでは大、\nselector-PF上では?')
ax[0].set_ylim(min(vals)-0.6,max(simp_tw,sel_tw)+0.4)
# (b) per-well delta hist (selector)
dd=(piv['ramp']-piv['tw'])
ax[1].hist(np.clip(dd,-6,6),bins=60,color='C0'); ax[1].axvline(0,color='k',lw=1)
ax[1].axvline(dd.median(),color='C3',label=f'median {dd.median():+.3f}')
ax[1].set_xlabel('per-well Δrmse (ramp − tw) on selector-PF'); ax[1].set_ylabel('井数')
ax[1].set_title('(b) selector-PF: ramp per-well効果'); ax[1].legend()
# (c) scatter tw vs ramp (selector)
mx=np.percentile(piv['tw'],98)
ax[2].scatter(piv['tw'],piv['ramp'],s=8,alpha=.4,color='C0'); ax[2].plot([0,mx],[0,mx],'k--',lw=1)
ax[2].set_xlim(0,mx); ax[2].set_ylim(0,mx); ax[2].set_xlabel('selector-PF tw per-well RMSE')
ax[2].set_ylabel('selector-PF ramp per-well RMSE'); ax[2].set_title('(c) 対角線=不変')
fig.suptitle('exp133: ramp を最良PF(selector-PF)に組込 — 利得は生き残るか',fontsize=13)
plt.tight_layout(rect=[0,0,1,0.95]); plt.savefig(os.path.join(HERE,'sel_ramp_compare.png'),dpi=130)
print('\nsaved sel_ramp_compare.png')
